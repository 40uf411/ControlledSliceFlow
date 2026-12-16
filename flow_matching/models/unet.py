"""From https://raw.githubusercontent.com/openai/guided-diffusion/main/guided_diffusion/unet.py."""

from __future__ import annotations

from dataclasses import dataclass
import math
from abc import abstractmethod

import numpy as np
import torch as th
import torch.nn as nn
import torch.nn.functional as F

from .fp16_util import convert_module_to_f16, convert_module_to_f32
from .nn import (
    GroupNorm32,
    avg_pool_nd,
    checkpoint,
    conv_nd,
    linear,
    normalization,
    timestep_embedding,
    zero_module,
)


class AttentionPool2d(nn.Module):
    """Adapted from CLIP: https://github.com/openai/CLIP/blob/main/clip/model.py."""

    def __init__(
        self,
        spacial_dim: int,
        embed_dim: int,
        num_heads_channels: int,
        output_dim: int = None,
    ):
        super().__init__()
        self.positional_embedding = nn.Parameter(th.randn(embed_dim, spacial_dim**2 + 1) / embed_dim**0.5)
        self.qkv_proj = conv_nd(1, embed_dim, 3 * embed_dim, 1)
        self.c_proj = conv_nd(1, embed_dim, output_dim or embed_dim, 1)
        self.num_heads = embed_dim // num_heads_channels
        self.attention = QKVAttention(self.num_heads)

    def forward(self, x):
        b, c, *_spatial = x.shape
        x = x.reshape(b, c, -1)  # NC(HW)
        x = th.cat([x.mean(dim=-1, keepdim=True), x], dim=-1)  # NC(HW+1)
        x = x + self.positional_embedding[None, :, :].to(x.dtype)  # NC(HW+1)
        x = self.qkv_proj(x)
        x = self.attention(x)
        x = self.c_proj(x)
        return x[:, :, 0]


class TimestepBlock(nn.Module):
    """Any module where forward() takes timestep embeddings as a second argument."""

    @abstractmethod
    def forward(self, x, emb):
        """Apply the module to `x` given `emb` timestep embeddings."""


class TimestepEmbedSequential(nn.Sequential, TimestepBlock):
    """A sequential module that passes timestep embeddings to the children that support it as an
    extra input."""

    def forward(self, x, emb):
        for layer in self:
            if isinstance(layer, TimestepBlock):
                x = layer(x, emb)
            else:
                x = layer(x)
        return x


class Upsample(nn.Module):
    """An upsampling layer with an optional convolution.

    :param channels: channels in the inputs and outputs.
    :param use_conv: a bool determining if a convolution is applied.
    :param dims: determines if the signal is 1D, 2D, or 3D. For 3D inputs all spatial dimensions
        are upsampled.
    """

    def __init__(self, channels, use_conv, dims=2, out_channels=None):
        super().__init__()
        self.channels = channels
        self.out_channels = out_channels or channels
        self.use_conv = use_conv
        self.dims = dims
        if use_conv:
            self.conv = conv_nd(dims, self.channels, self.out_channels, 3, padding=1)

    def forward(self, x):
        assert x.shape[1] == self.channels
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        if self.use_conv:
            x = self.conv(x)
        return x


class Downsample(nn.Module):
    """A downsampling layer with an optional convolution.

    :param channels: channels in the inputs and outputs.
    :param use_conv: a bool determining if a convolution is applied.
    :param dims: determines if the signal is 1D, 2D, or 3D. For 3D inputs all spatial dimensions
        are downsampled.
    """

    def __init__(self, channels, use_conv, dims=2, out_channels=None):
        super().__init__()
        self.channels = channels
        self.out_channels = out_channels or channels
        self.use_conv = use_conv
        self.dims = dims
        stride = 2 if dims != 3 else (2, 2, 2)
        if use_conv:
            self.op = conv_nd(dims, self.channels, self.out_channels, 3, stride=stride, padding=1)
        else:
            assert self.channels == self.out_channels
            self.op = avg_pool_nd(dims, kernel_size=stride, stride=stride)

    def forward(self, x):
        assert x.shape[1] == self.channels
        return self.op(x)


class ResBlock(TimestepBlock):
    """A residual block that can optionally change the number of channels.

    :param channels: the number of input channels.
    :param emb_channels: the number of timestep embedding channels.
    :param dropout: the rate of dropout.
    :param out_channels: if specified, the number of out channels.
    :param use_conv: if True and out_channels is specified, use a spatial convolution instead of a
        smaller 1x1 convolution to change the channels in the skip connection.
    :param dims: determines if the signal is 1D, 2D, or 3D.
    :param use_checkpoint: if True, use gradient checkpointing on this module.
    :param up: if True, use this block for upsampling.
    :param down: if True, use this block for downsampling.
    """

    def __init__(
        self,
        channels,
        emb_channels,
        dropout,
        out_channels=None,
        use_conv=False,
        use_scale_shift_norm=False,
        dims=2,
        use_checkpoint=False,
        up=False,
        down=False,
    ):
        super().__init__()
        self.channels = channels
        self.emb_channels = emb_channels
        self.dropout = dropout
        self.out_channels = out_channels or channels
        self.use_conv = use_conv
        self.use_checkpoint = use_checkpoint
        self.use_nonreentrant_ckpt = False
        self.eager_skip = False
        self.use_scale_shift_norm = use_scale_shift_norm

        self.in_layers = nn.Sequential(
            normalization(channels),
            nn.SiLU(),
            conv_nd(dims, channels, self.out_channels, 3, padding=1),
        )

        self.updown = up or down

        if up:
            self.h_upd = Upsample(channels, False, dims)
            self.x_upd = Upsample(channels, False, dims)
        elif down:
            self.h_upd = Downsample(channels, False, dims)
            self.x_upd = Downsample(channels, False, dims)
        else:
            self.h_upd = self.x_upd = nn.Identity()

        self.emb_layers = nn.Sequential(
            nn.SiLU(),
            linear(
                emb_channels,
                2 * self.out_channels if use_scale_shift_norm else self.out_channels,
            ),
        )
        self.out_layers = nn.Sequential(
            normalization(self.out_channels),
            nn.SiLU(),
            nn.Dropout(p=dropout),
            zero_module(conv_nd(dims, self.out_channels, self.out_channels, 3, padding=1)),
        )

        if self.out_channels == channels:
            self.skip_connection = nn.Identity()
        elif use_conv:
            self.skip_connection = conv_nd(dims, channels, self.out_channels, 3, padding=1)
        else:
            self.skip_connection = conv_nd(dims, channels, self.out_channels, 1)

    def forward(self, x, emb):
        """Apply the block to a Tensor, conditioned on a timestep embedding.

        :param x: an [N x C x ...] Tensor of features.
        :param emb: an [N x emb_channels] Tensor of timestep embeddings.
        :return: an [N x C x ...] Tensor of outputs.
        """
        return checkpoint(
            self._forward,
            (x, emb),
            self.parameters(),
            self.use_checkpoint,
            use_nonreentrant=self.use_nonreentrant_ckpt,
        )

    def _forward(self, x, emb):
        if self.updown:
            in_rest, in_conv = self.in_layers[:-1], self.in_layers[-1]
            h = in_rest(x)
            h = self.h_upd(h)
            x = self.x_upd(x)
            h = in_conv(h)
        else:
            h = self.in_layers(x)
        if self.eager_skip:
            skip = self.skip_connection(x)
            del x
        emb_out = self.emb_layers(emb).type(h.dtype)
        while len(emb_out.shape) < len(h.shape):
            emb_out = emb_out[..., None]
        if self.use_scale_shift_norm:
            out_norm, out_rest = self.out_layers[0], self.out_layers[1:]
            scale, shift = th.chunk(emb_out, 2, dim=1)
            h = out_norm(h) * (1 + scale) + shift
            h = out_rest(h)
        else:
            h = h + emb_out
            h = self.out_layers(h)
        if self.eager_skip:
            return skip + h
        return self.skip_connection(x) + h


class AttentionBlock(nn.Module):
    """An attention block that allows spatial positions to attend to each other.

    Originally ported from here, but adapted to the N-d case.
    https://github.com/hojonathanho/diffusion/blob/1e0dceb3b3495bbe19116a5e1b3596cd0706c543/diffusion_tf/models/unet.py#L66.
    """

    def __init__(
        self,
        channels,
        num_heads=1,
        num_head_channels=-1,
        use_checkpoint=False,
        use_new_attention_order=False,
    ):
        super().__init__()
        self.channels = channels
        if num_head_channels == -1:
            self.num_heads = num_heads
        else:
            assert (
                channels % num_head_channels == 0
            ), f"q,k,v channels {channels} is not divisible by num_head_channels {num_head_channels}"
            self.num_heads = channels // num_head_channels
        self.use_checkpoint = use_checkpoint
        self.use_nonreentrant_ckpt = False
        self.window_size = 0
        self.norm = normalization(channels)
        self.qkv = conv_nd(1, channels, channels * 3, 1)
        if use_new_attention_order:
            # split qkv before split heads
            self.attention = QKVAttention(self.num_heads)
        else:
            # split heads before split qkv
            self.attention = QKVAttentionLegacy(self.num_heads)

        self.proj_out = zero_module(conv_nd(1, channels, channels, 1))

    def forward(self, x):
        return checkpoint(
            self._forward,
            (x,),
            self.parameters(),
            self.use_checkpoint,
            use_nonreentrant=self.use_nonreentrant_ckpt,
        )

    def _forward(self, x):
        b, c, *spatial = x.shape
        x_flat = x.reshape(b, c, -1)
        qkv = self.qkv(self.norm(x_flat))
        w = int(self.window_size)
        if (
            w > 0
            and len(spatial) == 3
            and tuple(spatial) != (w, w, w)
            and all(s >= w and s % w == 0 for s in spatial)
        ):
            D, H, W = spatial
            nd, nh, nw = D // w, H // w, W // w
            # Partition into non-overlapping w^3 windows; identical to global attention
            # at 64^3 (bottleneck 8^3 = single window) and O(V * w^3) at 128^3 / 256^3.
            qkv_w = (
                qkv.reshape(b, 3 * c, nd, w, nh, w, nw, w)
                .permute(0, 2, 4, 6, 1, 3, 5, 7)
                .contiguous()
                .reshape(b * nd * nh * nw, 3 * c, w * w * w)
            )
            h_w = self.attention(qkv_w)
            h = (
                h_w.reshape(b, nd, nh, nw, c, w, w, w)
                .permute(0, 4, 1, 5, 2, 6, 3, 7)
                .contiguous()
                .reshape(b, c, D * H * W)
            )
        else:
            h = self.attention(qkv)
        h = self.proj_out(h)
        return (x_flat + h).reshape(b, c, *spatial)


def count_flops_attn(model, _x, y):
    """A counter for the `thop` package to count the operations in an attention operation.

    Meant to be used like:
        macs, params = thop.profile(
            model,
            inputs=(inputs, timestamps),
            custom_ops={QKVAttention: QKVAttention.count_flops},
        )
    """
    b, c, *spatial = y[0].shape
    num_spatial = int(np.prod(spatial))
    # We perform two matmuls with the same number of ops.
    # The first computes the weight matrix, the second computes
    # the combination of the value vectors.
    matmul_ops = 2 * b * (num_spatial**2) * c
    model.total_ops += th.DoubleTensor([matmul_ops])


class QKVAttentionLegacy(nn.Module):
    """A module which performs QKV attention.

    Matches legacy QKVAttention + input/output heads shaping.
    Set ``use_sdpa=True`` (via ``set_sdpa_attention`` / ``configure_unet_fast``)
    for O(T) memory attention via ``F.scaled_dot_product_attention``.
    """

    def __init__(self, n_heads, use_sdpa: bool = False):
        super().__init__()
        self.n_heads = n_heads
        self.use_sdpa = bool(use_sdpa)

    def forward(self, qkv):
        """Apply QKV attention.

        :param qkv: an [N x (H * 3 * C) x T] tensor of Qs, Ks, and Vs.
        :return: an [N x (H * C) x T] tensor after attention.
        """
        bs, width, length = qkv.shape
        assert width % (3 * self.n_heads) == 0
        ch = width // (3 * self.n_heads)
        if self.use_sdpa:
            q, k, v = qkv.reshape(bs, self.n_heads, ch * 3, length).split(ch, dim=2)
            q = q.transpose(-1, -2).contiguous()
            k = k.transpose(-1, -2).contiguous()
            v = v.transpose(-1, -2).contiguous()
            a = F.scaled_dot_product_attention(q, k, v)
            return a.transpose(-1, -2).reshape(bs, -1, length)
        q, k, v = qkv.reshape(bs * self.n_heads, ch * 3, length).split(ch, dim=1)
        scale = 1 / math.sqrt(math.sqrt(ch))
        weight = th.einsum("bct,bcs->bts", q * scale, k * scale)  # More stable with f16 than dividing afterwards
        weight = th.softmax(weight.float(), dim=-1).type(weight.dtype)
        a = th.einsum("bts,bcs->bct", weight, v)
        return a.reshape(bs, -1, length)

    @staticmethod
    def count_flops(model, _x, y):
        return count_flops_attn(model, _x, y)


class QKVAttention(nn.Module):
    """A module which performs QKV attention and splits in a different order."""

    def __init__(self, n_heads, use_sdpa: bool = False):
        super().__init__()
        self.n_heads = n_heads
        self.use_sdpa = bool(use_sdpa)

    def forward(self, qkv):
        """Apply QKV attention.

        :param qkv: an [N x (3 * H * C) x T] tensor of Qs, Ks, and Vs.
        :return: an [N x (H * C) x T] tensor after attention.
        """
        bs, width, length = qkv.shape
        assert width % (3 * self.n_heads) == 0
        ch = width // (3 * self.n_heads)
        if self.use_sdpa:
            q, k, v = qkv.chunk(3, dim=1)
            q = q.reshape(bs, self.n_heads, ch, length).transpose(-1, -2).contiguous()
            k = k.reshape(bs, self.n_heads, ch, length).transpose(-1, -2).contiguous()
            v = v.reshape(bs, self.n_heads, ch, length).transpose(-1, -2).contiguous()
            a = F.scaled_dot_product_attention(q, k, v)
            return a.transpose(-1, -2).reshape(bs, -1, length)
        q, k, v = qkv.chunk(3, dim=1)
        scale = 1 / math.sqrt(math.sqrt(ch))
        weight = th.einsum(
            "bct,bcs->bts",
            (q * scale).view(bs * self.n_heads, ch, length),
            (k * scale).view(bs * self.n_heads, ch, length),
        )  # More stable with f16 than dividing afterwards
        weight = th.softmax(weight.float(), dim=-1).type(weight.dtype)
        a = th.einsum("bts,bcs->bct", weight, v.reshape(bs * self.n_heads, ch, length))
        return a.reshape(bs, -1, length)

    @staticmethod
    def count_flops(model, _x, y):
        return count_flops_attn(model, _x, y)


def set_sdpa_attention(model: nn.Module, enabled: bool = True) -> int:
    """Toggle SDPA on every QKVAttention / QKVAttentionLegacy in ``model``."""
    n = 0
    for m in model.modules():
        if isinstance(m, (QKVAttentionLegacy, QKVAttention)):
            m.use_sdpa = bool(enabled)
            n += 1
    return n


def set_bf16_groupnorm(model: nn.Module, enabled: bool = True) -> int:
    """Toggle bf16 GroupNorm (autocast disabled inside call) on every GroupNorm32."""
    n = 0
    for m in model.modules():
        if isinstance(m, GroupNorm32):
            m.bf16_norm = bool(enabled)
            n += 1
    return n


def set_inplace_silu(model: nn.Module, enabled: bool = True) -> int:
    """Toggle in-place SiLU right after normalisation and eager skip projection in ResBlocks."""
    n = 0
    flag = bool(enabled)
    for m in model.modules():
        if isinstance(m, ResBlock):
            m.eager_skip = flag
            for seq in (m.in_layers, m.out_layers):
                if len(seq) >= 2 and isinstance(seq[1], nn.SiLU):
                    seq[1].inplace = flag
                    n += 1
        elif isinstance(m, UNetModel):
            if hasattr(m, "out") and len(m.out) >= 2 and isinstance(m.out[1], nn.SiLU):
                m.out[1].inplace = flag
                n += 1
    return n


def set_nonreentrant_checkpoint(model: nn.Module, enabled: bool = True) -> int:
    """Toggle non-reentrant torch.utils.checkpoint on every ResBlock / AttentionBlock."""
    n = 0
    flag = bool(enabled)
    for m in model.modules():
        if hasattr(m, "use_nonreentrant_ckpt"):
            m.use_nonreentrant_ckpt = flag
            n += 1
    return n


def set_window_attention(model: nn.Module, window_size: int = 8) -> int:
    """Set 3D window size on every AttentionBlock (0 = global attention)."""
    n = 0
    w = int(window_size)
    for m in model.modules():
        if isinstance(m, AttentionBlock):
            m.window_size = w
            n += 1
    return n


def set_cast_after_out(model: nn.Module, enabled: bool = True) -> int:
    """Toggle moving `.type(x.dtype)` after `self.out` on UNetModel."""
    n = 0
    flag = bool(enabled)
    for m in model.modules():
        if isinstance(m, UNetModel):
            m.cast_after_out = flag
            n += 1
    return n


def configure_unet_fast(
    model: nn.Module,
    *,
    unet_fast: bool = False,
    gn_bf16: bool = False,
    sdpa: bool = False,
    cast_after_out: bool = False,
    inplace_silu: bool = False,
    nonreentrant_ckpt: bool = False,
    window_attn: int = 0,
    compile_model: bool = False,
) -> tuple[nn.Module, dict]:
    """Apply U-Net memory and speed flags. All defaults are False/0 (exact legacy behaviour).

    ``unet_fast=True`` enables items 1-6: bf16 GroupNorm, SDPA attention, cast after
    ``self.out``, inplace SiLU + eager skip, non-reentrant checkpointing, and 8^3
    windowed bottleneck attention (unless ``window_attn`` is explicitly set).
    ``compile_model`` stays independent and off unless explicitly requested.
    """
    use_gn = bool(unet_fast or gn_bf16)
    use_sdpa = bool(unet_fast or sdpa)
    use_cast = bool(unet_fast or cast_after_out)
    use_silu = bool(unet_fast or inplace_silu)
    use_nr = bool(unet_fast or nonreentrant_ckpt)
    win = int(window_attn) if int(window_attn) > 0 else (8 if unet_fast else 0)

    info = {
        "gn_bf16": set_bf16_groupnorm(model, use_gn) if use_gn else 0,
        "sdpa": set_sdpa_attention(model, use_sdpa) if use_sdpa else 0,
        "cast_after_out": set_cast_after_out(model, use_cast) if use_cast else 0,
        "inplace_silu": set_inplace_silu(model, use_silu) if use_silu else 0,
        "nonreentrant_ckpt": set_nonreentrant_checkpoint(model, use_nr) if use_nr else 0,
        "window_attn": win if (set_window_attention(model, win) if win > 0 else 0) else 0,
        "compiled": False,
    }
    if compile_model:
        model = th.compile(model, mode="default")
        info["compiled"] = True
    return model, info


@dataclass
class CondFeatures:
    """Cached multi-scale conditioning features computed once per rollout.

    Only the active (conditioned) batch indices are stored and computed, so
    unconditioned samples in the same batch incur zero encoder compute and
    receive bit-for-bit identical outputs to the unconditional model.
    """

    active_idx: th.Tensor              # 1-D LongTensor of active batch indices
    inp_feat: th.Tensor                # [B_act, input_ch, D, H, W]
    scale_feats: list[th.Tensor]       # length == len(channel_mult), [B_act, enc_ch[l], D/2^l, ...]


class ConditionEncoder3D(nn.Module):
    """Lightweight multi-scale 3D encoder for (x_known * m, m) without whole-volume norm.

    At each scale:
      - mask is downsampled by 2x2x2 max-pooling (a 1-slice mask stays 1.0 down to 8^3);
      - given voxels are downsampled by 2x2x2 masked mean (amplitude never shrinks);
      - previous-scale features are downsampled by a stride-2 3x3x3 conv, concatenated
        with the pooled (v_s, m_s), and refined by two 3x3x3 conv + SiLU layers.
    """

    def __init__(
        self,
        in_channels: int = 1,
        enc_channels: tuple[int, ...] = (16, 32, 48, 64),
        dims: int = 3,
    ):
        super().__init__()
        self.dims = dims
        self.in_channels = in_channels
        self.enc_channels = tuple(int(c) for c in enc_channels)
        cond_in = in_channels + 1  # [x_known * m, m]

        self.down_convs = nn.ModuleList()
        self.blocks = nn.ModuleList()
        for level, ch in enumerate(self.enc_channels):
            if level == 0:
                blk_in = cond_in
            else:
                prev_ch = self.enc_channels[level - 1]
                stride = 2 if dims != 3 else (2, 2, 2)
                self.down_convs.append(conv_nd(dims, prev_ch, ch, 3, stride=stride, padding=1))
                blk_in = ch + cond_in
            self.blocks.append(
                nn.Sequential(
                    conv_nd(dims, blk_in, ch, 3, padding=1),
                    nn.SiLU(),
                    conv_nd(dims, ch, ch, 3, padding=1),
                    nn.SiLU(),
                )
            )

    def _pool_cond(self, v: th.Tensor, m: th.Tensor) -> tuple[th.Tensor, th.Tensor]:
        if self.dims == 3:
            m_next = F.max_pool3d(m, kernel_size=2, stride=2)
            num = F.avg_pool3d(v * m, kernel_size=2, stride=2)
            den = F.avg_pool3d(m, kernel_size=2, stride=2)
        elif self.dims == 2:
            m_next = F.max_pool2d(m, kernel_size=2, stride=2)
            num = F.avg_pool2d(v * m, kernel_size=2, stride=2)
            den = F.avg_pool2d(m, kernel_size=2, stride=2)
        else:
            m_next = F.max_pool1d(m, kernel_size=2, stride=2)
            num = F.avg_pool1d(v * m, kernel_size=2, stride=2)
            den = F.avg_pool1d(m, kernel_size=2, stride=2)
        v_next = th.where(den > 0.0, num / den.clamp_min(1e-6), th.zeros_like(num))
        return v_next, m_next

    def forward(self, x_known: th.Tensor, mask: th.Tensor) -> list[th.Tensor]:
        m = mask
        v = x_known * m
        feats: list[th.Tensor] = []
        f = None
        for level, block in enumerate(self.blocks):
            if level == 0:
                inp = th.cat([v, m], dim=1)
            else:
                v, m = self._pool_cond(v, m)
                f_down = self.down_convs[level - 1](f)
                inp = th.cat([f_down, v, m], dim=1)
            f = block(inp)
            feats.append(f)
        return feats


class CondInjection(nn.Module):
    """Zero-initialised injection from ConditionEncoder3D feature into a U-Net feature map.

    mode="add" (default): h + proj(f)
    mode="spade" (reserve): h + norm(h) * gamma(f) + beta(f), zero-init so step 0 == identity.
    """

    def __init__(self, cond_ch: int, target_ch: int, dims: int = 3, mode: str = "add"):
        super().__init__()
        if mode not in ("add", "spade"):
            raise ValueError(f"CondInjection mode must be 'add' or 'spade', got {mode!r}")
        self.mode = mode
        out_ch = target_ch * 2 if mode == "spade" else target_ch
        self.proj = zero_module(conv_nd(dims, cond_ch, out_ch, 1))

    def forward(self, h_act: th.Tensor, cond_feat: th.Tensor) -> th.Tensor:
        p = self.proj(cond_feat.to(dtype=h_act.dtype))
        if self.mode == "add":
            return h_act + p
        gamma, beta = th.chunk(p, 2, dim=1)
        ng = min(48, h_act.shape[1])
        while h_act.shape[1] % ng != 0:
            ng -= 1
        with th.autocast(device_type=h_act.device.type, enabled=False):
            h_norm = F.group_norm(h_act.float(), ng).to(dtype=h_act.dtype)
        return h_act + (h_norm * gamma + beta)


def _inject_active(h: th.Tensor, active_idx: th.Tensor, delta_or_out: th.Tensor, is_full_out: bool = False) -> th.Tensor:
    """Apply conditioning only on ``active_idx`` so unconditioned batch items are untouched bit-for-bit."""
    if active_idx.numel() == h.shape[0]:
        return delta_or_out if is_full_out else (h + delta_or_out)
    out = h.clone()
    out[active_idx] = delta_or_out if is_full_out else (h[active_idx] + delta_or_out)
    return out


class UNetModel(nn.Module):
    """The full UNet model with attention and timestep embedding.

    :param in_channels: channels in the input Tensor.
    :param model_channels: base channel count for the model.
    :param out_channels: channels in the output Tensor.
    :param num_res_blocks: number of residual blocks per downsample.
    :param attention_resolutions: a collection of downsample rates at which
        attention will take place. May be a set, list, or tuple.
        For example, if this contains 4, then at 4x downsampling, attention
        will be used.
    :param dropout: the dropout probability.
    :param channel_mult: channel multiplier for each level of the UNet.
    :param conv_resample: if True, use learned convolutions for upsampling and
        downsampling.
    :param dims: determines if the signal is 1D, 2D, or 3D.
    :param num_classes: if specified (as an int), then this model will be
        class-conditional with `num_classes` classes.
    :param use_checkpoint: use gradient checkpointing to reduce memory usage.
    :param num_heads: the number of attention heads in each attention layer.
    :param num_heads_channels: if specified, ignore num_heads and instead use
                               a fixed channel width per attention head.
    :param num_heads_upsample: works with num_heads to set a different number
                               of heads for upsampling. Deprecated.
    :param use_scale_shift_norm: use a FiLM-like conditioning mechanism.
    :param resblock_updown: use residual blocks for up/downsampling.
    :param use_new_attention_order: use a different attention pattern for potentially
                                    increased efficiency.
    """

    def __init__(
        self,
        image_size,
        in_channels,
        model_channels,
        out_channels,
        num_res_blocks,
        attention_resolutions,
        dropout=0,
        channel_mult=(1, 2, 4, 8),
        conv_resample=True,
        dims=2,
        num_classes=None,
        use_checkpoint=False,
        use_fp16=False,
        num_heads=1,
        num_head_channels=-1,
        num_heads_upsample=-1,
        use_scale_shift_norm=False,
        resblock_updown=False,
        use_new_attention_order=False,
        use_cond: bool = False,
        cond_channels: tuple[int, ...] = (16, 32, 48, 64),
        cond_mode: str = "add",
    ):
        super().__init__()

        if num_heads_upsample == -1:
            num_heads_upsample = num_heads

        self.image_size = image_size
        self.in_channels = in_channels
        self.model_channels = model_channels
        self.out_channels = out_channels
        self.num_res_blocks = num_res_blocks
        self.attention_resolutions = attention_resolutions
        self.dropout = dropout
        self.channel_mult = channel_mult
        self.conv_resample = conv_resample
        self.num_classes = num_classes
        self.use_checkpoint = use_checkpoint
        self.dtype = th.float16 if use_fp16 else th.float32
        self.num_heads = num_heads
        self.num_head_channels = num_head_channels
        self.num_heads_upsample = num_heads_upsample
        self.cast_after_out = False
        self.use_cond = bool(use_cond)
        self.cond_channels = tuple(int(c) for c in cond_channels)
        self.cond_mode = str(cond_mode)

        time_embed_dim = model_channels * 4
        self.time_embed = nn.Sequential(
            linear(model_channels, time_embed_dim),
            nn.SiLU(),
            linear(time_embed_dim, time_embed_dim),
        )

        if self.num_classes is not None:
            self.label_emb = nn.Embedding(num_classes, time_embed_dim)

        ch = input_ch = int(channel_mult[0] * model_channels)
        self.input_blocks = nn.ModuleList([TimestepEmbedSequential(conv_nd(dims, in_channels, ch, 3, padding=1))])
        self._feature_size = ch
        input_block_chans = [ch]
        self._enc_inject_blocks: dict[int, int] = {}
        self._enc_level_chans: list[int] = []
        ds = 1
        for level, mult in enumerate(channel_mult):
            for _ in range(num_res_blocks):
                layers = [
                    ResBlock(
                        ch,
                        time_embed_dim,
                        dropout,
                        out_channels=int(mult * model_channels),
                        dims=dims,
                        use_checkpoint=use_checkpoint,
                        use_scale_shift_norm=use_scale_shift_norm,
                    )
                ]
                ch = int(mult * model_channels)
                if ds in attention_resolutions:
                    layers.append(
                        AttentionBlock(
                            ch,
                            use_checkpoint=use_checkpoint,
                            num_heads=num_heads,
                            num_head_channels=num_head_channels,
                            use_new_attention_order=use_new_attention_order,
                        )
                    )
                self.input_blocks.append(TimestepEmbedSequential(*layers))
                self._feature_size += ch
                input_block_chans.append(ch)
            # Record last ResBlock index at this encoder scale (4 points: one per resolution)
            self._enc_inject_blocks[len(self.input_blocks) - 1] = level
            self._enc_level_chans.append(ch)
            if level != len(channel_mult) - 1:
                out_ch = ch
                self.input_blocks.append(
                    TimestepEmbedSequential(
                        ResBlock(
                            ch,
                            time_embed_dim,
                            dropout,
                            out_channels=out_ch,
                            dims=dims,
                            use_checkpoint=use_checkpoint,
                            use_scale_shift_norm=use_scale_shift_norm,
                            down=True,
                        )
                        if resblock_updown
                        else Downsample(ch, conv_resample, dims=dims, out_channels=out_ch)
                    )
                )
                ch = out_ch
                input_block_chans.append(ch)
                ds *= 2
                self._feature_size += ch

        self.middle_block = TimestepEmbedSequential(
            ResBlock(
                ch,
                time_embed_dim,
                dropout,
                dims=dims,
                use_checkpoint=use_checkpoint,
                use_scale_shift_norm=use_scale_shift_norm,
            ),
            AttentionBlock(
                ch,
                use_checkpoint=use_checkpoint,
                num_heads=num_heads,
                num_head_channels=num_head_channels,
                use_new_attention_order=use_new_attention_order,
            ),
            ResBlock(
                ch,
                time_embed_dim,
                dropout,
                dims=dims,
                use_checkpoint=use_checkpoint,
                use_scale_shift_norm=use_scale_shift_norm,
            ),
        )
        self._feature_size += ch

        self._mid_ch = ch
        self.output_blocks = nn.ModuleList([])
        self._dec_inject_blocks: dict[int, int] = {}
        self._dec_level_chans: list[int] = []
        for level, mult in list(enumerate(channel_mult))[::-1]:
            for i in range(num_res_blocks + 1):
                ich = input_block_chans.pop()
                layers = [
                    ResBlock(
                        ch + ich,
                        time_embed_dim,
                        dropout,
                        out_channels=int(model_channels * mult),
                        dims=dims,
                        use_checkpoint=use_checkpoint,
                        use_scale_shift_norm=use_scale_shift_norm,
                    )
                ]
                ch = int(model_channels * mult)
                if ds in attention_resolutions:
                    layers.append(
                        AttentionBlock(
                            ch,
                            use_checkpoint=use_checkpoint,
                            num_heads=num_heads_upsample,
                            num_head_channels=num_head_channels,
                            use_new_attention_order=use_new_attention_order,
                        )
                    )
                if level and i == num_res_blocks:
                    out_ch = ch
                    layers.append(
                        ResBlock(
                            ch,
                            time_embed_dim,
                            dropout,
                            out_channels=out_ch,
                            dims=dims,
                            use_checkpoint=use_checkpoint,
                            use_scale_shift_norm=use_scale_shift_norm,
                            up=True,
                        )
                        if resblock_updown
                        else Upsample(ch, conv_resample, dims=dims, out_channels=out_ch)
                    )
                    ds //= 2
                self.output_blocks.append(TimestepEmbedSequential(*layers))
                if i == 0:
                    # First ResBlock at this decoder resolution (4 points: one per resolution)
                    self._dec_inject_blocks[len(self.output_blocks) - 1] = level
                    self._dec_level_chans.append((level, ch))
                self._feature_size += ch

        self.out = nn.Sequential(
            normalization(ch),
            nn.SiLU(),
            zero_module(conv_nd(dims, input_ch, out_channels, 3, padding=1)),
        )

        # ---- Optional spatial voxel conditioning (Part B; off by default) ----
        if self.use_cond:
            n_levels = len(channel_mult)
            if len(self.cond_channels) != n_levels:
                raise ValueError(
                    f"cond_channels length {len(self.cond_channels)} != number of U-Net levels {n_levels}"
                )
            # Zero-initialised 2-channel input stem addition: mathematically identical to a
            # 3-channel conv [x_t, x_known*m, m], while preserving input_blocks.0.0.weight
            # shape and bit-exact cuDNN execution when unconditioned.
            self.cond_input_conv = zero_module(
                conv_nd(dims, in_channels + 1, input_ch, 3, padding=1, bias=False)
            )
            self.cond_encoder = ConditionEncoder3D(
                in_channels=in_channels,
                enc_channels=self.cond_channels,
                dims=dims,
            )
            # 9 zero-initialised injection points: 4 encoder + 1 middle + 4 decoder
            self.cond_inject_enc = nn.ModuleList([
                CondInjection(self.cond_channels[lvl], target_ch, dims=dims, mode=self.cond_mode)
                for lvl, target_ch in enumerate(self._enc_level_chans)
            ])
            self.cond_inject_mid = CondInjection(
                self.cond_channels[-1], self._mid_ch, dims=dims, mode=self.cond_mode
            )
            # Indexed by resolution level (0..n_levels-1)
            dec_ch_map = dict(self._dec_level_chans)
            self.cond_inject_dec = nn.ModuleList([
                CondInjection(self.cond_channels[lvl], dec_ch_map[lvl], dims=dims, mode=self.cond_mode)
                for lvl in range(n_levels)
            ])

    def cond_parameter_names(self) -> set[str]:
        """Exact set of state-dict keys belonging to the conditioning modules."""
        if not self.use_cond:
            return set()
        prefixes = ("cond_input_conv.", "cond_encoder.", "cond_inject_enc.", "cond_inject_mid.", "cond_inject_dec.")
        return {k for k in self.state_dict().keys() if k.startswith(prefixes)}

    def split_cond_parameters(self) -> dict[str, list[nn.Parameter]]:
        """Group trainable parameters into 'base', 'encoder', 'injections', and 'input_cond'."""
        groups: dict[str, list[nn.Parameter]] = {"base": [], "encoder": [], "injections": [], "input_cond": []}
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            if name.startswith("cond_encoder."):
                groups["encoder"].append(p)
            elif name.startswith(("cond_inject_enc.", "cond_inject_mid.", "cond_inject_dec.")):
                groups["injections"].append(p)
            elif name.startswith("cond_input_conv."):
                groups["input_cond"].append(p)
            else:
                groups["base"].append(p)
        return groups

    def encode_cond(
        self,
        x_known: th.Tensor | None,
        cond_mask: th.Tensor | None,
        cond_present: th.Tensor | None = None,
    ) -> CondFeatures | None:
        """Encode (x_known * m, m) ONCE per rollout on active (conditioned) batch samples only.

        Returns None when no sample is conditioned (or all masks are empty), so forward()
        takes the exact bit-identical unconditional path without running the encoder.
        """
        if not self.use_cond or x_known is None or cond_mask is None:
            return None
        B = cond_mask.shape[0]
        m = cond_mask.to(dtype=self.dtype)
        # Auto-gate empty masks to 0 so empty mask == gate 0 == unconditional bit-for-bit.
        non_empty = m.reshape(B, -1).amax(dim=1) > 0.5
        if cond_present is not None:
            present = cond_present.to(device=m.device).view(B) > 0.5
            active = non_empty & present
        else:
            active = non_empty
        if not bool(active.any()):
            return None

        active_idx = th.nonzero(active, as_tuple=False).view(-1)
        m_act = m[active_idx]
        xk_act = x_known[active_idx].to(dtype=self.dtype) * m_act
        inp_feat = self.cond_input_conv(th.cat([xk_act, m_act], dim=1))
        scale_feats = self.cond_encoder(xk_act, m_act)
        return CondFeatures(active_idx=active_idx, inp_feat=inp_feat, scale_feats=scale_feats)

    def convert_to_fp16(self):
        """Convert the torso of the model to float16."""
        self.input_blocks.apply(convert_module_to_f16)
        self.middle_block.apply(convert_module_to_f16)
        self.output_blocks.apply(convert_module_to_f16)

    def convert_to_fp32(self):
        """Convert the torso of the model to float32."""
        self.input_blocks.apply(convert_module_to_f32)
        self.middle_block.apply(convert_module_to_f32)
        self.output_blocks.apply(convert_module_to_f32)

    def forward(
        self,
        t,
        x,
        y=None,
        cond_feats: CondFeatures | None = None,
        x_known: th.Tensor | None = None,
        cond_mask: th.Tensor | None = None,
        cond_present: th.Tensor | None = None,
    ):
        """Apply the model to an input batch.

        :param x: an [N x C x ...] Tensor of inputs.
        :param timesteps: a 1-D batch of timesteps.
        :param y: an [N] Tensor of labels, if class-conditional.
        :param cond_feats: optional precomputed ``CondFeatures`` from ``encode_cond()``.
        :return: an [N x C x ...] Tensor of outputs.
        """
        timesteps = t
        assert (y is not None) == (
            self.num_classes is not None
        ), "must specify y if and only if the model is class-conditional"
        while timesteps.dim() > 1:
            print(timesteps.shape)
            timesteps = timesteps[:, 0]
        if timesteps.dim() == 0:
            timesteps = timesteps.repeat(x.shape[0])

        if self.use_cond and cond_feats is None and x_known is not None and cond_mask is not None:
            cond_feats = self.encode_cond(x_known, cond_mask, cond_present=cond_present)

        hs = []
        emb = self.time_embed(timestep_embedding(timesteps, self.model_channels))

        if self.num_classes is not None:
            assert y.shape == (x.shape[0],)
            emb = emb + self.label_emb(y)

        h = x.type(self.dtype)
        for idx, module in enumerate(self.input_blocks):
            h = module(h, emb)
            if cond_feats is not None:
                if idx == 0:
                    h = _inject_active(
                        h, cond_feats.active_idx, cond_feats.inp_feat.to(dtype=h.dtype), is_full_out=False
                    )
                elif idx in self._enc_inject_blocks:
                    lvl = self._enc_inject_blocks[idx]
                    h_act = self.cond_inject_enc[lvl](h[cond_feats.active_idx], cond_feats.scale_feats[lvl])
                    h = _inject_active(h, cond_feats.active_idx, h_act, is_full_out=True)
            hs.append(h)

        h = self.middle_block(h, emb)
        if cond_feats is not None:
            h_act = self.cond_inject_mid(h[cond_feats.active_idx], cond_feats.scale_feats[-1])
            h = _inject_active(h, cond_feats.active_idx, h_act, is_full_out=True)

        for idx, module in enumerate(self.output_blocks):
            h = th.cat([h, hs.pop()], dim=1)
            h = module(h, emb)
            if cond_feats is not None and idx in self._dec_inject_blocks:
                lvl = self._dec_inject_blocks[idx]
                h_act = self.cond_inject_dec[lvl](h[cond_feats.active_idx], cond_feats.scale_feats[lvl])
                h = _inject_active(h, cond_feats.active_idx, h_act, is_full_out=True)

        if self.cast_after_out:
            return self.out(h).type(x.dtype)
        h = h.type(x.dtype)
        return self.out(h)


class SuperResModel(UNetModel):
    """A UNetModel that performs super-resolution.

    Expects an extra kwarg `low_res` to condition on a low-resolution image.
    """

    def __init__(self, image_size, in_channels, *args, **kwargs):
        super().__init__(image_size, in_channels * 2, *args, **kwargs)

    def forward(self, x, timesteps, low_res=None, **kwargs):
        _, _, new_height, new_width = x.shape
        upsampled = F.interpolate(low_res, (new_height, new_width), mode="bilinear")
        x = th.cat([x, upsampled], dim=1)
        return super().forward(x, timesteps, **kwargs)


class EncoderUNetModel(nn.Module):
    """The half UNet model with attention and timestep embedding.

    For usage, see UNet.
    """

    def __init__(
        self,
        image_size,
        in_channels,
        model_channels,
        out_channels,
        num_res_blocks,
        attention_resolutions,
        dropout=0,
        channel_mult=(1, 2, 4, 8),
        conv_resample=True,
        dims=2,
        use_checkpoint=False,
        use_fp16=False,
        num_heads=1,
        num_head_channels=-1,
        num_heads_upsample=-1,
        use_scale_shift_norm=False,
        resblock_updown=False,
        use_new_attention_order=False,
        pool="adaptive",
    ):
        super().__init__()

        if num_heads_upsample == -1:
            num_heads_upsample = num_heads

        self.in_channels = in_channels
        self.model_channels = model_channels
        self.out_channels = out_channels
        self.num_res_blocks = num_res_blocks
        self.attention_resolutions = attention_resolutions
        self.dropout = dropout
        self.channel_mult = channel_mult
        self.conv_resample = conv_resample
        self.use_checkpoint = use_checkpoint
        self.dtype = th.float16 if use_fp16 else th.float32
        self.num_heads = num_heads
        self.num_head_channels = num_head_channels
        self.num_heads_upsample = num_heads_upsample
        self.cast_after_out = False
        self.use_cond = bool(use_cond)
        self.cond_channels = tuple(int(c) for c in cond_channels)
        self.cond_mode = str(cond_mode)

        time_embed_dim = model_channels * 4
        self.time_embed = nn.Sequential(
            linear(model_channels, time_embed_dim),
            nn.SiLU(),
            linear(time_embed_dim, time_embed_dim),
        )

        ch = int(channel_mult[0] * model_channels)
        self.input_blocks = nn.ModuleList([TimestepEmbedSequential(conv_nd(dims, in_channels, ch, 3, padding=1))])
        self._feature_size = ch
        input_block_chans = [ch]
        self._enc_inject_blocks: dict[int, int] = {}
        self._enc_level_chans: list[int] = []
        ds = 1
        for level, mult in enumerate(channel_mult):
            for _ in range(num_res_blocks):
                layers = [
                    ResBlock(
                        ch,
                        time_embed_dim,
                        dropout,
                        out_channels=int(mult * model_channels),
                        dims=dims,
                        use_checkpoint=use_checkpoint,
                        use_scale_shift_norm=use_scale_shift_norm,
                    )
                ]
                ch = int(mult * model_channels)
                if ds in attention_resolutions:
                    layers.append(
                        AttentionBlock(
                            ch,
                            use_checkpoint=use_checkpoint,
                            num_heads=num_heads,
                            num_head_channels=num_head_channels,
                            use_new_attention_order=use_new_attention_order,
                        )
                    )
                self.input_blocks.append(TimestepEmbedSequential(*layers))
                self._feature_size += ch
                input_block_chans.append(ch)
            # Record last ResBlock index at this encoder scale (4 points: one per resolution)
            self._enc_inject_blocks[len(self.input_blocks) - 1] = level
            self._enc_level_chans.append(ch)
            if level != len(channel_mult) - 1:
                out_ch = ch
                self.input_blocks.append(
                    TimestepEmbedSequential(
                        ResBlock(
                            ch,
                            time_embed_dim,
                            dropout,
                            out_channels=out_ch,
                            dims=dims,
                            use_checkpoint=use_checkpoint,
                            use_scale_shift_norm=use_scale_shift_norm,
                            down=True,
                        )
                        if resblock_updown
                        else Downsample(ch, conv_resample, dims=dims, out_channels=out_ch)
                    )
                )
                ch = out_ch
                input_block_chans.append(ch)
                ds *= 2
                self._feature_size += ch

        self.middle_block = TimestepEmbedSequential(
            ResBlock(
                ch,
                time_embed_dim,
                dropout,
                dims=dims,
                use_checkpoint=use_checkpoint,
                use_scale_shift_norm=use_scale_shift_norm,
            ),
            AttentionBlock(
                ch,
                use_checkpoint=use_checkpoint,
                num_heads=num_heads,
                num_head_channels=num_head_channels,
                use_new_attention_order=use_new_attention_order,
            ),
            ResBlock(
                ch,
                time_embed_dim,
                dropout,
                dims=dims,
                use_checkpoint=use_checkpoint,
                use_scale_shift_norm=use_scale_shift_norm,
            ),
        )
        self._feature_size += ch
        self.pool = pool
        if pool == "adaptive":
            self.out = nn.Sequential(
                normalization(ch),
                nn.SiLU(),
                nn.AdaptiveAvgPool2d((1, 1)),
                zero_module(conv_nd(dims, ch, out_channels, 1)),
                nn.Flatten(),
            )
        elif pool == "attention":
            assert num_head_channels != -1
            self.out = nn.Sequential(
                normalization(ch),
                nn.SiLU(),
                AttentionPool2d((image_size // ds), ch, num_head_channels, out_channels),
            )
        elif pool == "spatial":
            self.out = nn.Sequential(
                nn.Linear(self._feature_size, 2048),
                nn.ReLU(),
                nn.Linear(2048, self.out_channels),
            )
        elif pool == "spatial_v2":
            self.out = nn.Sequential(
                nn.Linear(self._feature_size, 2048),
                normalization(2048),
                nn.SiLU(),
                nn.Linear(2048, self.out_channels),
            )
        else:
            raise NotImplementedError(f"Unexpected {pool} pooling")

    def convert_to_fp16(self):
        """Convert the torso of the model to float16."""
        self.input_blocks.apply(convert_module_to_f16)
        self.middle_block.apply(convert_module_to_f16)

    def convert_to_fp32(self):
        """Convert the torso of the model to float32."""
        self.input_blocks.apply(convert_module_to_f32)
        self.middle_block.apply(convert_module_to_f32)

    def forward(self, x, timesteps):
        """Apply the model to an input batch.

        :param x: an [N x C x ...] Tensor of inputs.
        :param timesteps: a 1-D batch of timesteps.
        :return: an [N x K] Tensor of outputs.
        """
        emb = self.time_embed(timestep_embedding(timesteps, self.model_channels))

        results = []
        h = x.type(self.dtype)
        for module in self.input_blocks:
            h = module(h, emb)
            if self.pool.startswith("spatial"):
                results.append(h.type(x.dtype).mean(dim=(2, 3)))
        h = self.middle_block(h, emb)
        if self.pool.startswith("spatial"):
            results.append(h.type(x.dtype).mean(dim=(2, 3)))
            h = th.cat(results, axis=-1)
            return self.out(h)
        else:
            h = h.type(x.dtype)
            return self.out(h)


NUM_CLASSES = 1000


class UNetModelWrapper(UNetModel):
    def __init__(
        self,
        dim,
        num_channels,
        num_res_blocks,
        channel_mult=None,
        learn_sigma=False,
        class_cond=False,
        num_classes=NUM_CLASSES,
        use_checkpoint=False,
        attention_resolutions="16",
        num_heads=1,
        num_head_channels=-1,
        num_heads_upsample=-1,
        use_scale_shift_norm=False,
        dropout=0,
        resblock_updown=False,
        use_fp16=False,
        use_new_attention_order=False,
        dims=None,
        use_cond: bool = False,
        cond_channels: tuple[int, ...] = (16, 32, 48, 64),
        cond_mode: str = "add",
    ):
        """Dim (tuple): (C, H, W) for 2D or (C, D, H, W) for 3D volumes."""
        spatial_shape = dim[1:]
        inferred_dims = len(spatial_shape)
        if dims is None:
            dims = inferred_dims
        if dims not in (2, 3):
            raise ValueError(f"Unsupported dims={dims}; expected 2 or 3")
        if inferred_dims != dims:
            raise ValueError(f"Inferred {inferred_dims}D input from dim={dim}, but dims={dims} was provided")

        image_size = spatial_shape[-1]
        if channel_mult is None:
            if image_size == 512:
                channel_mult = (0.5, 1, 1, 2, 2, 4, 4)
            elif image_size == 256:
                channel_mult = (1, 1, 2, 2, 4, 4)
            elif image_size == 128:
                channel_mult = (1, 1, 2, 3, 4)
            elif image_size == 64:
                channel_mult = (1, 2, 2, 4)
            elif image_size == 32:
                channel_mult = (1, 2, 2, 2)
            elif image_size == 28:
                channel_mult = (1, 2, 2)
            else:
                raise ValueError(f"unsupported image size: {image_size}")
        else:
            channel_mult = list(channel_mult)

        attention_ds = []
        for res in attention_resolutions.split(","):
            attention_ds.append(image_size // int(res))

        return super().__init__(
            image_size=image_size,
            in_channels=dim[0],
            model_channels=num_channels,
            out_channels=(dim[0] if not learn_sigma else dim[0] * 2),
            num_res_blocks=num_res_blocks,
            attention_resolutions=tuple(attention_ds),
            dropout=dropout,
            channel_mult=channel_mult,
            num_classes=(num_classes if class_cond else None),
            use_checkpoint=use_checkpoint,
            use_fp16=use_fp16,
            num_heads=num_heads,
            num_head_channels=num_head_channels,
            num_heads_upsample=num_heads_upsample,
            use_scale_shift_norm=use_scale_shift_norm,
            resblock_updown=resblock_updown,
            use_new_attention_order=use_new_attention_order,
            dims=dims,
            use_cond=use_cond,
            cond_channels=cond_channels,
            cond_mode=cond_mode,
        )

    def forward(
        self,
        t,
        x,
        y=None,
        cond_feats: CondFeatures | None = None,
        x_known: th.Tensor | None = None,
        cond_mask: th.Tensor | None = None,
        cond_present: th.Tensor | None = None,
        *args,
        **kwargs,
    ):
        return super().forward(
            t,
            x,
            y=y,
            cond_feats=cond_feats,
            x_known=x_known,
            cond_mask=cond_mask,
            cond_present=cond_present,
        )


def load_base_into_cond_model(model: nn.Module, state_dict: dict, verbose: bool = True) -> list[str]:
    """Load a base (unconditional) or conditional state_dict into ``model``.

    When ``model`` has conditioning enabled and ``state_dict`` is from a base checkpoint,
    allows missing keys ONLY for the exact zero-initialised conditioning parameters,
    rejects any unexpected keys or missing base keys, and logs the missing names.
    """
    allowed_missing = model.cond_parameter_names() if hasattr(model, "cond_parameter_names") else set()
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if unexpected:
        raise RuntimeError(f"Unexpected keys when loading checkpoint: {unexpected[:10]} (total {len(unexpected)})")
    bad_missing = [k for k in missing if k not in allowed_missing]
    if bad_missing:
        raise RuntimeError(
            f"Missing non-conditioning keys when loading checkpoint: {bad_missing[:10]} (total {len(bad_missing)})"
        )
    if verbose and missing:
        print(
            f"[cond] Loaded base checkpoint; {len(missing)} new conditioning parameters left at init "
            f"(zero-init injections & input stem): {', '.join(missing[:8])}"
            + (f", ... (+{len(missing) - 8} more)" if len(missing) > 8 else "")
        )
    return list(missing)
