"""Generator backbones for the backbone study.

Three arms, all callable as ``model(t=t, x=x, y=None)`` like the base U-Net,
so the training loop, reflow, samplers and diagnostics are unchanged:

  unet_base    A. The current ADM-derived U-Net, built exactly as train.py
                  built it. Same state-dict keys, so E100 and every older
                  checkpoint load with strict=True.
  unet_local   B. A with every whole-volume operation removed:
                  - GroupNorm(48) -> per-voxel normalisation over channels
                    (``norm``: "layer" centres and scales, "rms" scales only,
                    "group" keeps GroupNorm);
                  - the global attention in the middle block removed
                    (``bottleneck_attn=False``);
                  - conv padding mode (``padding_mode``) as a separate flag,
                    so its effect on the faces can be isolated.
  convnext_v2  C. U-Net of ConvNeXt V2 blocks: 7^3 depthwise conv, per-voxel
                  LayerNorm, time as scale and shift on the normalisation,
                  4x MLP with GRN. ``grn=False`` gives the V1-style block.

Global operations left in each arm (what the study is about):
  A: GroupNorm statistics over the whole volume, global bottleneck attention.
  B: none.
  C: GRN (per-channel L2 norm over the whole volume, divided by its mean over
     channels; the ratio is size-invariant for a stationary field).

Use ``build_flow`` to construct and ``load_flow_from_checkpoint`` to restore;
the backbone and its settings are read from the checkpoint's saved args
(checkpoints without them are A), or from ``backbone.json`` next to a bare
state dict.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _torch_checkpoint

from .nn import timestep_embedding
from .unet import (
    AttentionBlock,
    UNetModelWrapper,
    configure_unet_fast,
    load_base_into_cond_model,
    set_sdpa_attention,
)

BACKBONES = ("unet_base", "unet_local", "convnext_v2")
PADDING_MODES = ("zeros", "replicate", "reflect", "circular")


# =====================================================================
# Shared pieces
# =====================================================================
class ChannelNorm(nn.Module):
    """Normalisation over channels at each voxel; no spatial statistics.

    Works on (N, C, ...) tensors of any spatial rank. ``kind="layer"``
    subtracts the channel mean and divides by the channel std (LayerNorm over
    channels); ``kind="rms"`` only divides by the channel RMS (EDM2-style pixel
    norm). Learnable per-channel scale and shift, the same parameter count as
    the GroupNorm it replaces.
    """

    def __init__(self, channels: int, kind: str = "layer", eps: float = 1e-6):
        super().__init__()
        if kind not in ("layer", "rms"):
            raise ValueError(f"ChannelNorm kind must be 'layer' or 'rms', got {kind!r}")
        self.kind = kind
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        if self.kind == "layer":
            xf = xf - xf.mean(dim=1, keepdim=True)
        xf = xf * torch.rsqrt(xf.pow(2).mean(dim=1, keepdim=True) + self.eps)
        shape = (1, -1) + (1,) * (x.dim() - 2)
        return (xf * self.weight.view(shape) + self.bias.view(shape)).type(x.dtype)

    def extra_repr(self) -> str:
        return f"{self.weight.numel()}, kind={self.kind}"


def _timesteps(t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Same handling of t as the base U-Net: (N,), (N, 1, ...) or scalar."""
    while t.dim() > 1:
        t = t[:, 0]
    if t.dim() == 0:
        t = t.repeat(x.shape[0])
    return t


def set_padding_mode(model: nn.Module, mode: str) -> int:
    """Set the padding mode of every padded Conv3d in ``model``. Returns the count."""
    if mode not in PADDING_MODES:
        raise ValueError(f"padding_mode must be one of {PADDING_MODES}, got {mode!r}")
    n = 0
    for m in model.modules():
        if isinstance(m, nn.Conv3d) and any(int(p) > 0 for p in m.padding):
            # Conv3d computes _reversed_padding_repeated_twice in __init__ for any
            # mode, so switching the attribute is enough for _conv_forward.
            m.padding_mode = mode
            n += 1
    return n


# =====================================================================
# A. Base U-Net
# =====================================================================
def build_unet_base(
    input_shape,
    num_channels: int = 48,
    num_res_blocks: int = 2,
    use_checkpoint: bool = False,
    use_cond: bool = False,
    cond_channels=(16, 32, 48, 64),
    cond_mode: str = "add",
    **_unused,
) -> nn.Module:
    """The generator exactly as train.py constructs it (do not change: keys must match E100)."""
    return UNetModelWrapper(
        tuple(input_shape), num_channels=num_channels, num_res_blocks=num_res_blocks,
        num_classes=1, class_cond=False, dims=3, attention_resolutions="999999",
        use_checkpoint=use_checkpoint, use_fp16=False, dropout=0.0,
        resblock_updown=False, use_scale_shift_norm=False,
        use_cond=bool(use_cond), cond_channels=tuple(cond_channels), cond_mode=str(cond_mode),
    )


# =====================================================================
# B. Modified base: local operations only
# =====================================================================
def build_unet_local(input_shape, num_channels: int = 48, num_res_blocks: int = 2,
                     use_checkpoint: bool = False, norm: str = "layer",
                     bottleneck_attn: bool = False, padding_mode: str = "zeros",
                     **_unused) -> nn.Module:
    """A with GroupNorm replaced, the middle-block attention removed and the padding mode set.

    The layer layout is A's, so the parameter count differs from A only by the
    removed attention block (and is identical when ``bottleneck_attn=True``).
    """
    if norm != "group":
        # Build with the per-voxel norm in place of GroupNorm(48, .), so any width works
        # (GroupNorm(48) needs every width divisible by 48). Same parameter names.
        from . import unet as _unet
        original = _unet.normalization
        _unet.normalization = lambda ch: ChannelNorm(ch, kind=norm, eps=1e-6)
        try:
            model = build_unet_base(input_shape, num_channels, num_res_blocks, use_checkpoint)
        finally:
            _unet.normalization = original
    else:
        model = build_unet_base(input_shape, num_channels, num_res_blocks, use_checkpoint)

    if norm != "group":
        replaced = 0
        for parent in model.modules():
            for name, child in list(parent.named_children()):
                if isinstance(child, nn.GroupNorm):
                    setattr(parent, name, ChannelNorm(child.num_channels, kind=norm, eps=1e-6))
                    replaced += 1
        if replaced == 0 and not any(isinstance(m, ChannelNorm) for m in model.modules()):
            raise RuntimeError("unet_local: no normalisation layer found")

    if not bottleneck_attn:
        mid = model.middle_block
        idx = [i for i, m in enumerate(mid) if isinstance(m, AttentionBlock)]
        if len(idx) != 1:
            raise RuntimeError(f"unet_local: expected one attention block in the middle block, found {len(idx)}")
        mid[idx[0]] = nn.Identity()
    if any(isinstance(m, AttentionBlock) for m in model.modules()) and not bottleneck_attn:
        raise RuntimeError("unet_local: attention left outside the middle block")

    set_padding_mode(model, padding_mode)
    return model


# =====================================================================
# C. ConvNeXt V2 U-Net
# =====================================================================
def fft_depthwise_conv3d(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
    """Depthwise 3D convolution (zero padding, 'same' output, odd kernel) computed by FFT.

    Exactly the operation of nn.Conv3d(C, C, K, padding=K // 2, groups=C), up to
    float32 rounding: per channel, y = irfft(rfft(x) * conj(rfft(w))) is the circular
    cross-correlation, and with the FFT size L >= S + K // 2 per axis the wrap-around
    only reads zero padding once the result is rolled by K // 2. Everything is
    standard cuFFT and elementwise work, so autograd supplies the backward pass and
    no custom kernel is needed. Runs in float32 (cuFFT half precision only covers
    powers of two). weight: (C, 1, K, K, K), same parameter as the Conv3d it replaces.
    """
    C, k = weight.shape[0], weight.shape[-1]
    p = k // 2
    spatial = x.shape[-3:]
    L = [((s + p + 7) // 8) * 8 for s in spatial]
    dims = (-3, -2, -1)
    xf = torch.fft.rfftn(x.float(), s=L, dim=dims)
    wf = torch.fft.rfftn(weight.float().view(1, C, k, k, k), s=L, dim=dims)
    y = torch.fft.irfftn(xf * wf.conj(), s=L, dim=dims)
    y = torch.roll(y, shifts=(p, p, p), dims=dims)[..., :spatial[0], :spatial[1], :spatial[2]]
    if bias is not None:
        y = y + bias.float().view(1, C, 1, 1, 1)
    return y.to(x.dtype)


class GRN3d(nn.Module):
    """Global Response Normalization (ConvNeXt V2) for channels-last 3D tensors (N, D, H, W, C)."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1, 1, 1, 1, dim))
        self.beta = nn.Parameter(torch.zeros(1, 1, 1, 1, dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # The norm is accumulated in float32 without materialising a float32 copy of
        # the 4x-wide hidden tensor; the rest runs in the input's dtype (bf16 under AMP).
        gx = torch.linalg.vector_norm(x, ord=2, dim=(1, 2, 3), keepdim=True, dtype=torch.float32)
        nx = (gx / (gx.mean(dim=-1, keepdim=True) + self.eps)).to(x.dtype)
        return self.gamma.to(x.dtype) * (x * nx) + self.beta.to(x.dtype) + x


class ConvNeXtV2Block3d(nn.Module):
    """dwconv k^3 -> LayerNorm (+ time scale/shift) -> Linear 4x -> GELU -> GRN -> Linear, residual.

    The last projection is zero-initialised, so each block starts as the
    identity (the ADM U-Net does the same with its zero_module out conv).
    """

    def __init__(self, dim: int, emb_dim: int, kernel_size: int = 7, mlp_ratio: int = 4,
                 grn: bool = True, padding_mode: str = "zeros", use_checkpoint: bool = False,
                 channels_last: bool = False, dw_impl: str = "auto"):
        super().__init__()
        if dw_impl == "auto":
            # Measured on the A100 (torch 2.3.1, cuDNN 8.9.2), forward + backward:
            # FFT is faster than either Conv3d path for kernels >= 5 at every level of
            # arm C (7^3 at 48 x 64^3: 59 ms vs 449 contiguous, 815 channels-last);
            # for 3^3 the contiguous Conv3d is faster.
            dw_impl = "fft" if (kernel_size >= 5 and padding_mode == "zeros") else "conv"
        if dw_impl not in ("conv", "fft"):
            raise ValueError(f"dw_impl must be 'auto', 'conv' or 'fft', got {dw_impl!r}")
        if dw_impl == "fft" and padding_mode != "zeros":
            raise ValueError("dw_impl='fft' supports zero padding only")
        # "conv": nn.Conv3d (cuDNN with channels-last); "fft": the same convolution by
        # FFT (fft_depthwise_conv3d), same weights, so it can be switched at any time.
        self.dw_impl = dw_impl
        # channels_last: PyTorch routes depthwise convolutions on 5-D tensors to cuDNN only
        # in the channels-last memory format. With cuDNN 8.9.2 that path measured 1.8-5x
        # SLOWER than the contiguous fallback, so it is off by default. Same maths.
        self.channels_last = channels_last
        hidden = int(mlp_ratio * dim)
        self.dwconv = nn.Conv3d(dim, dim, kernel_size, padding=kernel_size // 2, groups=dim,
                                padding_mode=padding_mode)
        self.norm = nn.LayerNorm(dim, eps=1e-6, elementwise_affine=False)
        self.emb = nn.Sequential(nn.SiLU(), nn.Linear(emb_dim, 2 * dim))
        nn.init.zeros_(self.emb[1].weight)
        nn.init.zeros_(self.emb[1].bias)
        self.pw1 = nn.Linear(dim, hidden)
        self.act = nn.GELU()
        self.grn = GRN3d(hidden) if grn else nn.Identity()
        self.pw2 = nn.Linear(hidden, dim)
        nn.init.zeros_(self.pw2.weight)
        nn.init.zeros_(self.pw2.bias)
        self.use_checkpoint = use_checkpoint

    def _forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        if self.dw_impl == "fft":
            h = fft_depthwise_conv3d(x, self.dwconv.weight, self.dwconv.bias).permute(0, 2, 3, 4, 1)
        else:
            xin = x.contiguous(memory_format=torch.channels_last_3d) if self.channels_last else x
            h = self.dwconv(xin).permute(0, 2, 3, 4, 1)     # (N, D, H, W, C); a free view when channels-last
        h = self.norm(h)
        scale, shift = self.emb(emb).chunk(2, dim=-1)
        h = h * (1 + scale[:, None, None, None, :]) + shift[:, None, None, None, :]
        h = self.pw2(self.grn(self.act(self.pw1(h))))
        return x + h.permute(0, 4, 1, 2, 3)

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        if self.use_checkpoint and torch.is_grad_enabled():
            return _torch_checkpoint(self._forward, x, emb, use_reentrant=False)
        return self._forward(x, emb)


class ConvNeXtV2UNet3d(nn.Module):
    """U-Net with ConvNeXt V2 blocks at every level.

    Four levels and three downsamplings for a 64^3 input, as the base U-Net;
    widths ``width * channel_mult`` double per level (48 at full resolution, as
    the base) and the encoder depths follow ConvNeXt-T (3, 3, 9, 3), mirrored in
    the decoder. That puts the parameter count at 0.93x the base U-Net. Down: per-voxel LayerNorm + 2^3 conv,
    stride 2 (ConvNeXt). Up: nearest x2 + 3^3 conv (as the base). Skips are
    concatenated and merged with a 1^3 conv. Input sides must be divisible by
    2^(levels-1).
    """

    def __init__(self, input_shape, width: int = 48, channel_mult=(1, 2, 4, 8),
                 depths=(3, 3, 9, 3), mid_depth: int = 2, dec_depths=None,
                 kernel_size: int = 7, mlp_ratio: int = 4, grn: bool = True,
                 padding_mode: str = "zeros", use_checkpoint: bool = False, channels_last: bool = False,
                 dw_impl: str = "auto"):
        super().__init__()
        in_ch = int(input_shape[0])
        dims = [int(width * m) for m in channel_mult]
        depths = list(depths)
        dec_depths = list(dec_depths) if dec_depths is not None else list(depths)
        if not (len(depths) == len(dec_depths) == len(dims)):
            raise ValueError("depths, dec_depths and channel_mult must have the same length")
        self.width = int(width)
        self.n_levels = len(dims)
        emb_dim = 4 * self.width

        def block(d):
            return ConvNeXtV2Block3d(d, emb_dim, kernel_size, mlp_ratio, grn, padding_mode, use_checkpoint,
                                     channels_last, dw_impl)

        self.time_embed = nn.Sequential(nn.Linear(self.width, emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim))
        self.stem = nn.Conv3d(in_ch, dims[0], 3, padding=1, padding_mode=padding_mode)

        self.enc = nn.ModuleList([nn.ModuleList([block(d) for _ in range(n)]) for d, n in zip(dims, depths)])
        self.down = nn.ModuleList([
            nn.Sequential(ChannelNorm(dims[i], "layer"), nn.Conv3d(dims[i], dims[i + 1], 2, stride=2))
            for i in range(self.n_levels - 1)
        ])
        self.mid = nn.ModuleList([block(dims[-1]) for _ in range(mid_depth)])

        self.up = nn.ModuleList()      # decoder step j >= 1 uses up[j - 1]
        self.merge = nn.ModuleList()
        self.dec = nn.ModuleList()
        for j, i in enumerate(reversed(range(self.n_levels))):
            if j > 0:
                self.up.append(nn.Sequential(
                    nn.Upsample(scale_factor=2, mode="nearest"),
                    nn.Conv3d(dims[i + 1], dims[i], 3, padding=1, padding_mode=padding_mode),
                ))
            self.merge.append(nn.Conv3d(2 * dims[i], dims[i], 1))
            self.dec.append(nn.ModuleList([block(dims[i]) for _ in range(dec_depths[i])]))

        self.head_norm = ChannelNorm(dims[0], "layer")
        self.head = nn.Conv3d(dims[0], in_ch, 3, padding=1, padding_mode=padding_mode)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, t, x, y=None, *args, **kwargs):
        t = _timesteps(t, x)
        emb = self.time_embed(timestep_embedding(t, self.width).to(x.dtype))
        h = self.stem(x)
        skips = []
        for i in range(self.n_levels):
            for blk in self.enc[i]:
                h = blk(h, emb)
            skips.append(h)
            if i < self.n_levels - 1:
                h = self.down[i](h)
        for blk in self.mid:
            h = blk(h, emb)
        for j, i in enumerate(reversed(range(self.n_levels))):
            if j > 0:
                h = self.up[j - 1](h)
            h = self.merge[j](torch.cat([h, skips[i]], dim=1))
            for blk in self.dec[j]:
                h = blk(h, emb)
        return self.head(F.silu(self.head_norm(h)))


def build_convnext_v2(input_shape, use_checkpoint: bool = False, width: int = 48,
                      channel_mult=(1, 2, 4, 8), depths=(3, 3, 9, 3), mid_depth: int = 2,
                      dec_depths=None, kernel_size: int = 7, mlp_ratio: int = 4, grn: bool = True,
                      padding_mode: str = "zeros", channels_last: bool = False, dw_impl: str = "auto",
                      **_unused) -> nn.Module:
    return ConvNeXtV2UNet3d(input_shape, width=width, channel_mult=channel_mult, depths=depths,
                            mid_depth=mid_depth, dec_depths=dec_depths, kernel_size=kernel_size,
                            mlp_ratio=mlp_ratio, grn=grn, padding_mode=padding_mode,
                            use_checkpoint=use_checkpoint, channels_last=channels_last, dw_impl=dw_impl)


# =====================================================================
# Factory, args, checkpoints
# =====================================================================
_BUILDERS = {
    "unet_base": build_unet_base,
    "unet_local": build_unet_local,
    "convnext_v2": build_convnext_v2,
}


def build_flow(input_shape, backbone: str = "unet_base", **kwargs) -> nn.Module:
    if backbone not in _BUILDERS:
        raise ValueError(f"unknown backbone {backbone!r}; choose from {BACKBONES}")
    return _BUILDERS[backbone](tuple(input_shape), **kwargs)


def _get(args, key, default):
    if args is None:
        return default
    if isinstance(args, dict):
        return args.get(key, default)
    return getattr(args, key, default)


def _tuple(v):
    """(1, 2), [1, 2], "1,2" or "1 2" -> (1, 2); None or "" -> None."""
    if v is None:
        return None
    if isinstance(v, str):
        v = [x for x in v.replace(",", " ").split() if x]
        if not v:
            return None
    return tuple(int(x) for x in v)


def backbone_config_from_args(args, use_checkpoint: bool | None = None) -> dict[str, Any]:
    """{'backbone': name, **kwargs} from ScriptArguments or a saved args dict.

    Missing fields fall back to the defaults below, so a checkpoint saved
    before the study (no ``backbone`` key) resolves to the base U-Net.
    """
    name = _get(args, "backbone", "unet_base")
    ckpt = bool(_get(args, "unet_use_checkpoint", False)) if use_checkpoint is None else bool(use_checkpoint)
    cfg: dict[str, Any] = {"backbone": name, "use_checkpoint": ckpt}
    if name in ("unet_base", "unet_local"):
        cfg["num_channels"] = int(_get(args, "unet_num_channels", 48))
        cfg["num_res_blocks"] = int(_get(args, "unet_num_res_blocks", 2))
        if bool(_get(args, "cond", False)) or bool(_get(args, "use_cond", False)) or bool(_get(args, "cond_finetune", False)):
            cfg["use_cond"] = True
            cc = _tuple(_get(args, "cond_channels", (16, 32, 48, 64)))
            cfg["cond_channels"] = cc if cc is not None else (16, 32, 48, 64)
            cfg["cond_mode"] = "spade" if bool(_get(args, "cond_spade", False)) else str(_get(args, "cond_mode", "add"))
    if name == "unet_local":
        cfg["norm"] = str(_get(args, "bb_norm", "layer"))
        cfg["bottleneck_attn"] = bool(_get(args, "bb_bottleneck_attn", False))
        cfg["padding_mode"] = str(_get(args, "bb_padding_mode", "zeros"))
    if name == "convnext_v2":
        cfg["width"] = int(_get(args, "cnx_width", 48))
        cfg["channel_mult"] = _tuple(_get(args, "cnx_channel_mult", (1, 2, 4, 8)))
        cfg["depths"] = _tuple(_get(args, "cnx_depths", (3, 3, 9, 3)))
        cfg["dec_depths"] = _tuple(_get(args, "cnx_dec_depths", None))
        cfg["mid_depth"] = int(_get(args, "cnx_mid_depth", 2))
        cfg["kernel_size"] = int(_get(args, "cnx_kernel_size", 7))
        cfg["mlp_ratio"] = int(_get(args, "cnx_mlp_ratio", 4))
        cfg["grn"] = bool(_get(args, "cnx_grn", True))
        cfg["channels_last"] = bool(_get(args, "cnx_channels_last", False))
        cfg["dw_impl"] = str(_get(args, "cnx_dw_impl", "auto"))
        cfg["padding_mode"] = str(_get(args, "bb_padding_mode", "zeros"))
    return cfg


def apply_unet_fast_from_args(model: nn.Module, args, allow_compile: bool = True) -> tuple[nn.Module, dict]:
    """Apply U-Net fast flags from the CURRENT run's ScriptArguments or a dict (defaults off = no-op).

    Never call this with a checkpoint's saved args: speed flags are chosen at run time.
    ``unet_cast_after_out`` is inference-only and is not read here (see configure_unet_fast).
    """
    w = _get(args, "unet_window_attn", -1)
    return configure_unet_fast(
        model,
        unet_fast=bool(_get(args, "unet_fast", False)),
        gn_bf16=bool(_get(args, "unet_gn_bf16", False)),
        sdpa=bool(_get(args, "unet_sdpa", False)),
        inplace_silu=bool(_get(args, "unet_inplace_silu", False)),
        nonreentrant_ckpt=bool(_get(args, "unet_nonreentrant_ckpt", False)),
        window_attn=-1 if w is None else int(w),
        compile_model=bool(allow_compile and _get(args, "unet_compile", False)),
    )


def build_flow_from_args(args, input_shape, use_checkpoint: bool | None = None) -> nn.Module:
    cfg = backbone_config_from_args(args, use_checkpoint=use_checkpoint)
    name = cfg.pop("backbone")
    # Speed flags (--unet-fast etc.) are deliberately NOT applied here: this is also the
    # checkpoint loader's path, and a checkpoint's saved training flags must never change
    # how it runs later. Callers apply flags for the current run via apply_unet_fast_from_args.
    return build_flow(input_shape, name, **cfg)


def write_backbone_json(path: Path, args, input_shape) -> None:
    """Sidecar for the bare state dicts (ckpt.pth, ckpt_ema.pth), which carry no args."""
    cfg = backbone_config_from_args(args, use_checkpoint=False)
    cfg.pop("use_checkpoint")
    cfg["input_shape"] = [int(v) for v in input_shape]
    cfg["sigma_dc"] = _get(args, "sigma_dc", None)
    Path(path).write_text(json.dumps(cfg, indent=1), encoding="utf-8")


def load_flow_from_checkpoint(path, device="cpu", input_shape=None, prefer_ema: bool = True,
                              args_override: dict | None = None):
    """Load any arm's checkpoint. Returns (model in eval mode, info dict).

    Full checkpoints (ckpt_epoch_*.pth) carry ``args`` and ``input_shape``. For a
    bare state dict, the backbone is read from ``backbone.json`` in the same
    folder, else from ``args_override``, else it is taken to be the base U-Net.
    The model is built at the training size; larger inputs are passed in directly.
    """
    path = Path(path)
    obj = torch.load(path, map_location="cpu", weights_only=False)
    saved_args, saved_shape, tag = None, None, "bare"
    sd = obj
    if isinstance(obj, dict) and any(k in obj for k in ("ema_state_dict", "model_state_dict", "state_dict")):
        saved_args, saved_shape = obj.get("args"), obj.get("input_shape")
        keys = (("ema_state_dict", "EMA"), ("model_state_dict", "model"), ("state_dict", "state_dict"))
        if not prefer_ema:
            keys = keys[1:] + keys[:1]
        for key, name in keys:
            if obj.get(key) is not None:
                sd, tag = obj[key], name
                break
    if saved_args is not None and not isinstance(saved_args, dict):
        saved_args = vars(saved_args)
    if saved_args is None:
        side = path.parent / "backbone.json"
        if side.exists():
            saved_args = json.loads(side.read_text(encoding="utf-8"))
            saved_shape = saved_shape or saved_args.get("input_shape")
            saved_args = _sidecar_to_args(saved_args)
    args = dict(saved_args or {})
    args.update(args_override or {})
    shape = tuple(int(v) for v in (input_shape or saved_shape or (1, 64, 64, 64)))
    if not (args.get("use_cond") or args.get("cond") or args.get("cond_finetune")):
        if any(k.startswith("cond_encoder.") for k in sd):
            args["use_cond"] = True
    model = build_flow_from_args(args, shape, use_checkpoint=False)
    if getattr(model, "use_cond", False) and not any(k.startswith("cond_encoder.") for k in sd):
        load_base_into_cond_model(model, sd, verbose=True)
    else:
        model.load_state_dict(sd, strict=True)
    model.to(device).eval()
    cfg = backbone_config_from_args(args, use_checkpoint=False)
    info = {"weights": tag, "input_shape": list(shape), "path": str(path), **cfg,
            "unet_num_channels": int(args.get("unet_num_channels", 48)),
            "unet_num_res_blocks": int(args.get("unet_num_res_blocks", 2)),
            "ckpt_sigma_dc": args.get("sigma_dc"),
            "parameters": int(sum(p.numel() for p in model.parameters()))}
    info.pop("use_checkpoint", None)
    return model, info


def _sidecar_to_args(cfg: dict) -> dict:
    """Map backbone.json (builder kwargs) back to ScriptArguments names."""
    name = cfg.get("backbone", "unet_base")
    a = {"backbone": name}
    m = {"num_channels": "unet_num_channels", "num_res_blocks": "unet_num_res_blocks",
         "norm": "bb_norm", "bottleneck_attn": "bb_bottleneck_attn", "padding_mode": "bb_padding_mode",
         "width": "cnx_width", "channel_mult": "cnx_channel_mult", "depths": "cnx_depths",
         "dec_depths": "cnx_dec_depths", "mid_depth": "cnx_mid_depth", "kernel_size": "cnx_kernel_size",
         "mlp_ratio": "cnx_mlp_ratio", "grn": "cnx_grn", "channels_last": "cnx_channels_last", "dw_impl": "cnx_dw_impl", "sigma_dc": "sigma_dc",
         "use_cond": "use_cond", "cond_channels": "cond_channels", "cond_mode": "cond_mode"}
    for k, v in cfg.items():
        if k in m:
            a[m[k]] = v
    return a


def describe_global_ops(model: nn.Module) -> dict[str, int]:
    """Count the layers whose output depends on the whole volume (for the study table)."""
    return {
        "group_norm": sum(isinstance(m, nn.GroupNorm) for m in model.modules()),
        "attention": sum(isinstance(m, AttentionBlock) for m in model.modules()),
        "grn": sum(isinstance(m, GRN3d) for m in model.modules()),
        "zero_padded_convs": sum(isinstance(m, nn.Conv3d) and m.padding_mode == "zeros"
                                 and any(int(p) > 0 for p in m.padding) for m in model.modules()),
    }


def set_grad_checkpoint(model: nn.Module, flag: bool) -> int:
    """Switch gradient checkpointing on every block that supports it (base ResBlocks
    and AttentionBlocks, ConvNeXt blocks). The base U-Net's checkpoint helper
    differentiates with respect to the block parameters, so keep them
    ``requires_grad=True`` when this is on."""
    n = 0
    for m in model.modules():
        if hasattr(m, "use_checkpoint") and isinstance(getattr(m, "use_checkpoint"), bool):
            m.use_checkpoint = bool(flag)
            n += 1
    return n
