"""2D-premise conditional inpainting primitives (zero-initialised 2-channel stem,
masks, seam-crossing 2D slice extraction, and inference rollout).

Conditioning convention:
  channel 0: noisy state x_t           [B, 1, D, H, W]
  channel 1: known * mask (binarised)  [B, 1, D, H, W]  (zeros in unknown region)
  channel 2: binary mask               [B, 1, D, H, W]  (1 = known, 0 = unknown)

Zero-initialising the weights of channels 1 and 2 in the input stem guarantees
bit-identical output to the pretrained base flow at step 0 for any mask/known
input, and unconditional sampling works directly by passing a 1-channel x
(which pads two zero channels automatically).
"""
from __future__ import annotations

from contextlib import nullcontext
import math
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F


def _find_input_stem(model: nn.Module) -> tuple[nn.Module, str, nn.Conv3d]:
    """Locate the first Conv3d stem in unet_base / unet_local / convnext_v2."""
    if hasattr(model, "input_blocks") and len(model.input_blocks) > 0:
        block0 = model.input_blocks[0]
        if isinstance(block0, nn.Sequential) and len(block0) > 0 and isinstance(block0[0], nn.Conv3d):
            return block0, "0", block0[0]
    if hasattr(model, "stem") and isinstance(model.stem, nn.Conv3d):
        return model, "stem", model.stem
    raise RuntimeError(f"Cannot locate 3D input stem Conv3d in {type(model).__name__}")


def extend_stem_for_inpainting(model: nn.Module, extra_channels: int = 2) -> nn.Module:
    """Replace the 1-channel input Conv3d with a (1 + extra_channels)-channel Conv3d.

    Channel 0 copies the pretrained weights and bias verbatim; channels 1..extra_channels
    are zero-initialised so step-0 outputs are bit-identical to the base model.
    Idempotent if the stem already has 1 + extra_channels input channels.
    """
    parent, attr, old = _find_input_stem(model)
    target_in = 1 + int(extra_channels)
    if old.in_channels == target_in:
        return model
    if old.in_channels != 1:
        raise ValueError(f"Expected 1-channel stem before extension, got {old.in_channels}")

    new_conv = nn.Conv3d(
        in_channels=target_in,
        out_channels=old.out_channels,
        kernel_size=old.kernel_size,
        stride=old.stride,
        padding=old.padding,
        dilation=old.dilation,
        groups=old.groups,
        bias=(old.bias is not None),
        padding_mode=old.padding_mode,
    ).to(device=old.weight.device, dtype=old.weight.dtype)

    with torch.no_grad():
        new_conv.weight.zero_()
        new_conv.weight[:, :1].copy_(old.weight)
        if old.bias is not None and new_conv.bias is not None:
            new_conv.bias.copy_(old.bias)

    if isinstance(parent, nn.Sequential) and attr.isdigit():
        parent[int(attr)] = new_conv
    else:
        setattr(parent, attr, new_conv)
    if hasattr(model, "in_channels"):
        model.in_channels = target_in
    return model


class ConditionalInpaintFlow(nn.Module):
    """Thin wrapper around a stem-extended backbone.

    Accepts either:
      - 1-channel ``x`` (unconditional / C(r) path): pads 2 zero channels so existing
        unconditional samplers and baseline tracks work unchanged; or
      - 3-channel ``x = cat([x_t, cond_known, cond_mask], dim=1)`` (conditional path).
    State dict keys are delegated transparently to ``self.base`` via ``load_state_dict`` /
    ``state_dict`` helpers when desired, or saved directly as ``model.base.state_dict()``.
    """

    def __init__(self, base: nn.Module, extra_channels: int = 2):
        super().__init__()
        self.extra_channels = int(extra_channels)
        self.base = extend_stem_for_inpainting(base, extra_channels=self.extra_channels)

    def forward(self, t: torch.Tensor, x: torch.Tensor, y=None,
                cond_known: torch.Tensor | None = None,
                cond_mask: torch.Tensor | None = None) -> torch.Tensor:
        if x.shape[1] == 1:
            if cond_known is not None and cond_mask is not None:
                x = torch.cat([x, cond_known.to(dtype=x.dtype), cond_mask.to(dtype=x.dtype)], dim=1)
            else:
                zeros = torch.zeros(
                    (x.shape[0], self.extra_channels, *x.shape[2:]),
                    device=x.device, dtype=x.dtype,
                )
                x = torch.cat([x, zeros], dim=1)
        return self.base(t=t, x=x, y=y)


def is_inpaint_cond_model(model: nn.Module) -> bool:
    """True if ``model`` expects or accepts 3-channel conditional inpainting input."""
    if isinstance(model, ConditionalInpaintFlow):
        return True
    try:
        _, _, stem = _find_input_stem(model)
        return stem.in_channels == 3
    except RuntimeError:
        return False


# =====================================================================
# Random 3D masks and octahedral augmentation
# =====================================================================
def random_octahedral_augment(x: torch.Tensor, generator: torch.Generator | None = None) -> torch.Tensor:
    """Random 3D axis permutation + axis flips (up to 48-element octahedral symmetry).
    Operates per volume on [B, C, D, H, W].
    """
    out = []
    perms = ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0))
    for b in range(x.shape[0]):
        v = x[b]  # [C, D, H, W]
        p_idx = int(torch.randint(0, 6, (1,), generator=generator).item())
        perm = perms[p_idx]
        v = v.permute(0, perm[0] + 1, perm[1] + 1, perm[2] + 1)
        flip_bits = int(torch.randint(0, 8, (1,), generator=generator).item())
        flip_dims = [ax + 1 for ax in range(3) if (flip_bits >> ax) & 1]
        if flip_dims:
            v = torch.flip(v, dims=flip_dims)
        out.append(v.contiguous())
    return torch.stack(out, dim=0)


def sample_inpaint_masks(
    batch_size: int,
    spatial_shape: tuple[int, int, int],
    device: torch.device,
    *,
    p_empty: float = 0.20,
    p_slab: float = 0.40,
    p_lshape: float = 0.40,
    slab_range: tuple[int, int] = (20, 44),
    l_range: tuple[int, int] = (16, 32),
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, list[dict]]:
    """Sample per-volume binary known masks [B, 1, D, H, W] (1 = known, 0 = unknown).

    Mixture:
      - p_empty  : all-zero mask (preserves unconditional / C(r) behaviour);
      - p_slab   : single slab along a random axis (z/y/x) and side (low/high);
      - p_lshape : union of two orthogonal slabs along 2 random axes (3D tiling primitive).
    Returns ``(mask, specs)`` where each spec records kind, axes, and seam indices.
    """
    D, H, W = spatial_shape
    sizes = (D, H, W)
    probs = torch.tensor([p_empty, p_slab, p_lshape], dtype=torch.float32)
    probs = probs / probs.sum().clamp_min(1e-8)

    masks = torch.zeros((batch_size, 1, D, H, W), dtype=torch.float32, device=device)
    specs: list[dict] = []

    for b in range(batch_size):
        kind_idx = int(torch.multinomial(probs, 1, generator=generator).item())
        if kind_idx == 0:
            specs.append({"kind": "empty", "axes": [], "seams": []})
            continue

        if kind_idx == 1:
            ax = int(torch.randint(0, 3, (1,), generator=generator).item())
            lo_k = min(slab_range[0], sizes[ax] - 4)
            hi_k = min(slab_range[1], sizes[ax] - 4)
            k = int(torch.randint(lo_k, max(lo_k + 1, hi_k + 1), (1,), generator=generator).item())
            high_side = bool(torch.randint(0, 2, (1,), generator=generator).item())
            sl = [slice(None), slice(None), slice(None)]
            sl[ax] = slice(sizes[ax] - k, sizes[ax]) if high_side else slice(0, k)
            masks[b, 0, sl[0], sl[1], sl[2]] = 1.0
            seam = (sizes[ax] - k) if high_side else k
            specs.append({"kind": "slab", "axes": [ax], "seams": [seam], "high": [high_side]})
        else:
            # L-shape: union of two orthogonal slabs (e.g. z + y, z + x, or y + x)
            pair_axes = torch.randperm(3, generator=generator)[:2].tolist()
            seams, highs = [], []
            for ax in pair_axes:
                lo_k = min(l_range[0], sizes[ax] - 4)
                hi_k = min(l_range[1], sizes[ax] - 4)
                k = int(torch.randint(lo_k, max(lo_k + 1, hi_k + 1), (1,), generator=generator).item())
                high_side = bool(torch.randint(0, 2, (1,), generator=generator).item())
                sl = [slice(None), slice(None), slice(None)]
                sl[ax] = slice(sizes[ax] - k, sizes[ax]) if high_side else slice(0, k)
                masks[b, 0, sl[0], sl[1], sl[2]] = 1.0
                seams.append((sizes[ax] - k) if high_side else k)
                highs.append(high_side)
            specs.append({"kind": "lshape", "axes": pair_axes, "seams": seams, "high": highs})

    return masks, specs


def make_seam_weight(mask: torch.Tensor, boundary_radius: int = 4, seam_weight: float = 2.0) -> torch.Tensor:
    """Return voxel loss weight [B, 1, D, H, W]:
      - empty mask: 1.0 everywhere (full-volume unconditional FM);
      - non-empty mask: 0.0 inside known region, ``seam_weight`` within
        ``boundary_radius`` voxels of the mask boundary in the unknown region,
        and 1.0 in the rest of the unknown region.
    """
    B = mask.shape[0]
    unknown = 1.0 - mask
    if boundary_radius > 0 and seam_weight != 1.0:
        k = 2 * int(boundary_radius) + 1
        dilated = F.max_pool3d(mask, kernel_size=k, stride=1, padding=int(boundary_radius))
        near_seam = (dilated > 0.5).float() * unknown
        w = unknown + (float(seam_weight) - 1.0) * near_seam
    else:
        w = unknown
    # For empty masks (sum == 0), weight = 1 everywhere
    is_empty = (mask.reshape(B, -1).sum(dim=1) < 0.5).view(B, 1, 1, 1, 1)
    return torch.where(is_empty, torch.ones_like(w), w)


def extract_seam_and_unknown_slices(
    volumes: torch.Tensor,
    mask: torch.Tensor,
    specs: list[dict],
    slices_per_plane: int = 4,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract 2D slices for the real-slice critic with plane IDs (0=XY, 1=XZ, 2=YZ):
      - For planes orthogonal to a slab boundary (e.g. XZ=1 and YZ=2 for a z-slab),
        slices span BOTH the pasted known region and the generated region across the seam.
      - For planes parallel to a slab boundary (e.g. XY=0 for a z-slab), slices are drawn
        strictly from the unknown (generated) side so the critic does not score known copies.
      - For empty masks, draws stratified slices on all 3 planes as in train.py.
    """
    B, C, D, H, W = volumes.shape
    device = volumes.device
    all_slices, all_pids = [], []

    for b in range(B):
        v = volumes[b]  # [C, D, H, W]
        m = mask[b, 0]  # [D, H, W]
        # Axis 0 -> XY slices (plane_id=0), Axis 1 -> XZ (plane_id=1), Axis 2 -> YZ (plane_id=2)
        for ax, pid, length in ((0, 0, D), (1, 1, H), (2, 2, W)):
            # Eligible slice indices along `ax`: any slice containing at least 25% unknown voxels.
            # Seam-crossing planes (e.g. XZ/YZ for z-slab) have ~50% unknown on EVERY index;
            # parallel planes (XY for z-slab) have 100% unknown on generated indices and 0% on known.
            reduce_axes = tuple(i for i in range(3) if i != ax)
            unk_frac = (1.0 - m).mean(dim=reduce_axes)  # [length]
            elig = torch.nonzero(unk_frac >= 0.25, as_tuple=False).flatten()
            if elig.numel() == 0:
                elig = torch.arange(length, device=device)
            k = min(int(slices_per_plane), int(elig.numel()))
            perm = torch.randperm(elig.numel(), device=device)[:k]
            idxs = elig[perm]
            for idx in idxs.tolist():
                if ax == 0:
                    sl = v[:, idx, :, :]
                elif ax == 1:
                    sl = v[:, :, idx, :]
                else:
                    sl = v[:, :, :, idx]
                all_slices.append(sl)
                all_pids.append(pid)

    return torch.stack(all_slices, dim=0), torch.tensor(all_pids, dtype=torch.long, device=device)


# =====================================================================
# Inference rollout (used by generate_baseline.py --variants cond)
# =====================================================================
@torch.no_grad()
def inpaint_cond_rollout(
    flow: nn.Module,
    x1k: torch.Tensor,
    known_mask: torch.Tensor,
    eps: torch.Tensor,
    *,
    steps: int = 4,
    method: Literal["midpoint", "euler"] = "midpoint",
    binarize_known: bool = True,
    amp_ctx=None,
) -> torch.Tensor:
    """Zero-leakage conditional inpainting rollout (no c injection, no C(r), no blend band).

    Args:
        flow: stem-extended conditional flow (3 input channels).
        x1k: [B, 1, D, H, W] source with hidden region already zeroed (x1 * known_mask).
        known_mask: [1 or B, 1, D, H, W] binary mask (1 = known, 0 = unknown).
        eps: [B, 1, D, H, W] fresh standard normal noise (no scalar c required).
    Returns:
        [B, 1, D, H, W] volume with exact known slices pasted back.
    """
    B = x1k.shape[0]
    device = x1k.device
    m = known_mask.to(device=device, dtype=torch.float32)
    if m.shape[0] == 1 and B > 1:
        m = m.expand(B, -1, -1, -1, -1)
    if binarize_known:
        xk = torch.where(x1k < 0.0, -1.0, 1.0) * m
    else:
        xk = x1k * m

    ctx = amp_ctx if amp_ctx is not None else nullcontext
    x = eps.float()
    dt = 1.0 / int(steps)
    for k in range(int(steps)):
        t = k * dt
        t_b = torch.full((B,), t, device=device, dtype=torch.float32)
        with ctx():
            x_in = torch.cat([x, xk, m], dim=1)
            v = flow(t=t_b, x=x_in, y=None).float()
        if method == "midpoint":
            xm = x + 0.5 * dt * v
            tm_b = torch.full((B,), t + 0.5 * dt, device=device, dtype=torch.float32)
            with ctx():
                xm_in = torch.cat([xm, xk, m], dim=1)
                vm = flow(t=tm_b, x=xm_in, y=None).float()
            x = x + dt * vm
        else:
            x = x + dt * v
    return m * x1k + (1.0 - m) * x
