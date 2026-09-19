# =====================================================================
# inpaint_guidance.py  --  Replacement / inpainting guidance sampling.
#
# GOAL. Given a folder of ground-truth 3D cubes (.npy), generate volumes that
# are CONSISTENT WITH A KNOWN REGION taken from a GT cube, by fixing the known
# voxels at every ODE step and letting the flow generate only the unknown ones.
# This is the RePaint / diffusion-inpainting trick adapted to flow matching, and
# it needs NO retraining -- it reuses the trained model as-is. It is the core
# primitive for autoregressive tiling (each new block inpaints against the
# already-generated overlap of its neighbours).
#
# METHOD. Manual midpoint ODE integration. At each step, after the model update,
# the known voxels are overwritten with the GT values transported to the current
# flow time along the SAME linear interpolant the model was trained on:
#       x_known(t) = (1 - t) * eps_known + t * x1_known
# so the fixed region is always "correct for time t", and the generated region
# is pulled to be consistent with it. At t=1 the known region equals the GT.
#
# MASK MODES (which voxels are treated as known):
#   "slab_z" : keep the first OVERLAP slices along z (mimics one-neighbour tiling)
#   "corner" : keep an L-shaped corner on 3 faces (mimics interior tiling with
#              already-generated neighbours on -x, -y, -z faces)
#   "half"   : keep half the volume (a stress test / large seam)
#
# ASSESSMENT.
#   * Fidelity of the KNOWN region: it must equal GT (sanity: replacement worked).
#   * SEAM continuity: two-point correlation (S2) computed ACROSS the seam vs
#     WITHIN a homogeneous block -- if they match, the seam is statistically
#     invisible. Also the porosity offset across the seam (drift check).
#   * Global stats vs GT: porosity, and S2 curve of generated vs GT.
#   * Saves generated volumes (.npy) and central-slice PNGs GEN-vs-GT (3 planes).
#
# Uses the trained model's UNet + prior. Edit CONFIG, then:
#   python inpaint_guidance.py
# =====================================================================

from __future__ import annotations

import os
import csv
import importlib
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

try:
    from scipy.ndimage import gaussian_filter
    _HAS_SCIPY = True
except Exception:
    _HAS_SCIPY = False
try:
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _HAS_PLT = True
except Exception:
    _HAS_PLT = False

# =====================================================================
# CONFIG
# =====================================================================
CKPT_PATH = "outputs/cfm/p3D/ckpt_epoch_0060.pth"
GT_DIR = "/export/home/aaouf/workspace/images/carbonate_inpainting_dataset"   # folder of .npy cubes
OUTPUT_DIR = "inpaint_out"

N_SAMPLES = 16               # how many GT cubes to inpaint against (<= #files)
MASK_MODE = "slab_z"         # "slab_z" | "corner" | "half"
OVERLAP = 21                 # known slices for slab_z / thickness for corner
SEAM_BLEND_BAND = 6          # width (voxels) of the soft ramp at the seam. The
                             # generated side blends into the known side over this
                             # band instead of a hard cliff -> removes the white
                             # ridge. 0 = old hard replacement. Try 4-10.

VOLUME_SIZE = 64
IN_CHANNELS = 1
UNET_NUM_CHANNELS = 48
UNET_NUM_RES_BLOCKS = 2
SAMPLER_ODE_METHOD = "midpoint"
SAMPLER_ODE_STEPS = 64       # inpainting benefits from more steps than free gen
OVERRIDE_SAMPLER_FROM_CONFIG = True

SIGMA_DC = 0.12              # None -> read from ckpt; used for the eps prior
RESAMPLE_JUMPS = 0           # optional RePaint-style back-jumps (0 = off); see note
S2_MAX_R = 32
SEAM_BAND = 8                # half-width (voxels) of the window each side of seam
BATCH_SIZE = 4
USE_AMP = True
SEED = 20240607
TRAIN_MODULE = os.environ.get("SAMPLER_TRAIN_MODULE", "train")


# =====================================================================
T = importlib.import_module(TRAIN_MODULE)
UNetModel = T.UNetModel


def _extract_state_dict(obj):
    if isinstance(obj, dict) and ("ema_state_dict" in obj or "model_state_dict" in obj
                                  or "state_dict" in obj):
        sa = obj.get("args"); sh = obj.get("input_shape")
        if obj.get("ema_state_dict") is not None:
            return obj["ema_state_dict"], "EMA", sh, sa
        if obj.get("model_state_dict") is not None:
            return obj["model_state_dict"], "model", sh, sa
        return obj["state_dict"], "state_dict", sh, sa
    return obj, "bare", None, None


def build_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    obj = torch.load(CKPT_PATH, map_location="cpu")
    sd, tag, shape, sa = _extract_state_dict(obj)
    print(f"Loaded weights [{tag}] from {Path(CKPT_PATH).name}")
    input_shape = tuple(shape) if shape is not None else (IN_CHANNELS, VOLUME_SIZE, VOLUME_SIZE, VOLUME_SIZE)
    nch, nrb = UNET_NUM_CHANNELS, UNET_NUM_RES_BLOCKS
    method, steps = SAMPLER_ODE_METHOD, SAMPLER_ODE_STEPS
    sigma_dc = SIGMA_DC
    if sa is not None:
        nch = int(sa.get("unet_num_channels", nch)); nrb = int(sa.get("unet_num_res_blocks", nrb))
        if not OVERRIDE_SAMPLER_FROM_CONFIG:
            method = sa.get("sampler_ode_method", method); steps = int(sa.get("sampler_ode_steps", steps))
        if sigma_dc is None:
            sigma_dc = float(sa.get("sigma_dc", 0.0))
    if sigma_dc is None:
        sigma_dc = 0.0
    flow = UNetModel(input_shape, num_channels=nch, num_res_blocks=nrb, num_classes=1,
                     class_cond=False, dims=3, attention_resolutions="999999",
                     use_checkpoint=False, use_fp16=False, dropout=0.0).to(device)
    flow.load_state_dict(sd, strict=True); flow.eval()
    print(f"Model: ch={nch}, res_blocks={nrb}, shape={input_shape}, sampler={method}-{steps}, sigma_dc={sigma_dc}")
    return flow, SimpleNamespace(sampler_ode_method=method, sampler_ode_steps=steps), input_shape, device, sigma_dc


def _ramp(width, device):
    """Cosine ramp from 1 -> 0 over `width` voxels (smooth, C1 at both ends)."""
    if width <= 0:
        return torch.ones(0, device=device)
    i = torch.arange(width, device=device, dtype=torch.float32)
    return 0.5 * (1.0 + torch.cos(torch.pi * (i + 0.5) / width))  # 1..0


def build_spatial_c(x1, hmask_5d, corpus_mean, input_shape, mode, overlap, device):
    """Build a spatial DC field c(x) [b,1,D,H,W] (deviation from corpus mean).

    In the KNOWN region: local porosity of x1, blurred (the neighbour's structure).
    In the GENERATED region: extrapolate the seam values across the boundary,
    decaying to 0 (=corpus mean) over SPATIAL_C_DECAY voxels. This gives the model
    a local porosity target that is continuous with the neighbour at the seam, so
    pores tend to continue rather than being capped."""
    b = x1.shape[0]
    C, D, H, W = input_shape
    # local porosity field of the KNOWN region (deviation from corpus mean)
    dev = (x1 - corpus_mean)  # [b,1,D,H,W]
    if _HAS_SCIPY:
        dev_np = dev.cpu().numpy()
        for bi in range(b):
            dev_np[bi, 0] = gaussian_filter(dev_np[bi, 0], sigma=SPATIAL_C_BLUR)
        dev = torch.from_numpy(dev_np).to(device)
    field = torch.zeros_like(x1)
    hard = hmask_5d > 0.999  # [1,1,D,H,W] fully-known

    if mode in ("slab_z", "half"):
        seam = overlap if mode == "slab_z" else D // 2
        # known part: use the blurred deviation
        field[:, :, :seam] = dev[:, :, :seam] * hard[:, :, :seam].float()
        # extrapolate: take the last known slab plane's field, decay across seam
        seam_plane = dev[:, :, max(0, seam - 1):seam]  # [b,1,1,H,W]
        for z in range(seam, D):
            w = float(np.exp(-(z - seam) / max(1e-6, SPATIAL_C_DECAY)))
            field[:, :, z:z + 1] = seam_plane * w
    else:  # corner or fallback: known = blurred dev, generated decays isotropically
        field = dev * hard.float()
        # cheap isotropic decay from the known region via one more blur pass
        if _HAS_SCIPY:
            fnp = field.cpu().numpy()
            for bi in range(b):
                fnp[bi, 0] = gaussian_filter(fnp[bi, 0], sigma=SPATIAL_C_DECAY * 0.5)
            field = torch.from_numpy(fnp).to(device)
    return field  # deviation field; add to eps


def make_mask(input_shape, mode, overlap, band, device):
    """Return a SOFT mask [1,D,H,W] in [0,1]: 1 = fully known (fixed to GT),
    0 = fully generated, with a cosine ramp of width `band` at the seam so the
    boundary is continuous (no cliff -> no seam ridge). band=0 reproduces the
    old hard mask."""
    C, D, H, W = input_shape
    m = torch.zeros((1, D, H, W), device=device)

    def apply_axis(dim_len, keep):
        """1D profile along one axis: 1 for first `keep` voxels, cosine ramp to
        0 over `band` voxels, then 0."""
        prof = torch.zeros(dim_len, device=device)
        prof[:keep] = 1.0
        if band > 0:
            r = _ramp(band, device)
            end = min(keep + band, dim_len)
            prof[keep:end] = r[: end - keep]
        return prof

    if mode == "slab_z":
        prof = apply_axis(D, overlap)
        m = prof.view(1, D, 1, 1).expand(1, D, H, W).clone()
    elif mode == "corner":
        pz = apply_axis(D, overlap).view(1, D, 1, 1)
        py = apply_axis(H, overlap).view(1, 1, H, 1)
        px = apply_axis(W, overlap).view(1, 1, 1, W)
        # union of three soft slabs: known if known on ANY face -> max
        m = torch.maximum(torch.maximum(pz.expand(1, D, H, W),
                                        py.expand(1, D, H, W)),
                          px.expand(1, D, H, W)).clone()
    elif mode == "half":
        prof = apply_axis(D, D // 2)
        m = prof.view(1, D, 1, 1).expand(1, D, H, W).clone()
    else:
        raise ValueError(mode)
    return m


@torch.no_grad()
def inpaint_rollout(flow, sargs, x1_known, soft_mask, eps, device, x_init=None, t_start=0.0):
    """Midpoint ODE from t=t_start to t=1 with SOFT replacement guidance.

    soft_mask: [1,1,D,H,W] in [0,1] -- 1 = fully known (fixed to GT), 0 = fully
    generated, with a SMOOTH RAMP across a transition band at the seam. Instead
    of a hard overwrite (which makes the conv velocity field see a statistical
    cliff at the boundary and 'resolve' it by drawing a phase ridge -- the white
    line), we blend:  x = a*x_known(t) + (1-a)*x_generated. With a smooth `a`,
    the boundary neighbourhood is continuous, so the model draws no ridge. Deep
    in the known region (a=1) the value still equals GT; only the thin band is a
    negotiated blend.

    x_init/t_start: start integration from a given state at time t_start
    (used by the refinement rounds). Default: from eps at t=0."""
    total_steps = int(sargs.sampler_ode_steps)
    # number of steps for the remaining time, keeping the same dt as a full run
    dt = 1.0 / total_steps
    k0 = int(round(t_start / dt))
    method = sargs.sampler_ode_method
    amp = (torch.autocast(device_type="cuda", dtype=torch.bfloat16)
           if (USE_AMP and device.type == "cuda") else nullcontext())
    a = soft_mask  # [1,1,D,H,W] in [0,1]

    def blend(x, t):
        xk = (1.0 - t) * eps + t * x1_known         # known interpolant at time t
        return a * xk + (1.0 - a) * x               # soft mix, no cliff

    x = blend((eps.clone() if x_init is None else x_init), k0 * dt)
    with amp:
        for k in range(k0, total_steps):
            t0 = k * dt
            tt0 = torch.full((x.shape[0],), t0, device=device, dtype=torch.float32)
            v0 = flow(t=tt0, x=x, y=None)
            if method == "midpoint":
                xm = x + 0.5 * dt * v0
                xm = blend(xm, t0 + 0.5 * dt)
                ttm = torch.full((x.shape[0],), t0 + 0.5 * dt, device=device, dtype=torch.float32)
                vm = flow(t=ttm, x=xm, y=None)
                x = x + dt * vm
            else:
                x = x + dt * v0
            x = blend(x, t0 + dt)
    # final: deep-known region equals GT (a=1); band is the continuous blend.
    x = a * x1_known + (1.0 - a) * x
    return x


@torch.no_grad()
def inpaint_with_refinement(flow, sargs, x1_known, soft_mask, eps, device, g):
    """First guided pass, then REFINE_ROUNDS SDEdit-style refinements: re-noise
    the result to REFINE_T0 along the interpolant with FRESH noise and
    re-integrate with the same guidance. Each round regenerates the blend band
    (and any residual seam texture) as a genuine sample instead of an average."""
    x = inpaint_rollout(flow, sargs, x1_known, soft_mask, eps, device)
    for _ in range(int(REFINE_ROUNDS)):
        eps_new = torch.randn(x.shape, generator=g, device=device)
        # Preserve the CURRENT volume's DC (not eps's) so refinement does not
        # re-inject the offset each round (that would compound DC -> T1 inflation).
        eps_new = eps_new - eps_new.mean(dim=(1, 2, 3, 4), keepdim=True) \
                          + x.mean(dim=(1, 2, 3, 4), keepdim=True)
        x_t0 = (1.0 - REFINE_T0) * eps_new + REFINE_T0 * x
        x = inpaint_rollout(flow, sargs, x1_known, soft_mask, eps_new, device,
                            x_init=x_t0, t_start=REFINE_T0)
    return x


# ---------- IO ----------
# GT cubes are usually in a DIFFERENT value convention than the model outputs
# (e.g. GT in [0, 9] phase labels or [0,1], model in ~[-1,1]). If you fix the
# known voxels to RAW GT values, the model is pinned to values it never produces
# -> a visible seam (a flat grey band in the known region). GT_TO_MODEL maps GT
# into the model's convention BEFORE it is used as x1_known. Set it to the SAME
# transform your training pipeline applied to the 2D images.
#   "minus1_1_from_gtrange" : linearly map [gt_lo, gt_hi] -> [-1, 1]
#   "unit_from_gtrange"     : linearly map [gt_lo, gt_hi] -> [0, 1]
#   "none"                  : use GT as-is (only if GT is already model-space)
GT_TO_MODEL = "minus1_1_from_gtrange"
GT_LO = None       # None -> use per-cube min; else fixed (e.g. 0.0)
GT_HI = None       # None -> use per-cube max; else fixed (e.g. 9.0)
MATCH_DC_TO_KNOWN = True   # set the generated region's DC offset to the known
                           # region's DEVIATION from the corpus mean (not the
                           # absolute mean -- the model already generates around
                           # the natural mean; adding the absolute mean pushes
                           # everything solid). c = known_mean - corpus_mean.
REFINE_ROUNDS = 1          # RePaint/SDEdit-style refinement: after the first
                           # guided pass, re-noise the result to REFINE_T0 and
                           # re-integrate with the same guidance. Regenerates the
                           # blend band as REAL texture (a convex combination of
                           # two phases is grey mush, not a valid sample -- the
                           # faint residual line). 0 = off; 1-2 recommended.
REFINE_T0 = 0.65           # re-noise depth for refinement (0.6-0.75 typical)
CORPUS_MEAN = None         # model's natural mean intensity (model space). None ->
                           # estimate from the GT set. For a correct DC match, set
                           # this to the mean of a batch of UNCONDITIONED model
                           # samples (generate ~20 with no inpainting, take mean).
SPATIAL_C = True           # use a SPATIAL field c(x) instead of a scalar offset:
                           # carry the known region's LOCAL porosity structure
                           # across the seam into the generated region, so pores
                           # tend to continue (connectivity) and T1 tightens. The
                           # field is the known-region local mean, blurred, then
                           # smoothly extrapolated across the boundary and decayed
                           # to the corpus mean deep in the generated region.
                           # Requires MATCH_DC_TO_KNOWN=True (uses same corpus_mean).
SPATIAL_C_BLUR = 8.0       # Gaussian sigma (voxels) for the known-region field.
SPATIAL_C_DECAY = 16.0     # decay length (voxels) over which the extrapolated
                           # field relaxes from the seam value to the corpus mean.


def _gt_to_model(a):
    lo = a.min() if GT_LO is None else GT_LO
    hi = a.max() if GT_HI is None else GT_HI
    if hi <= lo:
        return np.zeros_like(a)
    u = (a - lo) / (hi - lo)          # -> [0,1]
    if GT_TO_MODEL == "minus1_1_from_gtrange":
        return (u * 2.0 - 1.0).astype(np.float32)
    if GT_TO_MODEL == "unit_from_gtrange":
        return u.astype(np.float32)
    return a.astype(np.float32)       # "none"


def load_gt_cubes(gt_dir, n, vol):
    files = sorted(Path(gt_dir).glob("*.npy"))
    assert files, f"no .npy cubes in {gt_dir}"
    cubes = []
    for f in files[:n]:
        a = np.load(f).astype(np.float32)
        if a.ndim == 4:
            a = a[0]
        assert a.shape == (vol, vol, vol), f"{f.name}: shape {a.shape} != {(vol,vol,vol)}"
        cubes.append(_gt_to_model(a))
    if GT_TO_MODEL != "none":
        print(f"GT mapped to model space via '{GT_TO_MODEL}' "
              f"(range now [{np.min(cubes):.3f},{np.max(cubes):.3f}]) -- "
              f"the known region should now match the model's value range.")
    return np.stack(cubes), [f.name for f in files[:len(cubes)]]


def _rnorm_pair(gen, gt):
    both = np.concatenate([gen.reshape(-1), gt.reshape(-1)])
    lo, hi = np.percentile(both, 1), np.percentile(both, 99)
    if hi <= lo:
        lo, hi = both.min(), both.max() + 1e-8
    f = lambda a: np.clip((a - lo) / (hi - lo), 0, 1)
    return f(gen), f(gt)


def s2_line(vol_stack, axis, max_r):
    """Mean line autocorrelation along `axis`, averaged over the stack."""
    n = vol_stack.shape[0]
    v = np.moveaxis(vol_stack, axis + 1, 1)  # bring axis to position 1
    L = v.shape[1]; r = min(max_r, L)
    acc = np.zeros(r)
    for i in range(n):
        lines = v[i].reshape(L, -1).T
        f = np.fft.rfft(lines, n=2 * L, axis=1)
        ac = np.fft.irfft(f * np.conj(f), n=2 * L, axis=1)[:, :L] / np.arange(L, 0, -1)[None, :]
        acc[:r] += ac.mean(0)[:r]
    return acc / n


# ---------- assessment ----------
def seam_continuity(gen_vol, mask_np, overlap, axis=0):
    """Compare S2 across the seam (spanning known->unknown boundary) vs within a
    block. gen_vol: [D,H,W] single volume. Returns dict of stats."""
    D = gen_vol.shape[axis]
    seam = overlap  # boundary index along axis
    b = SEAM_BAND
    lo = max(0, seam - b); hi = min(D, seam + b)
    # window straddling the seam
    sl_across = [slice(None)] * 3; sl_across[axis] = slice(lo, hi)
    across = gen_vol[tuple(sl_across)]
    # window fully inside the generated (unknown) region, same thickness
    ulo = min(D - (hi - lo), seam + b); uhi = ulo + (hi - lo)
    sl_within = [slice(None)] * 3; sl_within[axis] = slice(ulo, uhi)
    within = gen_vol[tuple(sl_within)]
    s2_across = s2_line(across[None], axis, min(S2_MAX_R, across.shape[axis]))
    s2_within = s2_line(within[None], axis, min(S2_MAX_R, within.shape[axis]))
    m = min(len(s2_across), len(s2_within))
    s2_mse = float(((s2_across[:m] - s2_within[:m]) ** 2).mean())
    # porosity offset across the seam (drift check): mean just-known vs just-unknown
    sl_k = [slice(None)] * 3; sl_k[axis] = slice(max(0, seam - b), seam)
    sl_u = [slice(None)] * 3; sl_u[axis] = slice(seam, min(D, seam + b))
    poro_known = float(gen_vol[tuple(sl_k)].mean())
    poro_unknown = float(gen_vol[tuple(sl_u)].mean())
    return {"seam_s2_mse_across_vs_within": s2_mse,
            "poro_known_side": poro_known, "poro_unknown_side": poro_unknown,
            "poro_jump_across_seam": abs(poro_known - poro_unknown)}


def save_central_slices(gen_vol, gt_vol, path, name):
    if not _HAS_PLT:
        return
    D, H, W = gen_vol.shape
    fig, ax = plt.subplots(2, 3, figsize=(11, 7))
    planes = [(gen_vol[D // 2], gt_vol[D // 2], "XY"),
              (gen_vol[:, H // 2], gt_vol[:, H // 2], "XZ"),
              (gen_vol[:, :, W // 2], gt_vol[:, :, W // 2], "YZ")]
    for j, (g, t, ttl) in enumerate(planes):
        ax[0, j].imshow(g, cmap="gray"); ax[0, j].set_title(f"GEN {ttl}")
        ax[1, j].imshow(t, cmap="gray"); ax[1, j].set_title(f"GT {ttl}")
        for r in (0, 1):
            ax[r, j].set_xticks([]); ax[r, j].set_yticks([])
    fig.suptitle(f"{name}: generated (inpainted) vs ground truth")
    fig.tight_layout(); fig.savefig(path, dpi=110, bbox_inches="tight"); plt.close(fig)


def main():
    torch.manual_seed(SEED); np.random.seed(SEED)
    out = Path(OUTPUT_DIR); out.mkdir(parents=True, exist_ok=True)
    (out / "slices").mkdir(exist_ok=True)
    flow, sargs, input_shape, device, sigma_dc = build_model()

    gt, names = load_gt_cubes(GT_DIR, N_SAMPLES, input_shape[1])
    n = gt.shape[0]
    print(f"Loaded {n} GT cubes. Mask={MASK_MODE}, overlap={OVERLAP}\n")

    mask = make_mask(input_shape, MASK_MODE, OVERLAP, SEAM_BLEND_BAND, device)
    mask_np = mask[0].cpu().numpy()   # [D,H,W] soft, in [0,1]
    hard_np = (mask_np > 0.999).astype(np.float32)   # fully-known region only
    known_frac = float((mask_np > 0.5).mean())
    print(f"Known fraction (>0.5): {known_frac:.3f}  |  seam blend band: {SEAM_BLEND_BAND} voxels\n")

    gen_all = np.empty((n, *input_shape), dtype=np.float32)
    rows = []
    g = torch.Generator(device=device).manual_seed(SEED)
    i, bs = 0, BATCH_SIZE
    while i < n:
        b = min(bs, n - i)
        x1 = torch.from_numpy(gt[i:i + b, None]).to(device)  # [b,1,D,H,W] GT target (model space)
        eps = torch.randn((b, *input_shape), generator=g, device=device)
        if MATCH_DC_TO_KNOWN:
            corpus_mean = CORPUS_MEAN if CORPUS_MEAN is not None else float(gt.mean())
            hmask = (mask.unsqueeze(0) > 0.999).float()  # [1,1,D,H,W]
            if SPATIAL_C:
                # spatial field: local porosity of the neighbour, extrapolated
                # across the seam. Injects a LOCAL porosity target (better
                # connectivity + tighter T1) instead of one scalar per block.
                cfield = build_spatial_c(x1, hmask, corpus_mean, input_shape,
                                         MASK_MODE, OVERLAP, device)  # [b,1,D,H,W]
                eps = eps + cfield
            else:
                # scalar deviation of the known region's mean from the corpus mean
                known_mean = (x1 * hmask).sum(dim=(1, 2, 3, 4)) / (hmask.sum() + 1e-8)
                dc_offset = known_mean - corpus_mean
                eps = eps + dc_offset.view(b, 1, 1, 1, 1)
        elif sigma_dc > 0:
            c = torch.randn(b, generator=g, device=device) * sigma_dc
            eps = eps + c.view(b, 1, 1, 1, 1)
        try:
            x = inpaint_with_refinement(flow, sargs, x1, mask.unsqueeze(0), eps, device, g)
            gen_all[i:i + b] = x.float().cpu().numpy()
            i += b
            if device.type == "cuda":
                torch.cuda.empty_cache()
            print(f"  inpainted {i}/{n}")
        except RuntimeError as e:
            if "out of memory" in str(e).lower() and device.type == "cuda" and bs > 1:
                torch.cuda.empty_cache(); bs = max(1, bs // 2); print(f"    [OOM] bs->{bs}"); continue
            raise

    np.save(out / "generated_volumes.npy", gen_all)

    # per-sample assessment
    print(f"\n{'sample':<22} {'known_MAE':>10} {'seam_S2_mse':>12} {'poro_jump':>10}")
    print("-" * 60)
    axis_for_seam = 0 if MASK_MODE in ("slab_z", "half") else 0
    for k in range(n):
        gvol = gen_all[k, 0]; tvol = gt[k]
        # known-region fidelity: MAE where mask==1 (should be ~0)
        known_mae = float(np.abs((gvol - tvol) * hard_np).sum() / (hard_np.sum() + 1e-8))
        seam_ov = OVERLAP if MASK_MODE == "slab_z" else (input_shape[1] // 2 if MASK_MODE == "half" else OVERLAP)
        seam = seam_continuity(gvol, mask_np, seam_ov, axis=axis_for_seam)
        gen_n, gt_n = _rnorm_pair(gvol, tvol)
        save_central_slices(gen_n, gt_n, out / "slices" / f"{Path(names[k]).stem}_slices.png",
                            Path(names[k]).stem)
        row = {"sample": Path(names[k]).stem, "known_mae": known_mae,
               "seam_s2_mse": seam["seam_s2_mse_across_vs_within"],
               "poro_jump_across_seam": seam["poro_jump_across_seam"],
               "poro_known_side": seam["poro_known_side"],
               "poro_unknown_side": seam["poro_unknown_side"]}
        rows.append(row)
        print(f"{row['sample']:<22} {known_mae:>10.5f} {row['seam_s2_mse']:>12.2e} "
              f"{row['poro_jump_across_seam']:>10.4f}")

    # global fidelity: porosity spread + S2 curve vs GT
    gen_n_all, gt_n_all = _rnorm_pair(gen_all[:, 0], gt)
    t1_gen = float(gen_n_all.reshape(n, -1).mean(1).std(ddof=1)) if n > 1 else float("nan")
    t1_gt = float(gt_n_all.reshape(n, -1).mean(1).std(ddof=1)) if n > 1 else float("nan")
    s2_gen = s2_line(gen_n_all, 0, S2_MAX_R); s2_gt = s2_line(gt_n_all, 0, S2_MAX_R)
    s2_mse = float(((s2_gen - s2_gt) ** 2).mean())

    with open(out / "assessment.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

    mean_known_mae = float(np.mean([r["known_mae"] for r in rows]))
    mean_seam = float(np.mean([r["seam_s2_mse"] for r in rows]))
    mean_jump = float(np.mean([r["poro_jump_across_seam"] for r in rows]))
    print("\n==== SUMMARY ====")
    print(f"known-region MAE (should be ~0):        {mean_known_mae:.5f}")
    print(f"seam S2 MSE (across vs within, ~0 good): {mean_seam:.2e}")
    print(f"porosity jump across seam (~0 good):     {mean_jump:.4f}")
    print(f"T1 spread  GEN/GT = {t1_gen:.4f}/{t1_gt:.4f}"
          + (f"  ratio={t1_gen/t1_gt:.3f}" if t1_gt > 0 else ""))
    print(f"S2 curve MSE vs GT (axis z):             {s2_mse:.2e}")
    print(f"\nSaved: generated_volumes.npy, assessment.csv, slices/*_slices.png in {out}/")
    print("Read: known_MAE~0 confirms replacement worked; low seam_S2_mse + low poro_jump")
    print("means the generated region joins the known region seamlessly (tiling is viable).")


if __name__ == "__main__":
    main()
