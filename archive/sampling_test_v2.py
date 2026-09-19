# =====================================================================
# Empirically-calibrated offset sampler.
#
# The controllability probe + your offset sweep established:
#   * adding a constant OFFSET to the input noise moves the output global
#     mean ~1:1 (sensitivity ~0.99) and cleanly shifts porosity while
#     preserving texture;
#   * SCALING the noise does almost nothing to the global mean (zero-mean
#     field stays zero-mean), so SD is NOT the lever for porosity spread.
#
# This script calibrates the OFFSET distribution EMPIRICALLY rather than by
# a heuristic. It:
#   1. runs a small internal offset sweep and measures, for each offset, the
#      resulting per-volume output statistic (grayscale mean OR binarized
#      solid fraction -- chosen to match how you compare to GT);
#   2. fits the (offset -> statistic) map (linear by default; the sweep
#      showed it is highly linear) and inverts it;
#   3. reads the TARGET per-volume-statistic distribution (mean + std) from
#      GT (a directory of .npy) in the SAME statistic space;
#   4. draws one target statistic per volume from N(gt_mean, gt_std), inverts
#      to the offset that produces it, and samples.
#
# Output: one .npy of shape (N,1,D,H,W), ready for analyze_vs_gt.py. Because
# the offset->statistic map is measured (not guessed), the resulting spread
# should match GT. If GT spread needs offsets beyond SAFE_OFFSET_RANGE (where
# the sweep showed texture starts to degrade), offsets are clipped and a
# warning is printed -- that tells you the model cannot reach the GT extremes
# without distortion, which is itself a finding.
#
# Edit CONFIG, then:  python sample_calibrated.py
# =====================================================================

from __future__ import annotations

import os
import importlib
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

# =====================================================================
# CONFIG
# =====================================================================
CKPT_PATH = r"outputs/cfm/p3D/reflow_final_ema.pth"
GT_DIR    = r"/export/home/aaouf/workspace/images/gt_samples"
OUTPUT_DIR = r"calibrated_outputs"
OUTPUT_NAME = "calibrated_v2.npy"

N_SAMPLES = 100

VOLUME_SIZE = 64
IN_CHANNELS = 1
UNET_NUM_CHANNELS = 48
UNET_NUM_RES_BLOCKS = 2
SAMPLER_ODE_METHOD = "midpoint"
SAMPLER_ODE_STEPS = 64
OVERRIDE_SAMPLER_FROM_CONFIG = False

# --- Which statistic to match to GT ---
#   "grayscale_mean" : per-volume mean of the normalized intensity (robust,
#                      threshold-free; recommended given your data isn't binary)
#   "solid_fraction" : per-volume fraction of voxels above a threshold (matches
#                      a binary descriptor; needs GEN_BIN_THR and GT label thr)
MATCH_STATISTIC = "grayscale_mean"

# Normalization percentiles (shared idea with analyze_vs_gt.py). Generated and
# GT are each robust-normalized to [0,1] using THEIR OWN percentiles, so the
# statistic is comparable across the two representations.
NORM_LOW_PCT = 1.0
NORM_HIGH_PCT = 99.0

# Binary thresholds (only used when MATCH_STATISTIC == "solid_fraction")
GT_BINARY_LABEL_THR = 0.0     # GT voxels with label > this are "solid"

# --- Calibration sweep ---
CALIB_OFFSETS = [-0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6]
CALIB_N_PER_OFFSET = 6        # volumes per offset to estimate its statistic
CALIB_FIT = "linear"          # "linear" (offset->stat) or "interp" (piecewise)
SAFE_OFFSET_RANGE = (-0.6, 0.6)  # clip drawn offsets here; widen if your sweep
                                 # showed texture still good further out

BATCH_SIZE = 8
USE_AMP = True
SEED = 20240608

TRAIN_MODULE = os.environ.get("SAMPLER_TRAIN_MODULE", "train")


# =====================================================================
T = importlib.import_module(TRAIN_MODULE)
UNetModel = T.UNetModel
rollout_ode_midpoint = T.rollout_ode_midpoint


def _extract_state_dict(obj):
    if isinstance(obj, dict) and ("ema_state_dict" in obj or "model_state_dict" in obj
                                  or "state_dict" in obj):
        sa = obj.get("args", None); sh = obj.get("input_shape", None)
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
    method, steps = SAMPLER_ODE_METHOD, SAMPLER_ODE_STEPS
    nch, nrb = UNET_NUM_CHANNELS, UNET_NUM_RES_BLOCKS
    if sa is not None:
        if not OVERRIDE_SAMPLER_FROM_CONFIG:
            method = sa.get("sampler_ode_method", method)
            steps = int(sa.get("sampler_ode_steps", steps))
        nch = int(sa.get("unet_num_channels", nch))
        nrb = int(sa.get("unet_num_res_blocks", nrb))
    sargs = SimpleNamespace(sampler_ode_method=method, sampler_ode_steps=steps)
    flow = UNetModel(
        input_shape, num_channels=nch, num_res_blocks=nrb, num_classes=1,
        class_cond=False, dims=3, attention_resolutions="999999",
        use_checkpoint=False, use_fp16=False, dropout=0.0,
    ).to(device)
    flow.load_state_dict(sd, strict=True)
    flow.eval()
    print(f"Model: ch={nch}, res_blocks={nrb}, shape={input_shape}, sampler={method}-{steps}")
    return flow, sargs, input_shape, device


@torch.no_grad()
def _rollout(flow, sargs, x0, device):
    amp = (torch.autocast(device_type="cuda", dtype=torch.bfloat16)
           if (USE_AMP and device.type == "cuda") else nullcontext())
    with amp:
        return rollout_ode_midpoint(sargs, flow, x0).float().cpu()


@torch.no_grad()
def sample_offsets(flow, sargs, input_shape, device, offsets, base_seed):
    """offsets: 1D array len N. Returns (N,1,D,H,W) cpu."""
    N = len(offsets)
    out = torch.empty((N, *input_shape), dtype=torch.float32)
    g = torch.Generator(device=device).manual_seed(base_seed)
    i, bs = 0, BATCH_SIZE
    while i < N:
        b = min(bs, N - i)
        noise = torch.randn((b, *input_shape), generator=g, device=device)
        offs = torch.tensor(offsets[i:i + b], device=device, dtype=torch.float32
                            ).view(b, *([1] * (noise.dim() - 1)))
        try:
            out[i:i + b] = _rollout(flow, sargs, noise + offs, device)
            i += b
            if device.type == "cuda":
                torch.cuda.empty_cache()
        except RuntimeError as e:
            if "out of memory" in str(e).lower() and device.type == "cuda" and bs > 1:
                torch.cuda.empty_cache(); bs = max(1, bs // 2)
                print(f"  [OOM] batch -> {bs}"); continue
            raise
    return out


# ---- statistic computation (shared definition for GEN and GT) ----
def _robust_norm(stack, lo_pct, hi_pct):
    lo = np.percentile(stack, lo_pct); hi = np.percentile(stack, hi_pct)
    if hi <= lo:
        lo, hi = float(stack.min()), float(stack.max() + 1e-8)
    return np.clip((stack - lo) / (hi - lo), 0, 1), (float(lo), float(hi))


def per_volume_stat_from_norm(norm_stack, statistic, gen_bin_thr=None):
    """norm_stack: (N,D,H,W) in [0,1]. Returns (N,) per-volume statistic."""
    if statistic == "grayscale_mean":
        return norm_stack.reshape(norm_stack.shape[0], -1).mean(axis=1)
    elif statistic == "solid_fraction":
        b = (norm_stack > gen_bin_thr)
        return b.reshape(b.shape[0], -1).mean(axis=1)
    raise ValueError(statistic)


def gen_volumes_to_stat(vols_cpu, statistic, norm_bounds=None, gen_bin_thr=None):
    """vols_cpu: (N,1,D,H,W) torch. Normalize with given bounds (or compute),
    return (N,) statistic and the bounds used."""
    arr = vols_cpu[:, 0].numpy()
    if norm_bounds is None:
        norm, bounds = _robust_norm(arr, NORM_LOW_PCT, NORM_HIGH_PCT)
    else:
        lo, hi = norm_bounds
        norm = np.clip((arr - lo) / (hi - lo), 0, 1); bounds = norm_bounds
    if statistic == "solid_fraction" and gen_bin_thr is None:
        gen_bin_thr = _otsu(norm)
    return per_volume_stat_from_norm(norm, statistic, gen_bin_thr), bounds, gen_bin_thr


def _otsu(x, nbins=256):
    hist, _ = np.histogram(x.reshape(-1), bins=nbins, range=(0.0, 1.0))
    hist = hist.astype(np.float64); p = hist / (hist.sum() + 1e-12)
    omega = np.cumsum(p); mu = np.cumsum(p * (np.arange(nbins) + 0.5) / nbins)
    mu_t = mu[-1]; denom = omega * (1 - omega); denom[denom < 1e-12] = 1e-12
    sb = (mu_t * omega - mu) ** 2 / denom
    return (int(np.nanargmax(sb)) + 0.5) / nbins


def gt_target_distribution(gt_dir, statistic):
    """Return (mean, std) of the GT per-volume statistic, plus bounds/threshold
    so generated can be normalized the SAME way."""
    files = sorted(Path(gt_dir).glob("*.npy"))
    assert files, f"no GT .npy in {gt_dir}"
    vols = []
    for f in files:
        a = np.load(f).astype(np.float32)
        if a.ndim == 4:
            a = a[0]
        vols.append(a)
    stack = np.stack(vols)
    norm, bounds = _robust_norm(stack, NORM_LOW_PCT, NORM_HIGH_PCT)
    if statistic == "grayscale_mean":
        stat = per_volume_stat_from_norm(norm, statistic)
        thr = None
    else:
        thr_norm = (GT_BINARY_LABEL_THR - bounds[0]) / (bounds[1] - bounds[0])
        stat = per_volume_stat_from_norm(norm, statistic, thr_norm)
        thr = thr_norm
    return float(stat.mean()), float(stat.std()), bounds, thr, len(files)


def fit_offset_to_stat(offsets, stats, mode):
    """Return functions stat_of_offset(o) and offset_of_stat(s)."""
    offsets = np.asarray(offsets, float); stats = np.asarray(stats, float)
    if mode == "linear":
        a, b = np.polyfit(offsets, stats, 1)  # stat = a*offset + b
        return (lambda o: a * o + b), (lambda s: (s - b) / a), (a, b)
    else:  # piecewise-linear interpolation, monotonic assumed
        order = np.argsort(stats)
        s_sorted, o_sorted = stats[order], offsets[order]
        return (lambda o: np.interp(o, offsets[np.argsort(offsets)], stats[np.argsort(offsets)])), \
               (lambda s: np.interp(s, s_sorted, o_sorted)), None


def main():
    torch.manual_seed(SEED); np.random.seed(SEED)
    out = Path(OUTPUT_DIR); out.mkdir(parents=True, exist_ok=True)
    flow, sargs, input_shape, device = build_model()
    print(f"Device: {device}\n")

    # ---- GT target distribution ----
    gt_mean, gt_std, gt_bounds, gt_thr, n_gt = gt_target_distribution(GT_DIR, MATCH_STATISTIC)
    print(f"GT ({n_gt} vols) target [{MATCH_STATISTIC}]: mean={gt_mean:.5f} std={gt_std:.5f}")

    # ---- Calibration sweep: measure offset -> statistic ----
    print("\nCalibration sweep (offset -> statistic):")
    sweep_stats = []
    # We normalize generated using GENERATED's own bounds (computed once on a
    # baseline batch) so the statistic is internally consistent across offsets.
    base_vols = sample_offsets(flow, sargs, input_shape, device,
                               [0.0] * max(CALIB_N_PER_OFFSET, 8), base_seed=SEED + 1)
    _, gen_bounds, gen_thr = gen_volumes_to_stat(base_vols, MATCH_STATISTIC)
    print(f"  generated norm bounds (lo,hi)={gen_bounds[0]:.3f},{gen_bounds[1]:.3f}"
          + (f"  gen_bin_thr={gen_thr:.3f}" if MATCH_STATISTIC == 'solid_fraction' else ""))
    for c in CALIB_OFFSETS:
        v = sample_offsets(flow, sargs, input_shape, device,
                           [c] * CALIB_N_PER_OFFSET, base_seed=SEED + int(round(c * 1000)))
        stat, _, _ = gen_volumes_to_stat(v, MATCH_STATISTIC, gen_bounds, gen_thr)
        sweep_stats.append(stat.mean())
        print(f"   offset {c:+.2f} -> {MATCH_STATISTIC}={stat.mean():.5f} "
              f"(within-offset std={stat.std():.5f})")

    stat_of_off, off_of_stat, coef = fit_offset_to_stat(CALIB_OFFSETS, sweep_stats, CALIB_FIT)
    if coef is not None:
        a, b = coef
        print(f"  linear fit: {MATCH_STATISTIC} = {a:.4f}*offset + {b:.4f}  "
              f"(sensitivity {a:.4f})")

    # ---- Reachability check: can the model hit GT's range within safe offsets? ----
    gt_lo_stat, gt_hi_stat = gt_mean - 2 * gt_std, gt_mean + 2 * gt_std
    off_lo = float(off_of_stat(gt_lo_stat)); off_hi = float(off_of_stat(gt_hi_stat))
    print(f"\n  to cover GT mean +/-2std ({gt_lo_stat:.4f}..{gt_hi_stat:.4f}) "
          f"need offsets ~[{min(off_lo,off_hi):+.3f}, {max(off_lo,off_hi):+.3f}]")
    if min(off_lo, off_hi) < SAFE_OFFSET_RANGE[0] or max(off_lo, off_hi) > SAFE_OFFSET_RANGE[1]:
        print(f"  WARNING: GT spread needs offsets beyond SAFE_OFFSET_RANGE "
              f"{SAFE_OFFSET_RANGE}. Offsets will be clipped; the calibrated")
        print(f"  spread will then UNDER-shoot GT at the tails (a real finding:")
        print(f"  the model can't reach the GT extremes without texture drift).")

    # ---- Draw per-volume target statistics from GT distribution, invert ----
    rng = np.random.default_rng(SEED)
    targets = rng.normal(gt_mean, gt_std, size=N_SAMPLES)
    offsets = np.array([float(off_of_stat(s)) for s in targets])
    offsets = np.clip(offsets, SAFE_OFFSET_RANGE[0], SAFE_OFFSET_RANGE[1])
    print(f"\n  drew {N_SAMPLES} targets ~N({gt_mean:.4f},{gt_std:.4f}); "
          f"offset range used [{offsets.min():+.3f},{offsets.max():+.3f}]")

    # ---- Sample ----
    vols = sample_offsets(flow, sargs, input_shape, device, offsets.tolist(),
                          base_seed=SEED + 2)
    np.save(out / OUTPUT_NAME, vols.numpy())

    # ---- Report achieved spread vs target ----
    ach_stat, _, _ = gen_volumes_to_stat(vols, MATCH_STATISTIC, gen_bounds, gen_thr)
    print(f"\n  SAVED {OUTPUT_NAME}: shape={tuple(vols.shape)}")
    print(f"  achieved [{MATCH_STATISTIC}]: mean={ach_stat.mean():.5f} "
          f"std={ach_stat.std():.5f}   (GT std target={gt_std:.5f})")
    ratio = ach_stat.std() / (gt_std + 1e-12)
    print(f"  achieved/GT std ratio = {ratio:.3f}", end="  ")
    if ratio >= 0.8:
        print("-> GOOD: spread matches GT.")
    elif ratio >= 0.4:
        print("-> PARTIAL: closer, may need wider SAFE_OFFSET_RANGE or interp fit.")
    else:
        print("-> STILL LOW: check the sweep fit / statistic choice.")
    print("\nRun analyze_vs_gt.py on this file to confirm T1 spread + T2/S2 health.")


if __name__ == "__main__":
    main()