# =====================================================================
# Offset-conditioned volume sampler (no retraining).
#
# The controllability probe showed the model's output global mean responds
# ~1:1 to a constant offset added to the input noise (sensitivity ~0.99),
# but ordinary N(0,1) noise has ~zero per-volume mean so this DOF is never
# exercised -> collapsed porosity spread. This script DRIVES that DOF.
#
# Two modes (run either or both via CONFIG):
#
#   SWEEP mode: generate one .npy per fixed offset c in OFFSETS. Lets you
#     push each through your pipeline and SEE at which offset the structure
#     starts to look odd (texture/S2 degrading at large |c|).
#
#   CALIBRATED mode: draw a per-volume target mean from the GT distribution
#     of per-volume means (computed from GT_DIR), convert it to an input
#     offset via the measured/auto sensitivity, and sample. This should
#     reproduce the GT cross-volume spread. Saved as one .npy.
#
# Each output .npy has shape (N, 1, D, H, W) (same convention as your
# existing generated_volumes.npy), ready for analyze_vs_gt.py.
#
# Edit CONFIG, then:  python sample_offset_sweep.py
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
CKPT_PATH = r"/export/home/aaouf/workspace/flow-matching/outputs/cfm/p3D/reflow_final_ema.pth"
OUTPUT_DIR = r"offset_sweep_outputs"

VOLUME_SIZE = 64
IN_CHANNELS = 1
UNET_NUM_CHANNELS = 48
UNET_NUM_RES_BLOCKS = 2
SAMPLER_ODE_METHOD = "midpoint"
SAMPLER_ODE_STEPS = 64
OVERRIDE_SAMPLER_FROM_CONFIG = False

# ---- SWEEP mode ----
DO_SWEEP = True
OFFSETS = [-0.6, -0.4, -0.2, -0.1, 0.0, 0.1, 0.2, 0.4, 0.6]
N_PER_OFFSET = 32          # volumes per offset .npy

# ---- CALIBRATED mode ----
DO_CALIBRATED = True
GT_DIR = r"/export/home/aaouf/workspace/flow-matching/gt_samples"
N_CALIBRATED = 100         # volumes in the calibrated .npy
# Sensitivity d(out_mean)/d(offset). Use the probe value, or set AUTO to
# measure it on the fly with a tiny internal sweep before calibrating.
SENSITIVITY = 0.99
AUTO_CALIBRATE_SENSITIVITY = True   # if True, ignore SENSITIVITY and measure it
# How to map GT label-space means to the model's raw output space. The model
# outputs ~[-2,2]; GT is integer labels. We match the *spread* by drawing
# target means as: baseline_mean + z * GT_OUTPUT_STD, where z is a standard
# normal draw and GT_OUTPUT_STD is the GT per-volume-mean std expressed in the
# model's output units. Two ways to set GT_OUTPUT_STD:
#   * AUTO_GT_STD=True: estimate it from the offset->out_mean response so the
#     calibrated spread matches GT's *normalized* mean std (recommended).
#   * else: set GT_OUTPUT_STD_MANUAL directly (in model output units).
AUTO_GT_STD = True
GT_OUTPUT_STD_MANUAL = 0.1
GT_NORM_LOW_PCT = 1.0
GT_NORM_HIGH_PCT = 99.0

BATCH_SIZE = 8
USE_AMP = True
SEED = 1234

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
def _rollout_with_x0(flow, sargs, x0, device):
    amp = (torch.autocast(device_type="cuda", dtype=torch.bfloat16)
           if (USE_AMP and device.type == "cuda") else nullcontext())
    with amp:
        v = rollout_ode_midpoint(sargs, flow, x0)
    return v.float().cpu()


@torch.no_grad()
def sample_with_offsets(flow, sargs, input_shape, device, offsets_per_volume,
                        base_seed=0):
    """offsets_per_volume: 1D array length N giving the constant offset for
    each volume. Returns (N,1,D,H,W) cpu tensor."""
    N = len(offsets_per_volume)
    out = torch.empty((N, *input_shape), dtype=torch.float32)
    g = torch.Generator(device=device).manual_seed(base_seed)
    i = 0
    bs = BATCH_SIZE
    while i < N:
        b = min(bs, N - i)
        noise = torch.randn((b, *input_shape), generator=g, device=device)
        offs = torch.tensor(offsets_per_volume[i:i + b], device=device,
                            dtype=torch.float32).view(b, *([1] * (noise.dim() - 1)))
        x0 = noise + offs
        try:
            out[i:i + b] = _rollout_with_x0(flow, sargs, x0, device)
            i += b
            if device.type == "cuda":
                torch.cuda.empty_cache()
        except RuntimeError as e:
            if "out of memory" in str(e).lower() and device.type == "cuda" and bs > 1:
                torch.cuda.empty_cache(); bs = max(1, bs // 2)
                print(f"  [OOM] batch -> {bs}")
                continue
            raise
    return out


def measure_sensitivity(flow, sargs, input_shape, device):
    """Quick internal sweep to estimate d(out_mean)/d(offset) and baseline."""
    probes = [-0.3, 0.0, 0.3]
    means = []
    for c in probes:
        v = sample_with_offsets(flow, sargs, input_shape, device,
                                offsets_per_volume=[c, c], base_seed=SEED + 99)
        means.append(float(v.reshape(v.size(0), -1).mean()))
    slope = np.polyfit(probes, means, 1)[0]
    baseline = means[probes.index(0.0)]
    return float(slope), float(baseline)


def gt_per_volume_mean_std_normalized(gt_dir, lo_pct, hi_pct):
    """Return (mean, std) of GT per-volume means in [0,1] normalized space,
    plus the (lo,hi) used. Mirrors analyze_vs_gt normalization."""
    files = sorted(Path(gt_dir).glob("*.npy"))
    assert files, f"no GT .npy in {gt_dir}"
    vols = []
    for f in files:
        a = np.load(f).astype(np.float32)
        if a.ndim == 4:
            a = a[0]
        vols.append(a)
    stack = np.stack(vols)
    lo = np.percentile(stack, lo_pct); hi = np.percentile(stack, hi_pct)
    if hi <= lo:
        lo, hi = float(stack.min()), float(stack.max() + 1e-8)
    norm = np.clip((stack - lo) / (hi - lo), 0, 1)
    pvm = norm.reshape(norm.shape[0], -1).mean(axis=1)
    return float(pvm.mean()), float(pvm.std()), (float(lo), float(hi))


def save_npy(arr_cpu, path, tag):
    np.save(path, arr_cpu.numpy())
    pf = (arr_cpu > 0).float().reshape(arr_cpu.size(0), -1).mean(dim=1)
    print(f"  saved {path.name}: shape={tuple(arr_cpu.shape)}  "
          f"out_mean={arr_cpu.mean():.4f}  per-vol(>0)frac mean={pf.mean():.4f} "
          f"std={pf.std():.5f}  [{tag}]")


def main():
    torch.manual_seed(SEED); np.random.seed(SEED)
    out = Path(OUTPUT_DIR); out.mkdir(parents=True, exist_ok=True)
    flow, sargs, input_shape, device = build_model()
    print(f"Device: {device}\n")

    # ---- SWEEP ----
    if DO_SWEEP:
        print("SWEEP: one .npy per fixed offset")
        for c in OFFSETS:
            offs = [c] * N_PER_OFFSET
            vols = sample_with_offsets(flow, sargs, input_shape, device, offs,
                                       base_seed=SEED + int(round(c * 1000)))
            tag = f"offset_{c:+.2f}".replace("+", "p").replace("-", "m").replace(".", "_")
            save_npy(vols, out / f"sweep_{tag}.npy", f"offset c={c:+.2f}")
        print()

    # ---- CALIBRATED ----
    if DO_CALIBRATED:
        print("CALIBRATED: per-volume target mean drawn from GT distribution")
        if AUTO_CALIBRATE_SENSITIVITY:
            slope, baseline = measure_sensitivity(flow, sargs, input_shape, device)
            print(f"  measured sensitivity={slope:.4f}, baseline_out_mean={baseline:.4f}")
        else:
            slope, baseline = SENSITIVITY, None

        # Target spread of OUTPUT mean. We want generated per-volume output
        # means to span like GT. GT means live in normalized [0,1]; we map the
        # *std* into model output units. With sensitivity ~1, a unit change in
        # offset ~ a unit change in output mean, so we need the output-mean std
        # to equal GT's normalized-mean std times the dynamic range the model
        # output occupies. Simplest robust choice: match GT normalized-mean std
        # directly in normalized space by normalizing model output the same way
        # is circular; instead we draw target output means around the model's
        # own baseline with a std that AUTO_GT_STD ties to the GT spread.
        gmean_n, gstd_n, (lo, hi) = gt_per_volume_mean_std_normalized(
            GT_DIR, GT_NORM_LOW_PCT, GT_NORM_HIGH_PCT)
        print(f"  GT per-volume mean (normalized): mean={gmean_n:.4f} std={gstd_n:.4f}")

        if AUTO_GT_STD:
            # Express GT normalized-mean std in model OUTPUT units. The model
            # output range that maps onto GT's [0,1] is roughly (hi-lo) in GT
            # units, but the model output is in its own scale; the cleanest
            # tie is: target_output_std = gstd_n * (model_output_dynamic_range).
            # We approximate the model output dynamic range from a baseline
            # batch's robust spread.
            v0 = sample_with_offsets(flow, sargs, input_shape, device,
                                     [0.0] * min(8, N_CALIBRATED), base_seed=SEED + 7)
            mr_lo = np.percentile(v0.numpy(), GT_NORM_LOW_PCT)
            mr_hi = np.percentile(v0.numpy(), GT_NORM_HIGH_PCT)
            model_range = float(mr_hi - mr_lo)
            target_out_std = gstd_n * model_range
            print(f"  model output robust range={model_range:.3f} -> "
                  f"target output-mean std={target_out_std:.4f}")
        else:
            target_out_std = GT_OUTPUT_STD_MANUAL
            print(f"  using manual target output-mean std={target_out_std:.4f}")

        if baseline is None:
            # baseline from a zero-offset batch
            v0 = sample_with_offsets(flow, sargs, input_shape, device,
                                     [0.0] * min(8, N_CALIBRATED), base_seed=SEED + 8)
            baseline = float(v0.mean())
            print(f"  baseline_out_mean={baseline:.4f}")

        rng = np.random.default_rng(SEED)
        target_means = baseline + rng.standard_normal(N_CALIBRATED) * target_out_std
        offsets = (target_means - baseline) / max(slope, 1e-6)
        print(f"  target output-mean: mean={target_means.mean():.4f} "
              f"std={target_means.std():.4f}; offset range "
              f"[{offsets.min():.3f},{offsets.max():.3f}]")
        vols = sample_with_offsets(flow, sargs, input_shape, device,
                                   offsets.tolist(), base_seed=SEED + 1)
        save_npy(vols, out / "calibrated_gt_spread.npy", "calibrated")

    print("\nDone. Run analyze_vs_gt.py on the calibrated file (and inspect the")
    print("sweep files) to confirm T1 cross-volume std now matches GT while")
    print("T2/S2 stay healthy. If texture degrades at large |offset|, the sweep")
    print("files show where to cap the calibrated draw.")


if __name__ == "__main__":
    main()
