# =====================================================================
# nfe_sweep.py  --  How few sampler steps can we get away with?
#
# Post-reflow the trajectories are nearly straight (per-step cosine ~1), so the
# 64-step midpoint sampler is almost certainly overkill. This script answers
# two questions at once:
#   * "why 64 at inference?"  -> find the smallest step count that matches it.
#   * "is distillation worth it?" -> if a tiny step count already matches 64,
#     you get the speedup for FREE (just change the sampler); only if quality
#     degrades before you reach a cheap setting is a distilled student worth a
#     training run.
#
# It samples the SAME fixed noise seeds at several (method, steps) settings,
# so differences are due ONLY to the integrator, not the noise. Then it scores
# each setting against GT with the project's standard metrics (T1 cross-volume
# spread, S2 two-point, lineal path) and against the 64-step midpoint reference
# (per-seed endpoint agreement), and prints a quality-vs-NFE table.
#
# NFE = number of function (UNet) evals = steps * (2 if midpoint else 1).
#
# Uses the SAME DC-decomposed prior as training (eps + c*1) when sigma_dc>0,
# so the sweep reflects real sampling. Edit CONFIG, then: python nfe_sweep.py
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
CKPT_PATH = "outputs/cfm/p3D/ckpt_ema.pth"
GT_PATH = "/export/home/aaouf/workspace/images/gt_samples"   # .npy file OR dir
OUTPUT_DIR = "nfe_sweep_out"

N_SAMPLES = 32               # volumes per setting (shared seeds across settings)
SAVE_VOLUMES = True          # save each setting's volumes as .npy for full
                             # analyze_vs_gt (one file per setting, shared seeds)
VOLUME_SIZE = 64
IN_CHANNELS = 1
UNET_NUM_CHANNELS = 48
UNET_NUM_RES_BLOCKS = 2

# Settings to sweep: (method, steps). Midpoint = 2 NFE/step, euler = 1 NFE/step.
# The 64-midpoint is the REFERENCE (current inference). 8-step settings match
# the training unroll length; that is the most principled candidate.
SWEEP = [
    ("midpoint", 64),   # reference (current)
    ("midpoint", 16),
    ("midpoint", 8),
    ("midpoint", 4),
    ("midpoint", 2),
    ("midpoint", 1),
    ("euler", 8),       # matches training integrator + length
    ("euler", 4),
    ("euler", 2),
    ("euler", 1),       # one-step: the distillation ceiling
]
REFERENCE_IDX = 0       # which SWEEP entry is the quality reference

SIGMA_DC = 0.11         # None -> read from ckpt args; 0 -> plain iid
NORM_LOW_PCT, NORM_HIGH_PCT = 1.0, 99.0
S2_MAX_R = 32
LOCAL_SIGMA = 6.0       # (kept for parity; not used by the core metrics here)

BATCH_SIZE = 8
USE_AMP = True
SEED = 4242
SAVE_VOLUMES = True     # save each setting's volumes as <method>_<steps>.npy so
                        # you can run analyze_vs_gt.py on any of them afterwards
TRAIN_MODULE = os.environ.get("SAMPLER_TRAIN_MODULE", "train")


# =====================================================================
T = importlib.import_module(TRAIN_MODULE)
UNetModel = T.UNetModel
rollout_ode_midpoint = T.rollout_ode_midpoint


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
    sigma_dc = SIGMA_DC
    if sa is not None:
        nch = int(sa.get("unet_num_channels", nch)); nrb = int(sa.get("unet_num_res_blocks", nrb))
        if sigma_dc is None:
            sigma_dc = float(sa.get("sigma_dc", 0.0))
    if sigma_dc is None:
        sigma_dc = 0.0
    flow = UNetModel(input_shape, num_channels=nch, num_res_blocks=nrb, num_classes=1,
                     class_cond=False, dims=3, attention_resolutions="999999",
                     use_checkpoint=False, use_fp16=False, dropout=0.0).to(device)
    flow.load_state_dict(sd, strict=True); flow.eval()
    print(f"Model: ch={nch}, res_blocks={nrb}, shape={input_shape}, sigma_dc={sigma_dc:.4f}")
    return flow, input_shape, device, sigma_dc


@torch.no_grad()
def sample_setting(flow, input_shape, device, sigma_dc, method, steps, seed):
    """Sample N_SAMPLES volumes at (method, steps) with fixed seeds. Returns
    (N,1,D,H,W) cpu. Same eps+c*1 prior as training."""
    sargs = SimpleNamespace(sampler_ode_method=method, sampler_ode_steps=steps)
    out = torch.empty((N_SAMPLES, *input_shape), dtype=torch.float32)
    g = torch.Generator(device=device).manual_seed(seed)
    amp = (torch.autocast(device_type="cuda", dtype=torch.bfloat16)
           if (USE_AMP and device.type == "cuda") else nullcontext())
    i, bs = 0, BATCH_SIZE
    while i < N_SAMPLES:
        b = min(bs, N_SAMPLES - i)
        eps = torch.randn((b, *input_shape), generator=g, device=device)
        if sigma_dc > 0:
            c = torch.randn(b, generator=g, device=device) * sigma_dc
            x0 = eps + c.view(b, *([1] * len(input_shape)))
        else:
            x0 = eps
        try:
            with amp:
                x = rollout_ode_midpoint(sargs, flow, x0)
            out[i:i + b] = x.float().cpu(); i += b
            if device.type == "cuda":
                torch.cuda.empty_cache()
        except RuntimeError as e:
            if "out of memory" in str(e).lower() and device.type == "cuda" and bs > 1:
                torch.cuda.empty_cache(); bs = max(1, bs // 2); print(f"    [OOM] bs->{bs}"); continue
            raise
    return out


# ---- metrics (same definitions as analyze_vs_gt) ----
def _load_gt(path):
    p = Path(path)
    if p.is_dir():
        vols = []
        for f in sorted(p.glob("*.npy")):
            a = np.load(f).astype(np.float32)
            if a.ndim == 4:
                a = a[0]
            vols.append(a)
        return np.stack(vols)
    a = np.load(p).astype(np.float32)
    if a.ndim == 5:
        a = a[:, 0]
    elif a.ndim == 3:
        a = a[None]
    return a


def _rnorm(stack):
    lo = np.percentile(stack, NORM_LOW_PCT); hi = np.percentile(stack, NORM_HIGH_PCT)
    if hi <= lo:
        lo, hi = float(stack.min()), float(stack.max() + 1e-8)
    return np.clip((stack - lo) / (hi - lo), 0, 1)


def _t1(stack):
    n = stack.shape[0]
    return float(stack.reshape(n, -1).mean(1).std(ddof=1))


def _s2_curve(stack, max_r):
    # axis-0 line autocorrelation averaged over volumes (cheap, representative)
    n = stack.shape[0]; L = stack.shape[1]; r = min(max_r, L)
    acc = np.zeros(r)
    for i in range(n):
        v = stack[i].reshape(L, -1).T  # lines along axis0
        f = np.fft.rfft(v, n=2 * L, axis=1)
        ac = np.fft.irfft(f * np.conj(f), n=2 * L, axis=1)[:, :L] / np.arange(L, 0, -1)[None, :]
        acc[:r] += ac.mean(0)[:r]
    return acc / n


def main():
    torch.manual_seed(SEED); np.random.seed(SEED)
    out = Path(OUTPUT_DIR); out.mkdir(parents=True, exist_ok=True)
    flow, input_shape, device, sigma_dc = build_model()
    print(f"Device: {device}\n")

    gt = _rnorm(_load_gt(GT_PATH))
    gt_t1 = _t1(gt); gt_s2 = _s2_curve(gt, S2_MAX_R)
    print(f"GT: T1 cross-vol std={gt_t1:.4f}\n")

    # sample every setting on the SAME seeds
    raw = {}
    vols_dir = out / "volumes"
    if SAVE_VOLUMES:
        vols_dir.mkdir(exist_ok=True)
    for method, steps in SWEEP:
        nfe = steps * (2 if method == "midpoint" else 1)
        print(f"  sampling {method}-{steps}  (NFE={nfe}) ...")
        v = sample_setting(flow, input_shape, device, sigma_dc, method, steps, SEED)
        raw[(method, steps)] = v
        if SAVE_VOLUMES:
            # one file per setting; (N,1,D,H,W) so analyze_vs_gt reads it directly.
            # filename encodes setting + NFE for easy reference.
            fname = f"vols_{method}_{steps:02d}_nfe{nfe:03d}.npy"
            np.save(vols_dir / fname, v.numpy())
    if SAVE_VOLUMES:
        print(f"  saved per-setting volumes to {vols_dir}/ "
              f"(run analyze_vs_gt.py on each for the full metric suite)\n")

    ref_key = tuple(SWEEP[REFERENCE_IDX])
    ref = raw[ref_key].numpy()[:, 0]
    ref_norm = _rnorm(ref)

    rows = []
    print(f"\n{'setting':<14} {'NFE':>4} {'T1':>7} {'T1/GT':>6} {'S2_MSE_vs_GT':>13} "
          f"{'endpoint_RMSE_vs_ref':>20} {'corr_vs_ref':>12}")
    print("-" * 90)
    for method, steps in SWEEP:
        nfe = steps * (2 if method == "midpoint" else 1)
        vols = raw[(method, steps)].numpy()[:, 0]
        vn = _rnorm(vols)
        t1 = _t1(vn); s2 = _s2_curve(vn, S2_MAX_R)
        s2_mse = float(((s2 - gt_s2) ** 2).mean())
        # endpoint agreement vs reference (same seeds -> per-voxel comparable)
        rmse = float(np.sqrt(((vols - ref) ** 2).mean()))
        cc = float(np.corrcoef(vols.reshape(-1), ref.reshape(-1))[0, 1])
        tag = "  <-- REF" if (method, steps) == ref_key else ""
        print(f"{method+'-'+str(steps):<14} {nfe:>4} {t1:>7.4f} {t1/gt_t1:>6.2f} "
              f"{s2_mse:>13.2e} {rmse:>20.4f} {cc:>12.4f}{tag}")
        rows.append({"method": method, "steps": steps, "nfe": nfe, "t1": t1,
                     "t1_over_gt": t1 / gt_t1, "s2_mse_vs_gt": s2_mse,
                     "endpoint_rmse_vs_ref": rmse, "corr_vs_ref": cc})

    with open(out / "nfe_sweep.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

    if _HAS_PLT:
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        for meth in ("midpoint", "euler"):
            pts = [(r["nfe"], r["corr_vs_ref"]) for r in rows if r["method"] == meth]
            if pts:
                pts.sort()
                ax[0].plot([p[0] for p in pts], [p[1] for p in pts], "o-", label=meth)
            pts2 = [(r["nfe"], r["endpoint_rmse_vs_ref"]) for r in rows if r["method"] == meth]
            if pts2:
                pts2.sort()
                ax[1].plot([p[0] for p in pts2], [p[1] for p in pts2], "o-", label=meth)
        ax[0].set_xscale("log", base=2); ax[0].set_xlabel("NFE"); ax[0].set_ylabel("corr vs 64-step ref")
        ax[0].axhline(0.99, ls="--", c="gray", lw=1); ax[0].set_title("agreement with reference"); ax[0].legend(); ax[0].grid(alpha=.3)
        ax[1].set_xscale("log", base=2); ax[1].set_xlabel("NFE"); ax[1].set_ylabel("endpoint RMSE vs ref")
        ax[1].set_title("endpoint error vs reference"); ax[1].legend(); ax[1].grid(alpha=.3)
        fig.tight_layout(); fig.savefig(out / "nfe_sweep.png", dpi=120); plt.close(fig)

    # verdict
    good = [r for r in rows if r["corr_vs_ref"] >= 0.99 and (r["method"], r["steps"]) != ref_key]
    if good:
        cheapest = min(good, key=lambda r: r["nfe"])
        ref_nfe = rows[REFERENCE_IDX]["nfe"]
        print(f"\nCheapest setting matching reference (corr>=0.99): "
              f"{cheapest['method']}-{cheapest['steps']} at NFE={cheapest['nfe']} "
              f"({ref_nfe/cheapest['nfe']:.0f}x fewer evals than the {ref_nfe}-NFE reference).")
        print("=> Switch inference to this. No distillation needed for this speedup.")
    else:
        print("\nNo cheaper setting reached corr>=0.99 vs reference.")
        print("=> Quality degrades before a cheap setting; a distilled few-step")
        print("   student (one reflow-style run) is worth testing to push NFE down.")
    print(f"\nWrote {out}/nfe_sweep.csv and nfe_sweep.png")
    print("Read it as: lowest NFE where corr_vs_ref stays ~1 and T1/GT stays ~1 is")
    print("your safe inference setting. If even NFE=8 holds, you were over-sampling at 64.")


if __name__ == "__main__":
    main()
