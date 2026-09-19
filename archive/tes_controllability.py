# =====================================================================
# Controllability probe for the global (DC) component of porosity.
#
# Question: can the trained velocity field produce volumes of DIFFERENT
# global mean, or has it collapsed that degree of freedom?
#
# Ordinary N(0,1) noise has a per-volume spatial mean of ~0 (it averages
# out over 64^3 voxels), so the model is essentially NEVER shown an input
# with a nonzero global offset. This probe deliberately:
#   (A) adds a constant global OFFSET c to the noise:  x0 = randn + c
#   (B) SCALES the noise:                              x0 = s * randn
# and measures how the output's global mean responds. It also runs a
# plain seed-sweep (no perturbation) as the baseline collapse reference.
#
# Interpreting results:
#   * output mean moves a lot with offset  -> the DC pathway EXISTS and is
#     simply never exercised by standard sampling. Fix = drive it from the
#     input (shift/scale conditioning) or condition the generator.
#   * output mean is pinned regardless of offset -> the field DESTROYS the
#     DC component (architectural bottleneck / normalization). Conditioning
#     the input alone won't help; the model must be retrained to carry it.
#
# Imports the model + sampler from the training module (single source of
# truth), same as the sampler. Edit CONFIG, then run:
#     python test_controllability.py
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

VOLUME_SIZE = 64
IN_CHANNELS = 1
UNET_NUM_CHANNELS = 48
UNET_NUM_RES_BLOCKS = 2

SAMPLER_ODE_METHOD = "midpoint"
SAMPLER_ODE_STEPS = 64
OVERRIDE_SAMPLER_FROM_CONFIG = False

# Probe settings
N_SEEDS_BASELINE = 8          # plain seed sweep (collapse reference)
OFFSETS = [-0.5, -0.25, -0.1, 0.0, 0.1, 0.25, 0.5]   # constant added to noise
SCALES = [0.5, 0.75, 1.0, 1.25, 1.5]                 # noise multiplier
N_PER_SETTING = 4             # volumes averaged per offset/scale value
BATCH_SIZE = 4
USE_AMP = True
SEED = 42

TRAIN_MODULE = os.environ.get("SAMPLER_TRAIN_MODULE", "train")


# =====================================================================
T = importlib.import_module(TRAIN_MODULE)
UNetModel = T.UNetModel
rollout_ode_midpoint = T.rollout_ode_midpoint


def _extract_state_dict(obj):
    if isinstance(obj, dict) and ("ema_state_dict" in obj or "model_state_dict" in obj
                                  or "state_dict" in obj):
        saved_args = obj.get("args", None)
        saved_shape = obj.get("input_shape", None)
        if obj.get("ema_state_dict") is not None:
            return obj["ema_state_dict"], "EMA", saved_shape, saved_args
        if obj.get("model_state_dict") is not None:
            return obj["model_state_dict"], "model", saved_shape, saved_args
        return obj["state_dict"], "state_dict", saved_shape, saved_args
    return obj, "bare", None, None


def build_model_and_args():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    obj = torch.load(CKPT_PATH, map_location="cpu")
    sd, tag, shape, saved_args = _extract_state_dict(obj)
    print(f"Loaded weights [{tag}] from {Path(CKPT_PATH).name}")

    if shape is not None:
        input_shape = tuple(shape)
    else:
        input_shape = (IN_CHANNELS, VOLUME_SIZE, VOLUME_SIZE, VOLUME_SIZE)

    method, steps = SAMPLER_ODE_METHOD, SAMPLER_ODE_STEPS
    nch, nrb = UNET_NUM_CHANNELS, UNET_NUM_RES_BLOCKS
    if saved_args is not None:
        if not OVERRIDE_SAMPLER_FROM_CONFIG:
            method = saved_args.get("sampler_ode_method", method)
            steps = int(saved_args.get("sampler_ode_steps", steps))
        nch = int(saved_args.get("unet_num_channels", nch))
        nrb = int(saved_args.get("unet_num_res_blocks", nrb))
    sampler_args = SimpleNamespace(sampler_ode_method=method, sampler_ode_steps=steps)

    flow = UNetModel(
        input_shape, num_channels=nch, num_res_blocks=nrb, num_classes=1,
        class_cond=False, dims=3, attention_resolutions="999999",
        use_checkpoint=False, use_fp16=False, dropout=0.0,
    ).to(device)
    flow.load_state_dict(sd, strict=True)
    flow.eval()
    print(f"Model: num_channels={nch}, num_res_blocks={nrb}, shape={input_shape}, "
          f"sampler={method}-{steps}")
    return flow, sampler_args, input_shape, device


@torch.no_grad()
def sample_means(flow, sargs, input_shape, device, n, offset=0.0, scale=1.0,
                 base_seed=0):
    """Generate n volumes with x0 = scale*randn + offset; return per-volume
    output means (np array)."""
    means = []
    bs = BATCH_SIZE
    done = 0
    g = torch.Generator(device=device).manual_seed(base_seed)
    amp = (torch.autocast(device_type="cuda", dtype=torch.bfloat16)
           if (USE_AMP and device.type == "cuda") else nullcontext())
    while done < n:
        b = min(bs, n - done)
        noise = torch.randn((b, *input_shape), generator=g, device=device)
        x0 = scale * noise + offset
        with amp:
            vols = rollout_ode_midpoint(sargs, flow, x0)
        v = vols.float().reshape(b, -1).mean(dim=1).cpu().numpy()
        means.extend(v.tolist())
        done += b
    return np.array(means)


def main():
    torch.manual_seed(SEED); np.random.seed(SEED)
    flow, sargs, input_shape, device = build_model_and_args()
    print(f"Device: {device}\n")

    # ---- Baseline: plain seed sweep (the collapse reference) ----
    base = sample_means(flow, sargs, input_shape, device,
                        N_SEEDS_BASELINE, offset=0.0, scale=1.0, base_seed=SEED)
    print("BASELINE (plain N(0,1) noise, different seeds):")
    print(f"  output mean over seeds: {base.mean():.5f}  std: {base.std():.6f}  "
          f"[{base.min():.4f}, {base.max():.4f}]")
    print(f"  -> this std ({base.std():.6f}) is the collapse you measured.\n")

    # ---- (A) Offset sweep ----
    print("(A) GLOBAL OFFSET sweep  (x0 = randn + c):")
    print(f"   {'offset c':>10s} {'out_mean':>10s} {'out_std':>10s}")
    off_means = []
    for c in OFFSETS:
        m = sample_means(flow, sargs, input_shape, device, N_PER_SETTING,
                         offset=c, scale=1.0, base_seed=SEED + 1)
        off_means.append(m.mean())
        print(f"   {c:>10.3f} {m.mean():>10.5f} {m.std():>10.6f}")
    off_means = np.array(off_means)
    off_span = off_means.max() - off_means.min()
    # sensitivity: d(out_mean)/d(offset) via linear fit
    slope_off = np.polyfit(OFFSETS, off_means, 1)[0]
    print(f"   -> output-mean span across offsets: {off_span:.5f}")
    print(f"   -> sensitivity d(out_mean)/d(offset): {slope_off:.4f}\n")

    # ---- (B) Scale sweep ----
    print("(B) NOISE SCALE sweep  (x0 = s * randn):")
    print(f"   {'scale s':>10s} {'out_mean':>10s} {'out_std':>10s}")
    sc_means = []
    for s in SCALES:
        m = sample_means(flow, sargs, input_shape, device, N_PER_SETTING,
                         offset=0.0, scale=s, base_seed=SEED + 2)
        sc_means.append(m.mean())
        print(f"   {s:>10.3f} {m.mean():>10.5f} {m.std():>10.6f}")
    sc_means = np.array(sc_means)
    sc_span = sc_means.max() - sc_means.min()
    print(f"   -> output-mean span across scales: {sc_span:.5f}\n")

    # ---- Verdict ----
    print("=" * 64)
    print("VERDICT:")
    # Compare the controllable span to the natural GT-target spread (~0.047
    # grayscale). If we can move the mean by a comparable amount via offset,
    # the DC pathway exists.
    print(f"  baseline seed-std        : {base.std():.6f}")
    print(f"  offset-induced span      : {off_span:.5f}")
    print(f"  scale-induced span       : {sc_span:.5f}")
    if off_span > 10 * max(base.std(), 1e-6):
        print("  -> DC PATHWAY EXISTS: output mean DOES respond to a global input")
        print("     offset, but ordinary noise never provides one. The fix is to")
        print("     DRIVE this dimension from the input (shift/scale conditioning")
        print("     on a sampled target porosity) or condition the generator.")
    else:
        print("  -> DC PATHWAY SUPPRESSED: output mean barely moves even when the")
        print("     input offset is large. The field destroys the global component")
        print("     (architectural/normalization bottleneck). Input conditioning")
        print("     alone is unlikely to help; the model must be retrained so the")
        print("     global mode is preserved and supervised.")


if __name__ == "__main__":
    main()
