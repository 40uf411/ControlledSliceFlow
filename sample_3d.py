# =====================================================================
# Standalone 3D volume sampler.
#
# Generates 3D volumes from a trained flow-matching checkpoint using the
# SAME midpoint ODE sampler the trainer uses at eval, so samples match what
# you saw during training. All settings live in the CONFIG block below —
# no command-line arguments.
#
# Checkpoint handling (CKPT_PATH may be either):
#   * a FULL checkpoint dict (as saved by the trainer, containing
#     "ema_state_dict" / "model_state_dict" / "input_shape" / "args"):
#       -> the EMA weights are used (best-quality state), and the volume
#          shape + sampler settings are read from the checkpoint when present.
#   * a BARE state_dict (e.g. ckpt.pth / ckpt_ema.pth, just the weights):
#       -> loaded directly; shape is inferred from the conv weights and the
#          VOLUME_SIZE / channel settings in CONFIG.
#
# This imports UNetModel, rollout_ode_midpoint and save_three_plane_figure
# from the training module so there is one source of truth and nothing can
# drift. Set TRAIN_MODULE if your training file is not named "train".
# =====================================================================

from __future__ import annotations

import os
import importlib
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from flow_matching.models.backbones import build_flow_from_args
from torchvision.utils import save_image

# =====================================================================
# CONFIG — edit these, then just run `python sample_volumes.py`
# =====================================================================
# Path to either a full checkpoint or a bare model state_dict.
CKPT_PATH = "outputs/cfm/final_carbonate/ckpt_epoch_0050.pth"
OUTPUT_DIR = "sample_outputs"

N_SAMPLES = 150           # total volumes to generate
VOLUME_SIZE = 64          # cube side; only used if not found in the checkpoint
IN_CHANNELS = 1           # only used if it can't be inferred from the weights

# Sampler (midpoint ODE). These mirror the trainer's eval defaults. If the
# checkpoint stores args, those values take precedence unless OVERRIDE_* below.
SAMPLER_ODE_METHOD = "midpoint"
SAMPLER_ODE_STEPS = 16
OVERRIDE_SAMPLER_FROM_CONFIG = True   # True = always use the CONFIG sampler
                                       # settings, ignoring any in the checkpoint

# UNet architecture. Only used when building from a BARE state_dict, or to
# cross-check a full checkpoint. Must match how the model was trained.
UNET_NUM_CHANNELS = 48
UNET_NUM_RES_BLOCKS = 2

# VRAM-safe batching
BATCH_SIZE = 8
AUTO_BATCH = True         # halve batch size on CUDA OOM and retry
MIN_BATCH_SIZE = 1

USE_AMP = True            # bf16 autocast during sampling (CUDA only)
SEED = 42

# Outputs
SAVE_NPY = True           # save all volumes as a single .npy array
N_PNG_PREVIEWS = 3        # three-plane PNG previews to write (0 to disable)
SAVE_MIDSLICE_PNG = True  # also save a quick central-XY-slice grid

# Training module to import the model + sampler from.
TRAIN_MODULE = os.environ.get("SAMPLER_TRAIN_MODULE", "train")

# ---- DC-latent prior (cross-volume diversity) ----
# Ordinary sampling draws x0 = eps + c*1, with eps~N(0,I) and a per-volume
# DC scalar c~N(0,SIGMA_DC^2). This matches the trained-in prior so diversity
# appears under plain sampling -- no offset hack needed.
#   SIGMA_DC = None  -> read from checkpoint args['sigma_dc'] if present, else 0.0
#   SIGMA_DC = 0.0   -> exact old iid behaviour (clean A/B baseline)
#   SIGMA_DC = 0.047 -> savonnier carbonate starting value
SIGMA_DC = 0.12          # optional stddev for the DC latent (default=0.0)
MEAN_DC = 0.15              # optional mean offset for the DC latent (default=0.0)

# =====================================================================
# Import single-source-of-truth machinery from the training module
# =====================================================================
T = importlib.import_module(TRAIN_MODULE)
UNetModel = T.UNetModel
rollout_ode_midpoint = T.rollout_ode_midpoint
save_three_plane_figure = T.save_three_plane_figure


def _extract_state_dict(obj):
    """Return (state_dict, source_tag, saved_input_shape, saved_args).

    Prefers EMA weights when a full checkpoint is given.
    """
    if isinstance(obj, dict) and ("ema_state_dict" in obj or "model_state_dict" in obj
                                  or "state_dict" in obj):
        saved_args = obj.get("args", None)
        saved_shape = obj.get("input_shape", None)
        if "ema_state_dict" in obj and obj["ema_state_dict"] is not None:
            return obj["ema_state_dict"], "checkpoint:EMA", saved_shape, saved_args
        if "model_state_dict" in obj and obj["model_state_dict"] is not None:
            return obj["model_state_dict"], "checkpoint:model(no EMA found)", saved_shape, saved_args
        return obj["state_dict"], "checkpoint:state_dict", saved_shape, saved_args
    # Bare state_dict (a plain mapping of param-name -> tensor)
    return obj, "bare_state_dict", None, None


def _infer_in_channels(state_dict, fallback: int) -> int:
    """Infer input channels from the first conv weight if present.
    For dims=3 the weight is [model_channels, in_channels, k, k, k]."""
    w = state_dict.get("input_blocks.0.0.weight", None)
    if w is not None and w.dim() >= 2:
        return int(w.shape[1])
    return fallback


def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device("cuda:1") 
    print(f"Device: {device}")

    ckpt_path = Path(CKPT_PATH)
    assert ckpt_path.is_file(), f"checkpoint not found: {ckpt_path}"
    obj = torch.load(ckpt_path, map_location="cpu")
    state_dict, source_tag, saved_shape, saved_args = _extract_state_dict(obj)
    print(f"Loaded {ckpt_path.name} -> using weights from [{source_tag}]")

    # ---- Resolve volume shape ----
    in_ch = _infer_in_channels(state_dict, IN_CHANNELS)
    if saved_shape is not None:
        input_shape = tuple(saved_shape)
        print(f"Using input_shape from checkpoint: {input_shape}")
    else:
        input_shape = (in_ch, VOLUME_SIZE, VOLUME_SIZE, VOLUME_SIZE)
        print(f"Using input_shape from CONFIG/weights: {input_shape}")

    # ---- Resolve sampler settings (checkpoint args win unless overridden) ----
    method = SAMPLER_ODE_METHOD
    steps = SAMPLER_ODE_STEPS
    if saved_args is not None and not OVERRIDE_SAMPLER_FROM_CONFIG:
        method = saved_args.get("sampler_ode_method", method)
        steps = int(saved_args.get("sampler_ode_steps", steps))
    sampler_args = SimpleNamespace(sampler_ode_method=method, sampler_ode_steps=steps)
    print(f"Sampler: method={method}, steps={steps}")

    # ---- Build model (use checkpoint args for architecture when available) ----
    num_channels = UNET_NUM_CHANNELS
    num_res_blocks = UNET_NUM_RES_BLOCKS
    if saved_args is not None:
        num_channels = int(saved_args.get("unet_num_channels", num_channels))
        num_res_blocks = int(saved_args.get("unet_num_res_blocks", num_res_blocks))

    flow = build_flow_from_args(
        {**(saved_args or {}), "unet_num_channels": num_channels, "unet_num_res_blocks": num_res_blocks},
        input_shape, use_checkpoint=False,
    ).to(device)
    flow.load_state_dict(state_dict, strict=True)
    flow.eval()
    print(f"Model built: num_channels={num_channels}, num_res_blocks={num_res_blocks}")

# ---- Resolve DC-latent sigma (checkpoint args win unless overridden) ----
    sigma_dc = SIGMA_DC
    if sigma_dc is None:
        sigma_dc = float(saved_args.get("sigma_dc", 0.0)) if saved_args is not None else 0.0
    print(f"DC-latent prior: sigma_dc={sigma_dc:.4f}"
          + ("  (iid baseline)" if sigma_dc <= 0.0 else ""))
    print(f"  (per-volume DC latent mean offset = {MEAN_DC:.4f})")
    out = Path(OUTPUT_DIR)
    out.mkdir(parents=True, exist_ok=True)

    # ---- VRAM-safe batched sampling ----
    samples_cpu = torch.empty((N_SAMPLES, *input_shape), dtype=torch.float32, device="cpu")
    dc_used = np.empty((N_SAMPLES,), dtype=np.float32)  # record c per volume

    def sample_one_batch(bs: int, idx0: int) -> torch.Tensor:
        # DC-decomposed prior: x0 = eps + c*1  (matches policy_generate_unrolled)
        eps = torch.randn((bs, *input_shape), device=device, dtype=torch.float32)
        if sigma_dc > 0.0:
            c = torch.randn(bs, device=device, dtype=torch.float32) * sigma_dc + MEAN_DC
            x_init = eps + c.view(bs, *([1] * len(input_shape)))
        else:
            c = torch.zeros(bs, device=device, dtype=torch.float32) + MEAN_DC
            x_init = eps
        dc_used[idx0:idx0 + bs] = c.cpu().numpy()
        amp_ctx = (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if (USE_AMP and device.type == "cuda") else nullcontext()
        )
        with torch.no_grad():
            with amp_ctx:
                x = rollout_ode_midpoint(sampler_args, flow, x_init)
        return x.detach().float().cpu() 

    cur_bs = int(BATCH_SIZE)
    i = 0
    while i < N_SAMPLES:
        bs = min(cur_bs, N_SAMPLES - i)
        try:
            samples_cpu[i:i + bs] = sample_one_batch(bs, i)
            i += bs
            if device.type == "cuda":
                torch.cuda.empty_cache()
            print(f"Sampled {i}/{N_SAMPLES} (batch={bs})")
        except RuntimeError as e:
            oom = ("out of memory" in str(e).lower()) and (device.type == "cuda")
            if (not oom) or (not AUTO_BATCH):
                raise
            torch.cuda.empty_cache()
            new_bs = max(MIN_BATCH_SIZE, cur_bs // 2)
            if new_bs == cur_bs:
                raise
            cur_bs = new_bs
            print(f"[OOM] reducing batch size to {cur_bs} and retrying...")

    print("Generated:", tuple(samples_cpu.shape))

    # ---- Save .npy ----
    if SAVE_NPY:
        npy_path = out / "generated_volumes.npy"
        np.save(npy_path, samples_cpu.numpy())
        np.save(out / "dc_latent_c.npy", dc_used)
        print("Saved:", npy_path)
        # cross-volume spread of per-volume mean (raw output space)
        pvm = samples_cpu.reshape(N_SAMPLES, -1).mean(axis=1).numpy()
        print(f"Cross-volume per-volume-mean: mean={pvm.mean():.4f} std={pvm.std():.4f}")
        if sigma_dc > 0.0:
            print(f"  (compare std to GT target; iid baseline was ~0.0009 for savonnier)")

    # ---- Three-plane PNG previews (raw + normalized) ----
    for j in range(min(N_PNG_PREVIEWS, N_SAMPLES)):
        for suffix, norm in [("raw", False), ("norm", True)]:
            p = out / f"sample_{j:03d}_{suffix}.png"
            save_three_plane_figure(
                samples_cpu[j], p, normalize=norm,
                title=f"sample {j} (ODE {method}, {steps} steps)  |  "
                      f"{'normalized' if norm else 'raw [-1,1]'}",
            )
            print("Saved:", p)

    # ---- Quick central-XY-slice grid across all samples ----
    if SAVE_MIDSLICE_PNG and N_SAMPLES > 0:
        D = input_shape[1]
        mid = samples_cpu[:, :, D // 2, :, :]  # (N, C, H, W)
        grid_path = out / "midslice_grid_norm.png"
        nrow = int(np.ceil(np.sqrt(N_SAMPLES)))
        save_image(mid, grid_path, nrow=nrow, normalize=True)
        print("Saved:", grid_path)

    print("Done.")


if __name__ == "__main__":
    main()
