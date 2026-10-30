# =====================================================================
# Standalone REFLOW runner with source--endpoint reassignment.
#
# Loads ANY checkpoint produced by the adversarial trainer, initializes
# BOTH the trainable flow and a frozen target-generator from the EMA
# weights, regenerates a fresh (x0, x1) buffer from the EMA target, then
# REASSIGNS the endpoint set one-to-one to the source set by solving
#
#     pi* = argmin_pi sum_i || x0_i - x1_{pi(i)} ||_2^2
#
# over all pairs in the current buffer. ReFlow regression is then run on
# the reassigned pairs (x0_i, x1_tilde_i), where
#
#     x1_tilde_i = x1_{pi*(i)}
#
# and
#
#     min || v_theta(x_t, t) - (x1_tilde - x0) ||^2,
#     x_t = (1-t) x0 + t x1_tilde.
#
# This implements the lower-cost coupling / reassignment described in the
# thesis and paper before the standard straight-line ReFlow regression.
# The reassignment is repeated every time the ReFlow buffer is refreshed.
#
# Usage:
#   python reflow_run_reassigned.py \
#       --reflow_ckpt /path/to/ckpt_epoch_0016.pth \
#       --reflow_epochs 4 \
#       --reflow_buffer_refresh_epochs 5 \
#       --reflow_lr 1.5e-4 \
#       --exp reflow_from_adv16
#
# Optional reassignment controls:
#   --reflow_reassign_pairs true          # default: true
#   --reflow_assignment_device auto       # auto | cpu | cuda | cuda:0 ...
#   --reflow_assignment_batch 8           # pairwise-distance block size
#
# This module imports the heavy machinery (models, dataset, diagnostics,
# figure savers, buffer/regression helpers) from the training module so
# there is exactly ONE source of truth for them. Set TRAIN_MODULE below
# if your training file is not named `train`.
# =====================================================================

from __future__ import annotations

import copy
import importlib
import math
import os
import shutil
from dataclasses import dataclass, fields
from functools import partial
from pathlib import Path
from typing import Any, List, Sequence, Tuple

import numpy as np
import torch
from flow_matching.models.backbones import build_flow_from_args, write_backbone_json
from scipy.optimize import linear_sum_assignment
from torch.amp import GradScaler
from transformers import HfArgumentParser

# ---- Import the training module (single source of truth) ----------------
# Override with env var REFLOW_TRAIN_MODULE if your file has another name,
# e.g. REFLOW_TRAIN_MODULE=exp_b1_train python reflow_run_reassigned.py ...
TRAIN_MODULE = os.environ.get("REFLOW_TRAIN_MODULE", "train")
T = importlib.import_module(TRAIN_MODULE)

# Pull the symbols we reuse. If any are missing, fail loudly and early.
ScriptArguments = T.ScriptArguments
UNetModel = T.UNetModel
set_seed = T.set_seed
model_size_summary = T.model_size_summary
update_ema = T.update_ema
rollout_ode_midpoint = T.rollout_ode_midpoint
generate_reflow_buffer = T.generate_reflow_buffer
reflow_regression_epoch = T.reflow_regression_epoch
_compute_trajectory_diagnostics = T._compute_trajectory_diagnostics
save_three_plane_figure = T.save_three_plane_figure
save_timestep_progression_figure = T.save_timestep_progression_figure
save_per_voxel_straightness_sina = T.save_per_voxel_straightness_sina
rollout_training_euler = T.rollout_training_euler

import comet_ml  # noqa: E402  (training module already configured env)

std_tqdm = T.std_tqdm
tqdm = partial(std_tqdm, dynamic_ncols=True)


# =====================================================================
# Reflow-specific arguments (extends the training args via the same parser)
# =====================================================================
@dataclass
class ReflowArguments(ScriptArguments):
    # Path to the checkpoint to reflow from (required).
    reflow_ckpt: str = ""
    # If True, initialize the TRAINABLE model from EMA weights (recommended,
    # since EMA is the best-quality state). The target-generator is ALWAYS
    # the EMA weights regardless of this flag.
    reflow_init_from_ema: bool = True
    # Where to write the on-disk (x0,x1) buffer shards.
    reflow_buffer_dir: str = "reflow_buffer"
    # Save a reflow checkpoint every N epochs (0 = only at the end).
    reflow_save_every: int = 2

    # -----------------------------------------------------------------
    # Source--endpoint reassignment used before ReFlow regression.
    # -----------------------------------------------------------------
    # Solve a one-to-one minimum-cost assignment over the complete buffer:
    #   pi* = argmin_pi sum_i ||x0_i - x1_{pi(i)}||^2.
    reflow_reassign_pairs: bool = True
    # Device used only while computing pairwise assignment costs.
    # "auto" uses CUDA when available and otherwise CPU.
    reflow_assignment_device: str = "auto"
    # Number of source/endpoint volumes processed per distance block.
    # Keeping this small bounds accelerator memory independently of the
    # total ReFlow buffer size.
    reflow_assignment_batch: int = 8


def _load_state_dicts(ckpt_path: Path, device: torch.device):
    """Return (model_sd, ema_sd, saved_args, input_shape) from a checkpoint.
    Tolerates both the rich dict format and a bare state_dict."""
    obj = torch.load(ckpt_path, map_location=device)
    if isinstance(obj, dict) and ("model_state_dict" in obj or "state_dict" in obj):
        model_sd = obj.get("model_state_dict", obj.get("state_dict"))
        ema_sd = obj.get("ema_state_dict", model_sd)
        saved_args = obj.get("args", None)
        input_shape = obj.get("input_shape", None)
        epoch = int(obj.get("epoch", 0))
        gstep = int(obj.get("global_step", 0))
        return model_sd, ema_sd, saved_args, input_shape, epoch, gstep
    # bare state_dict
    return obj, obj, None, None, 0, 0


# =====================================================================
# ReFlow buffer reassignment
# =====================================================================

# Reassignment lives in train.py (reassign_reflow_buffer): one implementation for
# the cycle's reflow blocks and this standalone runner.


def _generate_and_reassign_buffer(
    args: ReflowArguments,
    target_gen: torch.nn.Module,
    input_shape: Sequence[int],
    device: torch.device,
    buffer_dir: Path,
    experiment,
    step: int,
) -> int:
    """Generate a fresh ReFlow buffer and apply the thesis/paper reassignment."""
    n_shards = generate_reflow_buffer(args, target_gen, input_shape, device, buffer_dir)
    print(f"  wrote {n_shards} shards to {buffer_dir}")

    if args.reflow_reassign_pairs:
        stats = T.reassign_reflow_buffer(args, buffer_dir)
        try:
            experiment.log_metrics({f"reflow_assignment/{k}": v for k, v in stats.items()}, step=step)
        except Exception as e:
            print(f"  reassignment metrics not logged: {e}")
    else:
        print("  source--endpoint reassignment disabled")

    return n_shards


def reflow_run(args: ReflowArguments):
    assert args.reflow_ckpt, "--reflow_ckpt is required"
    ckpt_path = Path(args.reflow_ckpt)
    assert ckpt_path.is_file(), f"checkpoint not found: {ckpt_path}"

    experiment = comet_ml.Experiment(
        project_name=os.environ.get("COMET_PROJECT"),
        workspace=os.environ.get("COMET_WORKSPACE"),
    )
    experiment.log_parameters(vars(args))
    experiment.set_name(args.exp)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(args.seed)
    print(f"Using device: {device}")

    output_dir = Path(args.output_dir) / "cfm" / args.dataset
    fig_dir = output_dir / "figs"
    output_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    buffer_dir = output_dir / args.reflow_buffer_dir

    # ---- Resolve input_shape from the checkpoint if present ----
    model_sd, ema_sd, saved_args, ckpt_input_shape, ck_epoch, ck_step = _load_state_dicts(ckpt_path, device)
    if ckpt_input_shape is not None:
        input_shape = tuple(ckpt_input_shape)
    else:
        input_shape = (1, args.volume_size, args.volume_size, args.volume_size)
    print(f"Loaded checkpoint {ckpt_path.name} (epoch={ck_epoch}, step={ck_step}), input_shape={input_shape}")

    # ---- Architecture from the checkpoint (any backbone); copied onto args so the
    #      reflow checkpoints record the same backbone. CLI values are the fallback.
    if saved_args:
        sa = saved_args if isinstance(saved_args, dict) else vars(saved_args)
        for k, v in sa.items():
            if k == "backbone" or k.startswith(("bb_", "cnx_")) or k in ("unet_num_channels", "unet_num_res_blocks"):
                setattr(args, k, v)
    write_backbone_json(output_dir / "backbone.json", args, input_shape)
    print(f"Backbone: {getattr(args, 'backbone', 'unet_base')}")

    # ---- Build models ----
    def _build_flow(use_checkpoint: bool):
        return build_flow_from_args(args, input_shape, use_checkpoint=use_checkpoint).to(device)

    flow = _build_flow(args.unet_use_checkpoint)          # trainable
    target_gen = _build_flow(False)                       # frozen target source
    flow_ema = _build_flow(False)                         # tracked EMA

    # Initialize: trainable model from EMA (best quality) unless told otherwise.
    init_sd = ema_sd if args.reflow_init_from_ema else model_sd
    flow.load_state_dict(init_sd, strict=True)
    # Target generator and EMA both start from the EMA weights.
    target_gen.load_state_dict(ema_sd, strict=True)
    flow_ema.load_state_dict(ema_sd, strict=True)
    target_gen.requires_grad_(False); target_gen.eval()
    flow_ema.requires_grad_(False); flow_ema.eval()

    model_size_summary(flow)

    # Fresh optimizer + scaler for reflow (do NOT carry adversarial Adam state), with
    # the same short warmup as the cycle's reflow blocks.
    optimizer_R = torch.optim.AdamW(flow.parameters(), lr=args.reflow_lr, betas=(0.9, 0.99))
    scaler_R = GradScaler("cuda", enabled=(args.use_amp and device.type == "cuda"))
    scheduler_R = None
    if int(getattr(args, "reflow_warmup_steps", 0)) > 0:
        from torch.optim.lr_scheduler import LinearLR
        scheduler_R = LinearLR(optimizer_R, start_factor=0.1, total_iters=int(args.reflow_warmup_steps))

    # ---- Eval helpers (mirror the trainer; EMA-based) ----
    def _sample_volume_trajectory(use_ema: bool, n: int = 1):
        model = flow_ema if use_ema else flow
        model.eval()
        with torch.no_grad():
            x0 = torch.randn((n, *input_shape), dtype=torch.float32, device=device)
            states, times = rollout_training_euler(args, model, x0, return_intermediates=True)
        flow.train()
        return states.detach(), times.detach()

    def _save_eval_figs(tag: str):
        # progression (ema) + per-voxel sina (ema) + one 3-plane volume
        states, times = _sample_volume_trajectory(use_ema=True, n=1)
        scpu = states.cpu()
        for suffix, norm in [("raw", False), ("norm", True)]:
            fp = fig_dir / f"reflow_{tag}_progression_ema_{suffix}.png"
            save_timestep_progression_figure(
                scpu, times.cpu(), fp, normalize=norm,
                title=f"reflow {tag} | XY progression (EMA) | {'norm' if norm else 'raw'}")
            try: experiment.log_image(str(fp), name=f"{fp.name}_{args.exp}")
            except Exception: pass
        try:
            pv_states, _ = _sample_volume_trajectory(use_ema=True, n=args.pv_n_volumes)
            fp = fig_dir / f"reflow_{tag}_per_voxel_monotonicity.png"
            save_per_voxel_straightness_sina(
                pv_states, fp, n_voxels_per_volume=args.pv_n_voxels,
                title=f"reflow {tag} | per-voxel monotonicity (EMA)")
            experiment.log_image(str(fp), name=f"{fp.name}_{args.exp}")
            del pv_states
            if device.type == "cuda": torch.cuda.empty_cache()
        except Exception as e:
            print(f"sina failed at {tag}: {e}")
        # one volume, 3-plane
        with torch.no_grad():
            v = rollout_ode_midpoint(args, flow_ema, torch.randn((1, *input_shape), device=device))
        save_three_plane_figure(
            v[0].cpu(), fig_dir / f"reflow_{tag}_volume_ema_norm.png",
            normalize=True, title=f"reflow {tag} | EMA midpoint-{args.sampler_ode_steps}")
        try: experiment.log_image(str(fig_dir / f"reflow_{tag}_volume_ema_norm.png"), name=f"reflow_{tag}_vol_{args.exp}")
        except Exception: pass

    def _log_flow_diag(step: int):
        try:
            m = _compute_trajectory_diagnostics(args, flow, input_shape, device, real_sample_for_w1=None)
            experiment.log_metrics(m, step=step)
        except Exception as e:
            print(f"flow diag skipped: {e}")

    # =================================================================
    # Reflow loop with mid-block buffer refresh
    # =================================================================
    global_step = ck_step
    refresh = max(1, args.reflow_buffer_refresh_epochs)

    print(f"Generating initial reflow buffer ({args.reflow_buffer_size} pairs) from EMA...")
    n_shards = _generate_and_reassign_buffer(
        args, target_gen, input_shape, device, buffer_dir,
        experiment=experiment, step=global_step,
    )

    # Baseline diagnostics BEFORE any reflow step (so we see the starting point).
    _log_flow_diag(global_step)
    _save_eval_figs(tag="epoch00_pre")

    for r_epoch in range(1, args.reflow_epochs + 1):
        # Refresh the buffer at the start of each refresh block (except epoch 1,
        # which uses the buffer we just generated). Regenerate from the LIVE EMA
        # so each block straightens toward a freshly-straightened target.
        if r_epoch > 1 and ((r_epoch - 1) % refresh == 0):
            print(f"[reflow epoch {r_epoch}] refreshing buffer from live EMA...")
            # copy current EMA weights into the frozen target generator
            target_gen.load_state_dict(flow_ema.state_dict(), strict=True)
            target_gen.eval()
            n_shards = _generate_and_reassign_buffer(
                args, target_gen, input_shape, device, buffer_dir,
                experiment=experiment, step=global_step,
            )

        # IMPORTANT: the on-disk x1 tensors have already been permuted by the
        # global assignment above, so this standard regression helper now sees
        # (x0_i, x1_tilde_i) and learns the corresponding straight-line velocity.
        global_step = reflow_regression_epoch(
            args, flow, flow_ema, optimizer_R, scaler_R,
            buffer_dir, device, experiment, global_step,
            scheduler_R=scheduler_R,
        )

        _log_flow_diag(global_step)
        _save_eval_figs(tag=f"epoch{r_epoch:02d}")

        if args.reflow_save_every > 0 and (r_epoch % args.reflow_save_every == 0):
            ckpt_out = output_dir / f"reflow_ckpt_epoch_{r_epoch:04d}.pth"
            torch.save({
                "reflow_epoch": r_epoch, "global_step": global_step,
                "model_state_dict": flow.state_dict(),
                "ema_state_dict": flow_ema.state_dict(),
                "args": vars(args), "input_shape": tuple(input_shape),
                "source_ckpt": str(ckpt_path),
            }, ckpt_out)
            torch.save(flow_ema.state_dict(), output_dir / "reflow_ckpt_ema.pth")
            print(f"  saved {ckpt_out.name}")

    # Final save
    torch.save(flow.state_dict(), output_dir / "reflow_final.pth")
    torch.save(flow_ema.state_dict(), output_dir / "reflow_final_ema.pth")
    print(f"Reflow done. Final weights in {output_dir}")


if __name__ == "__main__":
    parser = HfArgumentParser(ReflowArguments)
    reflow_args, *_ = parser.parse_args_into_dataclasses()
    reflow_run(reflow_args)
