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

def _extract_buffer_pair(payload: Any) -> Tuple[torch.Tensor, torch.Tensor, Any]:
    """Extract (x0, x1) and a locator describing where x1 lives.

    The trainer is expected to save ordinary tensor-pair shards. The common
    dict spellings are supported, plus tuple/list shards for robustness.
    The returned locator is consumed by `_replace_buffer_endpoint`.
    """
    if isinstance(payload, dict):
        key_pairs = (
            ("x0", "x1"),
            ("source", "endpoint"),
            ("source", "target"),
            ("src", "dst"),
            ("z0", "z1"),
        )
        for k0, k1 in key_pairs:
            if k0 in payload and k1 in payload:
                x0, x1 = payload[k0], payload[k1]
                if torch.is_tensor(x0) and torch.is_tensor(x1):
                    return x0, x1, ("dict", k1)

    if isinstance(payload, (tuple, list)) and len(payload) >= 2:
        if torch.is_tensor(payload[0]) and torch.is_tensor(payload[1]):
            return payload[0], payload[1], ("sequence", 1, type(payload))

    raise ValueError(
        "Could not identify an (x0, x1) tensor pair in a ReFlow buffer shard. "
        "Expected dict keys such as {'x0','x1'} or a tuple/list whose first "
        "two entries are tensors."
    )


def _replace_buffer_endpoint(payload: Any, locator: Any, new_x1: torch.Tensor) -> Any:
    """Return a copy of `payload` with its endpoint tensor replaced."""
    if locator[0] == "dict":
        _, k1 = locator
        out = dict(payload)
        out[k1] = new_x1
        return out

    if locator[0] == "sequence":
        _, index, seq_type = locator
        out = list(payload)
        out[index] = new_x1
        return tuple(out) if seq_type is tuple else out

    raise RuntimeError(f"Unknown buffer locator: {locator}")


def _discover_reflow_pair_shards(buffer_dir: Path) -> List[Tuple[Path, int]]:
    """Find tensor-pair shards in `buffer_dir` and return (path, n_pairs)."""
    if not buffer_dir.is_dir():
        raise FileNotFoundError(f"ReFlow buffer directory not found: {buffer_dir}")

    shards: List[Tuple[Path, int]] = []
    for path in sorted(buffer_dir.iterdir()):
        if not path.is_file() or path.suffix.lower() not in {".pt", ".pth"}:
            continue
        try:
            payload = torch.load(path, map_location="cpu")
            x0, x1, _ = _extract_buffer_pair(payload)
        except Exception:
            # Ignore checkpoint/metadata files that are not pair shards.
            continue

        if x0.ndim < 2 or x1.ndim < 2:
            continue
        if x0.shape[0] != x1.shape[0]:
            raise ValueError(
                f"Mismatched pair counts in {path}: "
                f"x0={tuple(x0.shape)}, x1={tuple(x1.shape)}"
            )
        if tuple(x0.shape[1:]) != tuple(x1.shape[1:]):
            raise ValueError(
                f"Mismatched source/endpoint shapes in {path}: "
                f"x0={tuple(x0.shape)}, x1={tuple(x1.shape)}"
            )
        shards.append((path, int(x0.shape[0])))
        del payload, x0, x1

    if not shards:
        raise RuntimeError(
            f"No ReFlow pair shards could be identified in {buffer_dir}. "
            "If generate_reflow_buffer uses different filenames or keys, "
            "extend `_discover_reflow_pair_shards` / `_extract_buffer_pair`."
        )
    return shards


def _resolve_assignment_device(spec: str) -> torch.device:
    spec = str(spec).strip().lower()
    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev = torch.device(spec)
    if dev.type == "cuda" and not torch.cuda.is_available():
        print("  reassignment: CUDA requested but unavailable; falling back to CPU")
        return torch.device("cpu")
    return dev


@torch.inference_mode()
def _pairwise_squared_euclidean(
    x0: torch.Tensor,
    x1: torch.Tensor,
    device: torch.device,
    batch: int,
) -> torch.Tensor:
    """Exact full-volume squared Euclidean cost between two shard tensors.

    Returns a CPU float64 matrix with shape (len(x0), len(x1)). Computation is
    blocked so that assignment memory does not scale with the full buffer size.
    """
    if tuple(x0.shape[1:]) != tuple(x1.shape[1:]):
        raise ValueError(
            f"Cannot compare source shape {tuple(x0.shape)} with endpoint "
            f"shape {tuple(x1.shape)}"
        )

    a = x0.detach().reshape(x0.shape[0], -1)
    b = x1.detach().reshape(x1.shape[0], -1)
    out = torch.empty((a.shape[0], b.shape[0]), dtype=torch.float64, device="cpu")
    batch = max(1, int(batch))

    for i0 in range(0, a.shape[0], batch):
        i1 = min(i0 + batch, a.shape[0])
        aa = a[i0:i1].to(device=device, dtype=torch.float32, non_blocking=True)
        aa2 = (aa * aa).sum(dim=1, keepdim=True)

        for j0 in range(0, b.shape[0], batch):
            j1 = min(j0 + batch, b.shape[0])
            bb = b[j0:j1].to(device=device, dtype=torch.float32, non_blocking=True)
            bb2 = (bb * bb).sum(dim=1).unsqueeze(0)
            # ||a-b||^2 = ||a||^2 + ||b||^2 - 2 a.b
            d2 = aa2 + bb2 - 2.0 * (aa @ bb.transpose(0, 1))
            # Numerical round-off can produce tiny negative values.
            d2.clamp_min_(0.0)
            out[i0:i1, j0:j1] = d2.to(dtype=torch.float64, device="cpu")
            del bb, bb2, d2

        del aa, aa2

    return out


def reassign_reflow_buffer(
    buffer_dir: Path,
    assignment_device: str = "auto",
    assignment_batch: int = 8,
) -> dict:
    """Apply global one-to-one source--endpoint reassignment to a buffer.

    For M source samples and M generated endpoint samples, this constructs the
    complete M x M squared-Euclidean cost matrix, solves the Hungarian linear
    sum assignment, and rewrites the endpoint tensor in each shard so that
    source i is paired with endpoint pi*(i). The source marginal and endpoint
    marginal are unchanged; only their coupling is changed.
    """
    buffer_dir = Path(buffer_dir)
    shards = _discover_reflow_pair_shards(buffer_dir)
    counts = [n for _, n in shards]
    offsets = np.cumsum([0] + counts)
    total = int(offsets[-1])

    if total < 2:
        print("  reassignment skipped: buffer has fewer than two pairs")
        return {
            "n_pairs": total,
            "original_total_cost": float("nan"),
            "reassigned_total_cost": float("nan"),
            "cost_ratio": float("nan"),
        }

    dev = _resolve_assignment_device(assignment_device)
    block = max(1, int(assignment_batch))
    print(
        f"  reassignment: building {total}x{total} full-volume cost matrix "
        f"on {dev} (distance block={block})"
    )

    # Cost matrix is small relative to the volumes themselves; keep it on CPU.
    cost = np.empty((total, total), dtype=np.float64)

    # Work shard-by-shard to avoid holding the complete source and endpoint
    # populations in accelerator memory at once.
    for si, (src_path, src_n) in enumerate(shards):
        src_payload = torch.load(src_path, map_location="cpu")
        src_x0, _, _ = _extract_buffer_pair(src_payload)
        r0, r1 = int(offsets[si]), int(offsets[si + 1])

        for ej, (end_path, end_n) in enumerate(shards):
            end_payload = torch.load(end_path, map_location="cpu")
            _, end_x1, _ = _extract_buffer_pair(end_payload)
            c0, c1 = int(offsets[ej]), int(offsets[ej + 1])

            block_cost = _pairwise_squared_euclidean(
                src_x0, end_x1, device=dev, batch=block
            )
            cost[r0:r1, c0:c1] = block_cost.numpy()
            del end_payload, end_x1, block_cost

        del src_payload, src_x0
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    # Before reassignment, pair i is the endpoint originally generated from
    # source i. The Hungarian solution changes only this coupling.
    original_total_cost = float(np.trace(cost))
    row_ind, col_ind = linear_sum_assignment(cost)
    if len(row_ind) != total:
        raise RuntimeError(
            f"Assignment returned {len(row_ind)} rows for a {total}-pair buffer"
        )

    permutation = np.empty(total, dtype=np.int64)
    permutation[row_ind] = col_ind
    reassigned_total_cost = float(cost[row_ind, col_ind].sum())
    ratio = (
        reassigned_total_cost / original_total_cost
        if original_total_cost > 0.0
        else float("nan")
    )

    print(
        "  reassignment solved: "
        f"original total cost={original_total_cost:.6e}, "
        f"reassigned total cost={reassigned_total_cost:.6e}, "
        f"ratio={ratio:.6f}"
    )

    # Write to a sibling temporary directory first. This is important because
    # an endpoint selected for a later source shard may live in a shard that
    # would otherwise already have been overwritten.
    tmp_dir = buffer_dir.with_name(buffer_dir.name + "_reassigned_tmp")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=False)

    try:
        for si, (src_path, src_n) in enumerate(shards):
            src_payload = torch.load(src_path, map_location="cpu")
            _, src_old_x1, locator = _extract_buffer_pair(src_payload)
            new_x1 = torch.empty_like(src_old_x1)

            g0, g1 = int(offsets[si]), int(offsets[si + 1])
            assigned_global = permutation[g0:g1]

            # Each selected endpoint is fetched from the ORIGINAL buffer and
            # placed at the local source position required by the permutation.
            for ej, (end_path, end_n) in enumerate(shards):
                e0, e1 = int(offsets[ej]), int(offsets[ej + 1])
                local_positions = np.nonzero(
                    (assigned_global >= e0) & (assigned_global < e1)
                )[0]
                if local_positions.size == 0:
                    continue

                end_payload = torch.load(end_path, map_location="cpu")
                _, end_x1, _ = _extract_buffer_pair(end_payload)
                endpoint_indices = assigned_global[local_positions] - e0

                # Advanced indexing is easiest/safer with torch indices.
                dst_idx = torch.as_tensor(local_positions, dtype=torch.long)
                src_idx = torch.as_tensor(endpoint_indices, dtype=torch.long)
                new_x1[dst_idx] = end_x1[src_idx].to(dtype=new_x1.dtype)
                del end_payload, end_x1, dst_idx, src_idx

            new_payload = _replace_buffer_endpoint(src_payload, locator, new_x1)
            torch.save(new_payload, tmp_dir / src_path.name)
            del src_payload, src_old_x1, new_x1, new_payload

        # Replace only the identified pair shards; unrelated files are kept.
        for src_path, _ in shards:
            replacement = tmp_dir / src_path.name
            os.replace(replacement, src_path)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    return {
        "n_pairs": total,
        "original_total_cost": original_total_cost,
        "reassigned_total_cost": reassigned_total_cost,
        "cost_ratio": ratio,
    }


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
        stats = reassign_reflow_buffer(
            buffer_dir,
            assignment_device=args.reflow_assignment_device,
            assignment_batch=args.reflow_assignment_batch,
        )
        try:
            experiment.log_metrics(
                {
                    "reflow_assignment_pairs": stats["n_pairs"],
                    "reflow_assignment_original_total_cost": stats["original_total_cost"],
                    "reflow_assignment_reassigned_total_cost": stats["reassigned_total_cost"],
                    "reflow_assignment_cost_ratio": stats["cost_ratio"],
                },
                step=step,
            )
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

    # Fresh optimizer + scaler for reflow (do NOT carry adversarial Adam state).
    optimizer_R = torch.optim.AdamW(flow.parameters(), lr=args.reflow_lr, betas=(0.9, 0.99))
    scaler_R = GradScaler("cuda", enabled=(args.use_amp and device.type == "cuda"))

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
