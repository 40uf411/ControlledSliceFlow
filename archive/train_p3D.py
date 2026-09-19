# =====================================================================
# Adversarial flow-matching training, v2.
#
# Fixes vs. the previous script (see accompanying notes):
#   - policy_generate_unrolled: post-update time label is now t_k + dt
#     (the off-by-one that was training the model to leave ~12% residual
#     noise in final samples).
#   - Terminal state at t=1 is ALWAYS kept and supervised against CLEAN
#     reals (no corruption), separately from noisy intermediate states.
#   - Generator loss = clean-terminal adversarial + small weight on
#     noisy-intermediate adversarial + per-sample L1 feature matching on
#     clean features + terminal binarization prior + porosity matching.
#   - R1 computed on clean reals at t=1 (not on noise-corrupted reals).
#   - TTUR flipped: G faster than D.
#   - Slice coverage densified (adv_slices_per_sample: 3 -> 12).
#   - Sampling: both the training-matched coarse Euler rollout AND a
#     midpoint ODE solver with 64 steps are run every eval; 8 figures
#     saved per epoch (sampler x {ema,raw} x {raw,normalized}).
#   - Each figure shows 3 planes (XY, XZ, YZ) as subfigures, and inside
#     each subfigure a 4x4 grid of auto-spaced slices along that axis.
#   - Intensity histogram + structural descriptors (chord length, lineal
#     path, pore size, two-point correlation) ported from the DDPM code.
# =====================================================================

from __future__ import annotations

import copy
import math
import os
import tempfile
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.amp import autocast, GradScaler
from torch import Tensor
from torch.utils.data import DataLoader
from torchvision.utils import make_grid, save_image
from tqdm import tqdm as std_tqdm
from transformers import HfArgumentParser

from flow_matching.datasets.image_datasets_p3D_ad import (
    get_image_dataset,
    get_test_transform,
    get_train_transform,
)
from flow_matching.models import UNetModel
from flow_matching.solver import ModelWrapper, ODESolver
from flow_matching.utils import model_size_summary, set_seed
from flow_matching.discriminator import (
    ConditionalDiscriminator2D,
    discriminator_loss_nonsat,
    generator_loss_nonsat,
    r1_regularization,
    extract_oriented_slices,
)

# porespy / scipy are only needed for structural descriptors at eval
try:
    import porespy as ps
    _HAS_PS = True
except Exception:
    _HAS_PS = False

# =========================
# Temp dirs / Comet dirs
# =========================
custom_temp_dir = os.path.abspath("./temp")
comet_cache_dir = os.path.abspath("./.comet-cache")
comet_offline_dir = os.path.abspath("./.comet-offline")
for directory in [custom_temp_dir, comet_cache_dir, comet_offline_dir]:
    os.makedirs(directory, exist_ok=True)

tempfile.tempdir = custom_temp_dir
os.environ["TMPDIR"] = custom_temp_dir
os.environ["TEMP"] = custom_temp_dir
os.environ["TMP"] = custom_temp_dir

os.environ.setdefault("COMET_PROJECT", "----")
os.environ.setdefault("COMET_WORKSPACE", "-----")
os.environ.setdefault("COMET_API_KEY", "-----")
os.environ["COMET_CACHE_DIR"] = comet_cache_dir
os.environ["COMET_OFFLINE_DIRECTORY"] = comet_offline_dir

try:
    import comet_ml
except ImportError:
    print("Comet ML not installed. pip install comet_ml")
    raise

tqdm = partial(std_tqdm, dynamic_ncols=True)


# =====================================================================
# Script arguments
# =====================================================================
@dataclass
class ScriptArguments:
    do_train: bool = True
    do_sample: bool = True
    dataset: str = "p3D"
    data_root: str = "/export/home/aaouf/workspace/images/savonnieres_carbonate_2D_dataset"
    synthetic_length: int = 5000
    crop_size: int | None = 64
    num_workers: int = 4
    batch_size: int = 6
    n_epochs: int = 150
    seed: int = 42
    output_dir: str = "outputs"
    horizontal_flip: bool = True
    image_size: int | None = None
    exp: str = "fm_exp_adv_v3_boom"

    # Pseudo-3D dataset
    volume_size: int = 64
    k_slices: int = 30
    min_gap: int = 2
    choose_orientation: str = "random"

    # Unroll policy
    train_policy: str = "fm_unrolled"
    unroll_steps: int = 8
    unroll_dt: float = 0.125
    loss_frac: float = 0.5           # (was 0.25) fraction of intermediate steps kept for adv loss
    detach_every: int = 2

    # Optimizer LR — TTUR *flipped* relative to the old script
    learning_rate: float = 1.5e-4    # generator
    disc_learning_rate: float = 2.5e-5 # discriminator

    # Adversarial / regularization
    r1_gamma: float = 5.0            # (was 1.0)
    r2_gamma: float = 5.0 
    r1_every: int = 4
    n_critic: int = 1

    # Adversarial weights
    lambda_adv_terminal: float = 1.0 # clean terminal GAN loss
    lambda_adv_inter: float = 0.25   # noisy intermediate GAN loss
    lambda_fm: float = 1.0           # (was 2.0) per-sample, clean
    lambda_bin: float = 0.5          # terminal binarization prior, set 0 for grayscale
    lambda_por: float = 0.5          # porosity / mean-intensity matching
    use_fm: bool = True
    fm_per_layer: bool = True
    fm_l1: bool = True

    # Slice extraction
    adv_slices_per_sample: int = 12  # (was 3) 4 per plane
    adv_slice_strategy: str = "stratified"
    adv_t_min: float = 0.6

    # Discriminator architecture
    disc_base_channels: int = 64
    disc_channel_multipliers: tuple[int, ...] = (1, 2, 4, 8)
    disc_timestep_embedding_dim: int = 128
    disc_timestep_model_dim: int = 128
    disc_plane_embedding_dim: int = 128
    disc_cond_hidden_dim: int = 256
    disc_dropout: float = 0.0
    disc_use_sn: bool = True

    # UNet capacity (modestly bumped)
    unet_num_channels: int = 48      # (was 32)
    unet_num_res_blocks: int = 2     # (was 1)
    unet_use_checkpoint: bool = True # gradient checkpointing to fit memory

    # AMP
    use_amp: bool = True

    # EMA
    ema_decay: float = 0.999
    ema_start_step: int = 500

    # Grad clip
    grad_clip_G: float = 5.0
    grad_clip_D: float = 5.0

    # LR schedule
    warmup_epochs: int = 5
    lr_schedule: str = "cosine"

    # Resume / cadence
    resume: bool = False
    eval_every: int = 1
    save_every: int = 5
    grad_log_every: int = 100

    # Flow trajectory diagnostics
    flow_log_every: int = 200
    flow_diag_seeds: int = 4              # seeds for voxel-variance metric
    flow_diag_spectrum_low_k: int = 8     # radius cutoff for low-frequency band
    flow_diag_spectrum_high_k: int = 16   # inner radius for high-frequency band

    # Sampling at eval
    sampler_ode_method: str = "midpoint"
    sampler_ode_steps: int = 64

    # Real sampling for structural descriptors
    eval_num_real_samples: int = 64
    eval_num_fake_volumes: int = 8
    eval_bin_threshold: float = 0.0
    eval_descriptors: bool = True


# =====================================================================
# Checkpoint helpers
# =====================================================================
def _find_resume_checkpoint(output_dir: Path) -> Path | None:
    epoch_ckpts = sorted(output_dir.glob("ckpt_epoch_*.pth"))
    if epoch_ckpts:
        return epoch_ckpts[-1]
    last = output_dir / "ckpt.pth"
    return last if last.exists() else None


def _load_checkpoint_maybe(
    ckpt_path: Path,
    model: torch.nn.Module,
    device: torch.device,
    optimizer_G: torch.optim.Optimizer | None = None,
    disc: torch.nn.Module | None = None,
    optimizer_D: torch.optim.Optimizer | None = None,
    flow_ema: torch.nn.Module | None = None,
) -> tuple[int, int]:
    obj = torch.load(ckpt_path, map_location=device)
    if isinstance(obj, dict) and ("model_state_dict" in obj or "state_dict" in obj):
        sd = obj.get("model_state_dict", obj.get("state_dict"))
        model.load_state_dict(sd, strict=True)
        if disc is not None and "disc_state_dict" in obj:
            disc.load_state_dict(obj["disc_state_dict"], strict=True)
        if flow_ema is not None:
            ema_sd = obj.get("ema_state_dict", sd)
            try:
                flow_ema.load_state_dict(ema_sd, strict=True)
            except Exception:
                flow_ema.load_state_dict(sd, strict=True)
        if optimizer_G is not None:
            key = "optimizer_G_state_dict" if "optimizer_G_state_dict" in obj else "optimizer_state_dict"
            if key in obj:
                try:
                    optimizer_G.load_state_dict(obj[key])
                except Exception as e:
                    print(f"WARNING: G optimizer load failed ({e})")
        if optimizer_D is not None and "optimizer_D_state_dict" in obj:
            try:
                optimizer_D.load_state_dict(obj["optimizer_D_state_dict"])
            except Exception as e:
                print(f"WARNING: D optimizer load failed ({e})")
        return int(obj.get("epoch", 0)), int(obj.get("global_step", 0))
    model.load_state_dict(obj, strict=True)
    if flow_ema is not None:
        flow_ema.load_state_dict(obj, strict=True)
    return 0, 0


# =====================================================================
# EMA
# =====================================================================
@torch.no_grad()
def update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float):
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.lerp_(p.data, 1.0 - decay)


# =====================================================================
# Time / state utilities
# =====================================================================
def _pick_loss_indices(
    n_steps: int,
    loss_frac: float,
    device: torch.device,
    t_min: float,
    time_grid_post: torch.Tensor,
    exclude_last: bool = True,
) -> torch.Tensor:
    """
    Pick indices of intermediate kept states.

    `time_grid_post[k]` is the POST-update time of unroll step k (i.e. the
    real time of the stored volume). We exclude the last index because the
    final (terminal) state is always handled separately with a CLEAN-real
    objective — mixing it into the intermediate/noisy branch would defeat
    the whole point of the fix.
    """
    eligible = torch.nonzero(time_grid_post >= t_min, as_tuple=False).flatten()
    if exclude_last and eligible.numel() > 0 and eligible[-1].item() == n_steps - 1:
        eligible = eligible[:-1]
    if eligible.numel() == 0:
        return torch.empty(0, dtype=torch.long, device=device)
    k = max(1, int(round(loss_frac * n_steps)))
    k = min(k, eligible.numel())
    perm = eligible[torch.randperm(eligible.numel(), device=device)[:k]]
    return torch.sort(perm).values


def get_unroll_time_grid_post(args, device: torch.device) -> torch.Tensor:
    """
    Returns the POST-update time of each unroll step.
    For unroll_steps=8, dt=0.125 this is [0.125, 0.25, ..., 1.0].
    """
    return (torch.arange(args.unroll_steps, device=device, dtype=torch.float32) + 1.0) * args.unroll_dt


def corrupt_images_to_timesteps(
    images: torch.Tensor,
    timesteps: torch.Tensor,
    noise: torch.Tensor | None = None,
) -> torch.Tensor:
    if images.dim() != 4:
        raise ValueError(f"Expected images [B,C,H,W], got {tuple(images.shape)}")
    if timesteps.dim() != 1 or timesteps.size(0) != images.size(0):
        raise ValueError(
            f"Expected timesteps [B] matching images, got {tuple(timesteps.shape)} for {tuple(images.shape)}"
        )
    if noise is None:
        noise = torch.randn_like(images)
    t = timesteps.view(-1, 1, 1, 1).to(dtype=images.dtype)
    return (1.0 - t) * noise + t * images


def _infinite_real_batches(loader):
    while True:
        for batch in loader:
            yield batch


def _next_real_batch_exact(real_iter, target_count: int, device: torch.device):
    imgs_list, pids_list, total = [], [], 0
    while total < target_count:
        imgs, pids = next(real_iter)
        imgs_list.append(imgs)
        pids_list.append(pids)
        total += imgs.size(0)
    imgs = torch.cat(imgs_list, dim=0)[:target_count].to(device, non_blocking=True)
    pids = torch.cat(pids_list, dim=0)[:target_count].to(device, non_blocking=True)
    return imgs, pids


def _expand_to_length(x: torch.Tensor, target_length: int) -> torch.Tensor:
    if x.size(0) == target_length:
        return x
    repeats = math.ceil(target_length / x.size(0))
    repeat_dims = (repeats,) + (1,) * (x.dim() - 1)
    return x.repeat(repeat_dims)[:target_length]


# =====================================================================
# Unrolled policy — FIXED time labels, always-kept terminal state
# =====================================================================
def policy_generate_unrolled(
    args,
    flow: torch.nn.Module,
    batch_size: int,
    input_shape: tuple[int, int, int, int],
    device: torch.device,
):
    """
    Returns:
      z_terminal:   [B,C,D,H,W]  -- final state at t=1.0, grad flows through
                                    the last (at most detach_every) Euler steps.
      inter_vols:   [K*B,C,D,H,W] intermediate kept states (may be empty)
      inter_t:      [K*B]         post-update times of those states
    """
    z_cur = torch.randn((batch_size, *input_shape), device=device, dtype=torch.float32)
    time_grid_post = get_unroll_time_grid_post(args, device)  # post-update times

    chosen_idx = _pick_loss_indices(
        args.unroll_steps,
        args.loss_frac,
        device,
        t_min=args.adv_t_min,
        time_grid_post=time_grid_post,
        exclude_last=True,
    )
    chosen_set = set(chosen_idx.tolist())

    kept_vols: list[torch.Tensor] = []
    kept_t: list[torch.Tensor] = []

    z_terminal = None
    for k in range(args.unroll_steps):
        # z_cur currently represents state at time t_pre = k * dt (pre-update)
        t_pre = torch.full((batch_size,), k * args.unroll_dt, device=device, dtype=torch.float32)

        # Detach policy on the PRE-update state (keeps grad window fixed)
        if args.detach_every and (k > 0) and (k % args.detach_every == 0):
            z_cur = z_cur.detach()

        v = flow(t=t_pre, x=z_cur, y=None)
        z_cur = z_cur + args.unroll_dt * v
        # z_cur is now at state at time t_post = (k+1) * dt
        t_post_val = (k + 1) * args.unroll_dt
        t_post = torch.full((batch_size,), t_post_val, device=device, dtype=torch.float32)

        is_last = (k == args.unroll_steps - 1)
        if is_last:
            z_terminal = z_cur  # gradient flows through here
        elif k in chosen_set:
            kept_vols.append(z_cur)
            kept_t.append(t_post)

    if len(kept_vols) > 0:
        inter_vols = torch.cat(kept_vols, dim=0)
        inter_t = torch.cat(kept_t, dim=0)
    else:
        inter_vols = torch.empty((0, *input_shape), device=device, dtype=z_cur.dtype)
        inter_t = torch.empty((0,), device=device, dtype=torch.float32)

    return z_terminal, inter_vols, inter_t


@torch.no_grad()
def rollout_training_euler(
    args,
    flow: torch.nn.Module,
    x_init: torch.Tensor,
    return_intermediates: bool = False,
):
    """Plain 8-step fixed-dt Euler rollout, matching the training integrator."""
    z_cur = x_init
    n_steps = args.unroll_steps
    dt = args.unroll_dt
    states = [z_cur] if return_intermediates else None
    for k in range(n_steps):
        t_pre = torch.full((x_init.size(0),), k * dt, device=x_init.device, dtype=torch.float32)
        v = flow(t=t_pre, x=z_cur, y=None)
        z_cur = z_cur + dt * v
        if return_intermediates:
            states.append(z_cur)
    if return_intermediates:
        times = torch.tensor([i * dt for i in range(n_steps + 1)], device=x_init.device)
        return torch.stack(states, dim=0), times
    return z_cur


@torch.no_grad()
def rollout_ode_midpoint(
    args,
    flow: torch.nn.Module,
    x_init: torch.Tensor,
):
    """Proper ODE integration with torchdiffeq via the provided ODESolver wrapper."""
    class WrappedModel(ModelWrapper):
        def forward(self, x, t, **extras):
            return self.model(x=x, t=t, **extras)

    solver = ODESolver(WrappedModel(flow))
    time_grid = torch.linspace(0.0, 1.0, args.sampler_ode_steps + 1, device=x_init.device)
    return solver.sample(
        x_init=x_init,
        step_size=None,
        method=args.sampler_ode_method,
        time_grid=time_grid,
        return_intermediates=False,
        y=None,
    )


# =====================================================================
# Slice sampling from volumes (one call per plane — balanced per plane)
# =====================================================================
def sample_slices_from_volumes_multiplane(
    args,
    volumes: torch.Tensor,
    t_batch: torch.Tensor,
    device: torch.device,
    slices_per_plane: int | None = None,
):
    """
    volumes: [B,C,D,H,W], t_batch: [B]
    Returns:
      slices:   [B*3*K_per_plane, C, H, W]
      t_slices: [B*3*K_per_plane]
      plane_ids:[B*3*K_per_plane]
    """
    B = volumes.size(0)
    if slices_per_plane is None:
        slices_per_plane = max(1, args.adv_slices_per_sample // 3)

    all_slices, all_t, all_pids = [], [], []
    for pid in range(3):
        plane_ids = torch.full((B,), pid, device=device, dtype=torch.long)
        slices, pids, _idx = extract_oriented_slices(
            volumes=volumes,
            plane_ids=plane_ids,
            slices_per_sample=slices_per_plane,
            strategy=args.adv_slice_strategy,
        )
        all_slices.append(slices)
        all_t.append(t_batch.repeat_interleave(slices_per_plane))
        all_pids.append(pids)

    return torch.cat(all_slices), torch.cat(all_t), torch.cat(all_pids)


# =====================================================================
# Discriminator step
# =====================================================================
def discriminator_train_step(
    args,
    disc: torch.nn.Module,
    optimizer_D: torch.optim.Optimizer,
    scaler_D: GradScaler,
    # clean terminal
    real_clean_slices: torch.Tensor,
    real_clean_pids: torch.Tensor,
    fake_terminal_slices: torch.Tensor,
    fake_terminal_pids: torch.Tensor,
    # noisy intermediate
    real_corr_slices: torch.Tensor | None,
    real_corr_t: torch.Tensor | None,
    real_corr_pids: torch.Tensor | None,
    fake_inter_slices: torch.Tensor | None,
    fake_inter_t: torch.Tensor | None,
    fake_inter_pids: torch.Tensor | None,
    global_step: int,
    device: torch.device,
) -> dict[str, float]:
    optimizer_D.zero_grad(set_to_none=True)

    has_inter = (
        fake_inter_slices is not None
        and fake_inter_slices.numel() > 0
        and real_corr_slices is not None
    )

    # Time label for clean terminal: t = 1.0
    t_terminal = torch.ones(fake_terminal_slices.size(0), device=device, dtype=torch.float32)
    t_terminal_real = torch.ones(real_clean_slices.size(0), device=device, dtype=torch.float32)

    with autocast(
        device_type=device.type,
        dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        enabled=(args.use_amp and device.type == "cuda"),
    ):
        # ---- Terminal (clean) ----
        real_term_scores = disc(real_clean_slices, timesteps=t_terminal_real, plane_ids=real_clean_pids)
        fake_term_scores = disc(
            fake_terminal_slices.detach(),
            timesteps=t_terminal,
            plane_ids=fake_terminal_pids.detach(),
        )
        d_loss_terminal = discriminator_loss_nonsat(real_term_scores, fake_term_scores)

        # ---- Intermediate (noisy) ----
        if has_inter:
            real_inter_scores = disc(real_corr_slices, timesteps=real_corr_t, plane_ids=real_corr_pids)
            fake_inter_scores = disc(
                fake_inter_slices.detach(),
                timesteps=fake_inter_t.detach(),
                plane_ids=fake_inter_pids.detach(),
            )
            d_loss_inter = discriminator_loss_nonsat(real_inter_scores, fake_inter_scores)
        else:
            d_loss_inter = torch.zeros((), device=device)
            real_inter_scores = torch.zeros((), device=device)
            fake_inter_scores = torch.zeros((), device=device)

        d_loss = args.lambda_adv_terminal * d_loss_terminal + args.lambda_adv_inter * d_loss_inter

    # R1 on CLEAN reals at t=1 (not on corrupted reals)
    r1 = torch.zeros((), device=device)
    if args.r1_every > 0 and (global_step % args.r1_every == 0):
        r1 = r1_regularization(
            discriminator=disc,
            real_samples=real_clean_slices.float(),
            timesteps=t_terminal_real.float(),
            plane_ids=real_clean_pids,
        )
    
    r2 = torch.zeros((), device=device)
    if args.r1_every > 0 and (global_step % args.r1_every == 0):
        r2 = r1_regularization(  # same function, different inputs
            discriminator=disc,
            real_samples=fake_terminal_slices.detach().float(),
            timesteps=t_terminal.float(),
            plane_ids=fake_terminal_pids.detach(),
        )

    loss_D_total = d_loss.float() + 0.5 * args.r1_gamma * r1.float() + 0.5 * args.r2_gamma * r2.float()

    scaler_D.scale(loss_D_total).backward()
    scaler_D.unscale_(optimizer_D)
    torch.nn.utils.clip_grad_norm_(disc.parameters(), max_norm=args.grad_clip_D)
    scaler_D.step(optimizer_D)
    scaler_D.update()

    return {
        "loss_D": float(d_loss.item()),
        "loss_D_terminal": float(d_loss_terminal.item()),
        "loss_D_inter": float(d_loss_inter.item()) if has_inter else 0.0,
        "r1": float(r1.item()),
        "r2": float(r2.item()),
        "real_score_term": float(real_term_scores.mean().item()),
        "fake_score_term": float(fake_term_scores.mean().item()),
        "real_score_inter": float(real_inter_scores.mean().item()) if has_inter else 0.0,
        "fake_score_inter": float(fake_inter_scores.mean().item()) if has_inter else 0.0,
    }

# =====================================================================
# Generator step
# =====================================================================
def _per_sample_fm_l1(feats_a: torch.Tensor, feats_b: torch.Tensor) -> torch.Tensor:
    """
    Per-sample L1 feature distance (not the degenerate mean-of-features).
    Accepts either [B,C] or [B,C,H,W]. Reduces to scalar.
    """
    diff = (feats_a - feats_b).abs()
    return diff.reshape(diff.size(0), -1).mean()


def _compute_term_grad_norm_wrt(
    loss_term: torch.Tensor,
    wrt_tensors: list[torch.Tensor],
    scaler: GradScaler,
) -> float:
    """
    Measure the L2 norm of d(loss_term)/d(wrt_tensors) using torch.autograd.grad.
    Does not touch the model's .grad buffers and does not re-run the UNet
    backward, so it is safe with gradient checkpointing.
    """
    valid = [t for t in wrt_tensors if t is not None and t.requires_grad]
    if not valid:
        return 0.0
    scaled = scaler.scale(loss_term)
    try:
        grads = torch.autograd.grad(
            outputs=scaled,
            inputs=valid,
            retain_graph=True,
            create_graph=False,
            allow_unused=True,
        )
    except RuntimeError:
        return 0.0
    inv_scale = 1.0 / float(scaler.get_scale())
    norm_sq = 0.0
    for g in grads:
        if g is not None:
            norm_sq += (g.detach().float() * inv_scale).norm(2).item() ** 2
    return math.sqrt(norm_sq)


# =====================================================================
# Flow trajectory diagnostics (laminar vs turbulent flow analysis)
# =====================================================================
@torch.no_grad()
def _radial_power_spectrum(img2d: torch.Tensor, low_k: int, high_k: int) -> tuple[float, float]:
    """
    Average power in two radial bands of a 2D image's FFT.
    Returns (low_band_mean, high_band_mean):
      low_band  = mean power for radii in [0, low_k)
      high_band = mean power for radii in [high_k, min(H,W)/2)
    A healthy flow grows low-frequency power first, high-frequency last.
    """
    img = img2d.detach().float()
    if img.dim() == 3:
        img = img.mean(dim=0)  # collapse channel
    H, W = img.shape
    fft_shift = torch.fft.fftshift(torch.fft.fft2(img))
    power = fft_shift.real ** 2 + fft_shift.imag ** 2

    cy, cx = H // 2, W // 2
    yy, xx = torch.meshgrid(
        torch.arange(H, device=img.device) - cy,
        torch.arange(W, device=img.device) - cx,
        indexing="ij",
    )
    r = torch.sqrt(yy.float() ** 2 + xx.float() ** 2)
    low_mask = r < float(low_k)
    high_mask = (r >= float(high_k)) & (r < float(min(H, W) // 2))
    low_band = float(power[low_mask].mean().item()) if low_mask.any() else 0.0
    high_band = float(power[high_mask].mean().item()) if high_mask.any() else 0.0
    return low_band, high_band


@torch.no_grad()
def _wasserstein1_pixel_hist(
    img_a: torch.Tensor, img_b: torch.Tensor,
    nbins: int = 50, vmin: float = -1.0, vmax: float = 1.0,
) -> float:
    """1D Wasserstein distance between pixel-intensity histograms of two images."""
    a = img_a.detach().float().reshape(-1).cpu().numpy()
    b = img_b.detach().float().reshape(-1).cpu().numpy()
    edges = np.linspace(vmin, vmax, nbins + 1)
    pa, _ = np.histogram(a, bins=edges, density=True)
    pb, _ = np.histogram(b, bins=edges, density=True)
    pa = pa / (pa.sum() + 1e-12)
    pb = pb / (pb.sum() + 1e-12)
    dx = (vmax - vmin) / nbins
    return float(np.sum(np.abs(np.cumsum(pa) - np.cumsum(pb))) * dx)


@torch.no_grad()
def _compute_trajectory_diagnostics(
    args,
    flow: torch.nn.Module,
    input_shape: tuple,
    device: torch.device,
    real_sample_for_w1: torch.Tensor | None = None,
) -> dict[str, float]:
    """
    No-grad diagnostic rollout computing flow-trajectory metrics.
    Does NOT touch training state or gradients. See module notes for the
    full metric list. Cost: ~(1 + flow_diag_seeds) rollouts, no backward,
    no discriminator.
    """
    model_was_training = flow.training
    flow.eval()

    metrics: dict[str, float] = {}
    n_steps = args.unroll_steps
    dt = args.unroll_dt

    # ---- Primary trajectory (single sample, full diagnostics) ----
    z_init = torch.randn((1, *input_shape), device=device, dtype=torch.float32)
    z_cur = z_init.clone()
    z_start = z_cur.clone()

    velocity_norms: list[float] = []
    velocity_vecs: list[torch.Tensor] = []
    displacements: list[float] = []
    spatial_peaks: list[float] = []
    spec_low: list[float] = []
    spec_high: list[float] = []
    w1_ideal: list[float] = []

    data_anchor = None
    if real_sample_for_w1 is not None:
        rs = real_sample_for_w1.detach()
        if rs.dim() == 4:
            rs = rs[0]
        data_anchor = rs  # [C, H, W]

    for k in range(n_steps):
        t_pre = torch.full((1,), k * dt, device=device, dtype=torch.float32)
        v1 = flow(t=t_pre, x=z_cur, y=None)
        z_mid = z_cur + 0.5 * dt * v1
        t_mid = t_pre + 0.5 * dt
        v2 = flow(t=t_mid, x=z_mid, y=None)

        v_flat = v2.detach().reshape(1, -1)
        velocity_norms.append(float(v_flat.norm(dim=1).item()))
        velocity_vecs.append(v_flat[0])

        # spatial localization: L_inf / RMS  (diffuse ~ small, jet ~ large)
        l_inf = float(v2.detach().abs().max().item())
        rms = float(v2.detach().pow(2).mean().sqrt().item())
        spatial_peaks.append(l_inf / (rms + 1e-12))

        z_prev = z_cur
        z_cur = z_cur + dt * v2
        displacements.append(float((z_cur - z_prev).reshape(1, -1).norm(dim=1).item()))

        # radial spectrum of central XY slice
        D = z_cur.shape[2]
        slice_2d = z_cur[0, :, D // 2, :, :]  # [C, H, W]
        lp, hp = _radial_power_spectrum(
            slice_2d, args.flow_diag_spectrum_low_k, args.flow_diag_spectrum_high_k
        )
        spec_low.append(lp)
        spec_high.append(hp)

        # W1 to the ideal interpolant (1-t)*noise + t*data
        if data_anchor is not None:
            t_post = (k + 1) * dt
            noise_slice = z_init[0, :, D // 2, :, :]
            ideal = (1.0 - t_post) * noise_slice + t_post * data_anchor
            w1_ideal.append(_wasserstein1_pixel_hist(slice_2d, ideal))

    # per-step metrics
    for k in range(n_steps):
        metrics[f"flow/vel/step_{k}_norm"] = velocity_norms[k]
        metrics[f"flow/disp/step_{k}"] = displacements[k]
        metrics[f"flow/vel/spatial_pk_step_{k}"] = spatial_peaks[k]
        metrics[f"flow/spectrum/low_t_{k}"] = spec_low[k]
        metrics[f"flow/spectrum/high_t_{k}"] = spec_high[k]
        if w1_ideal:
            metrics[f"flow/path/w1_to_ideal_t_{k}"] = w1_ideal[k]

    # velocity-norm summary scalars
    vn = torch.tensor(velocity_norms)
    mean_vn = float(vn.mean().item())
    metrics["flow/vel/mean_norm"] = mean_vn
    metrics["flow/vel/peak_to_mean"] = float(vn.max().item()) / (mean_vn + 1e-12)
    metrics["flow/vel/last_to_mean"] = velocity_norms[-1] / (mean_vn + 1e-12)
    metrics["flow/vel/std_over_mean"] = float(vn.std().item()) / (mean_vn + 1e-12)

    # consecutive velocity-direction cosine similarity (laminar vs turbulent)
    cos_sims: list[float] = []
    for k in range(len(velocity_vecs) - 1):
        cs = float(F.cosine_similarity(
            velocity_vecs[k].unsqueeze(0), velocity_vecs[k + 1].unsqueeze(0)
        ).item())
        metrics[f"flow/curv/cos_sim_{k}_to_{k+1}"] = cs
        cos_sims.append(cs)
    if cos_sims:
        metrics["flow/curv/mean_cos_sim"] = sum(cos_sims) / len(cos_sims)
        metrics["flow/curv/min_cos_sim"] = min(cos_sims)

    # straightness and action
    straight = float((z_cur - z_start).reshape(1, -1).norm(dim=1).item())
    path_len = sum(displacements)
    metrics["flow/traj/straightness"] = straight / (path_len + 1e-12)
    metrics["flow/traj/path_length"] = path_len
    metrics["flow/traj/straight_line"] = straight
    action_total = float(sum(0.5 * dt * (v ** 2) for v in velocity_norms))
    metrics["flow/action/total"] = action_total
    metrics["flow/action/geodesic_gap"] = action_total - 0.5 * (straight ** 2)

    # ---- Multi-seed terminal variance ----
    n_seeds = max(2, args.flow_diag_seeds)
    terminals: list[torch.Tensor] = []
    for _s in range(n_seeds):
        z_s = torch.randn((1, *input_shape), device=device, dtype=torch.float32)
        for k in range(n_steps):
            t_pre = torch.full((1,), k * dt, device=device, dtype=torch.float32)
            v1 = flow(t=t_pre, x=z_s, y=None)
            z_mid_s = z_s + 0.5 * dt * v1
            t_mid = t_pre + 0.5 * dt
            v2 = flow(t=t_mid, x=z_mid_s, y=None)
            z_s = z_s + dt * v2
        terminals.append(z_s.detach())
    per_voxel_var = torch.cat(terminals, dim=0).var(dim=0).reshape(-1)
    metrics["flow/traj/voxel_var_median"] = float(per_voxel_var.median().item())
    metrics["flow/traj/voxel_var_top5"] = float(torch.quantile(per_voxel_var.float(), 0.95).item())
    metrics["flow/traj/voxel_var_mean"] = float(per_voxel_var.mean().item())

    if model_was_training:
        flow.train()
    return metrics


def generator_train_step(
    args,
    flow: torch.nn.Module,
    disc: torch.nn.Module,
    optimizer_G: torch.optim.Optimizer,
    scaler_G: GradScaler,
    fake_terminal_slices: torch.Tensor,
    fake_terminal_pids: torch.Tensor,
    fake_inter_slices: torch.Tensor | None,
    fake_inter_t: torch.Tensor | None,
    fake_inter_pids: torch.Tensor | None,
    real_clean_slices: torch.Tensor,
    real_clean_pids: torch.Tensor,
    device: torch.device,
    *,
    log_grad_norms: bool = False,
    experiment=None,
    global_step: int = 0,
) -> dict[str, float]:
    optimizer_G.zero_grad(set_to_none=True)

    has_inter = fake_inter_slices is not None and fake_inter_slices.numel() > 0

    t_terminal = torch.ones(fake_terminal_slices.size(0), device=device, dtype=torch.float32)
    t_terminal_real = torch.ones(real_clean_slices.size(0), device=device, dtype=torch.float32)

    with autocast(
        device_type=device.type,
        dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        enabled=(args.use_amp and device.type == "cuda"),
    ):
        # Terminal adversarial loss (dominant)
        fake_scores_term = disc(fake_terminal_slices, timesteps=t_terminal, plane_ids=fake_terminal_pids)
        loss_adv_term = generator_loss_nonsat(fake_scores_term)

        # Intermediate adversarial loss (secondary)
        if has_inter:
            fake_scores_inter = disc(
                fake_inter_slices,
                timesteps=fake_inter_t,
                plane_ids=fake_inter_pids,
            )
            loss_adv_inter = generator_loss_nonsat(fake_scores_inter)
        else:
            loss_adv_inter = torch.zeros((), device=device)
            fake_scores_inter = torch.zeros((), device=device)

        loss_adv = args.lambda_adv_terminal * loss_adv_term + args.lambda_adv_inter * loss_adv_inter

        # Feature matching on CLEAN features (terminal only)
        loss_fm = torch.zeros((), device=device)
        if args.use_fm:
            # Match real clean to fake terminal on features; real is batch of B*3*K, pids match
            # We need per-sample pairing; use plane-stratified random pairing.
            real_feat_slices, real_feat_pids, _ = _pair_reals_to_plane(
                real_clean_slices, real_clean_pids, fake_terminal_pids
            )

            try:
                out_fake = disc.forward_features(
                    fake_terminal_slices,
                    timesteps=t_terminal,
                    plane_ids=fake_terminal_pids,
                    return_layers=True,
                )
                out_real = disc.forward_features(
                    real_feat_slices,
                    timesteps=torch.ones(real_feat_slices.size(0), device=device, dtype=torch.float32),
                    plane_ids=real_feat_pids,
                    return_layers=True,
                )
                per_layer = (
                    args.fm_per_layer
                    and getattr(out_fake, "layer_features", None)
                    and getattr(out_real, "layer_features", None)
                )
                if per_layer:
                    loss_fm = sum(
                        _per_sample_fm_l1(ff, fr.detach())
                        for ff, fr in zip(out_fake.layer_features, out_real.layer_features)
                    )
                else:
                    loss_fm = _per_sample_fm_l1(out_fake.features, out_real.features.detach())
            except TypeError:
                out_fake = disc.forward_features(
                    fake_terminal_slices, timesteps=t_terminal, plane_ids=fake_terminal_pids,
                )
                out_real = disc.forward_features(
                    real_feat_slices,
                    timesteps=torch.ones(real_feat_slices.size(0), device=device, dtype=torch.float32),
                    plane_ids=real_feat_pids,
                )
                loss_fm = _per_sample_fm_l1(out_fake.features, out_real.features.detach())

        # Terminal binarization prior (for data in [-1,1]): pushes values toward {-1,+1}
        # For grayscale multi-phase data, set args.lambda_bin=0.
        if args.lambda_bin > 0.0:
            # Symmetric binarization prior (pulls toward both -1 and +1, but allows mid-range values to persist if they help with FM)
            # loss_bin = (1.0 - fake_terminal_slices.pow(2)).clamp(min=0.0).mean()
            # Asymmetric binarization prior
            gap_pos = F.relu(1.0 - fake_terminal_slices).mean()  # distance to +1 from below
            gap_neg = F.relu(1.0 + fake_terminal_slices).mean()  # distance to −1 from above
            loss_bin = 0.3 * gap_pos + 1.0 * gap_neg             # heavier weight on the failing side
        else:
            loss_bin = torch.zeros((), device=device)

        # Porosity / mean-intensity matching on terminal slices (per-plane average)
        if args.lambda_por > 0.0:
            real_mean = real_clean_slices.mean()
            fake_mean = fake_terminal_slices.mean()
            loss_por = (real_mean.detach() - fake_mean).abs()
        else:
            loss_por = torch.zeros((), device=device)

        loss_G = (
            loss_adv
            + args.lambda_fm * loss_fm
            + args.lambda_bin * loss_bin
            + args.lambda_por * loss_por
        )

    grad_norms = {}
    if log_grad_norms:
        # Measure gradient magnitude of each term w.r.t. the generator's
        # fake-space outputs (slices). This avoids re-running the UNet backward
        # and is therefore compatible with gradient checkpointing.
        wrt = [fake_terminal_slices]
        if has_inter and fake_inter_slices is not None:
            wrt.append(fake_inter_slices)
        try:
            grad_norms["grad_adv_term"]  = _compute_term_grad_norm_wrt(loss_adv_term, wrt, scaler_G)
            if has_inter:
                grad_norms["grad_adv_inter"] = _compute_term_grad_norm_wrt(loss_adv_inter, wrt, scaler_G)
            if args.use_fm:
                grad_norms["grad_fm"]    = _compute_term_grad_norm_wrt(args.lambda_fm * loss_fm, wrt, scaler_G)
            if args.lambda_bin > 0.0:
                grad_norms["grad_bin"]   = _compute_term_grad_norm_wrt(args.lambda_bin * loss_bin, wrt, scaler_G)
            if args.lambda_por > 0.0:
                grad_norms["grad_por"]   = _compute_term_grad_norm_wrt(args.lambda_por * loss_por, wrt, scaler_G)
        except RuntimeError as e:
            print(f"grad norm logging skipped: {e}")
            grad_norms = {}

    scaler_G.scale(loss_G).backward()
    scaler_G.unscale_(optimizer_G)
    torch.nn.utils.clip_grad_norm_(flow.parameters(), max_norm=args.grad_clip_G)
    scaler_G.step(optimizer_G)
    scaler_G.update()

    result = {
        "loss_G": float(loss_G.item()),
        "loss_adv": float(loss_adv.item()),
        "loss_adv_term": float(loss_adv_term.item()),
        "loss_adv_inter": float(loss_adv_inter.item()) if has_inter else 0.0,
        "loss_fm": float(loss_fm.item()) if args.use_fm else 0.0,
        "loss_bin": float(loss_bin.item()),
        "loss_por": float(loss_por.item()),
        "fake_score_term": float(fake_scores_term.mean().item()),
        "fake_score_inter": float(fake_scores_inter.mean().item()) if has_inter else 0.0,
    }
    result.update(grad_norms)
    return result


def _pair_reals_to_plane(
    real_imgs: torch.Tensor,
    real_plane_ids: torch.Tensor,
    target_plane_ids: torch.Tensor,
):
    """
    For each target plane id, sample a real image matching that plane.
    Falls back to any real if the requested plane is absent.
    """
    B_real = real_imgs.size(0)
    pools: dict[int, torch.Tensor] = {}
    for p in torch.unique(real_plane_ids).tolist():
        pools[int(p)] = torch.nonzero(real_plane_ids == int(p), as_tuple=False).view(-1)

    chosen = []
    for p in target_plane_ids.tolist():
        p = int(p)
        if p in pools and pools[p].numel() > 0:
            pool = pools[p]
            j = pool[torch.randint(0, pool.numel(), (1,), device=pool.device)]
        else:
            j = torch.randint(0, B_real, (1,), device=real_imgs.device)
        chosen.append(j)

    idxs = torch.cat(chosen, dim=0)
    return real_imgs[idxs], real_plane_ids[idxs], idxs


# =====================================================================
# LR schedule
# =====================================================================
def build_lr_scheduler(optimizer, total_steps, warmup_steps, schedule="cosine"):
    if schedule == "none":
        return None
    from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
    warmup_steps = max(1, warmup_steps)
    warmup = LinearLR(optimizer, start_factor=0.1, total_iters=warmup_steps)
    cosine = CosineAnnealingLR(optimizer, T_max=max(1, total_steps - warmup_steps), eta_min=1e-6)
    return SequentialLR(optimizer, schedulers=[warmup, cosine], milestones=[warmup_steps])


# =====================================================================
# Visualization: 3-plane, 4x4 auto-spaced slice grid
# =====================================================================
def _auto_indices(n: int, k: int) -> np.ndarray:
    """Return k unique, auto-spaced indices in [0, n-1]."""
    if k >= n:
        return np.arange(n)
    return np.linspace(0, n - 1, k).round().astype(int)


def save_three_plane_figure(
    volume: torch.Tensor,        # (C, D, H, W)
    path: Path,
    normalize: bool,
    title: str,
    nrow: int = 4,
    ncol: int = 4,
):
    """
    Save a figure with 3 subfigures (XY, XZ, YZ).
    Each subfigure is a nrow x ncol grid of 16 auto-spaced slices along that axis.
    """
    assert volume.dim() == 4, f"expected (C,D,H,W), got {tuple(volume.shape)}"
    vol = volume.detach().float().cpu()
    C, D, H, W = vol.shape
    k = nrow * ncol

    plane_specs = [
        ("XY  (fix z, vary along D)", 1, D),
        ("XZ  (fix y, vary along H)", 2, H),
        ("YZ  (fix x, vary along W)", 3, W),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(18, 6.5))
    fig.suptitle(title, fontsize=14)

    for ax, (name, axis, n) in zip(axes, plane_specs):
        idxs = _auto_indices(n, k)
        slices = []
        for i in idxs:
            if axis == 1:
                sl = vol[:, int(i), :, :]
            elif axis == 2:
                sl = vol[:, :, int(i), :]
            else:
                sl = vol[:, :, :, int(i)]
            slices.append(sl)
        stacked = torch.stack(slices, dim=0)  # (k, C, h, w)
        grid = make_grid(stacked, nrow=ncol, normalize=normalize, padding=2, scale_each=False)
        # Convert to displayable array
        g = grid.permute(1, 2, 0).numpy()
        if g.shape[-1] == 1:
            g = g[..., 0]
            ax.imshow(g, cmap="gray", vmin=None if normalize else -1.0, vmax=None if normalize else 1.0)
        else:
            if not normalize:
                g = np.clip((g + 1.0) / 2.0, 0.0, 1.0)
            ax.imshow(g)
        ax.set_title(f"{name}  (slices={list(map(int, idxs))[:4]}…)", fontsize=10)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# =====================================================================
# Intensity stats (ported from DDPM code)
# =====================================================================
def log_intensity_stats_and_plot(experiment,
                                 real_tensor: torch.Tensor,
                                 fake_tensor: torch.Tensor,
                                 exp_path: Path,
                                 epoch: int,
                                 bins: int = 50,
                                 dpi: int = 200):
    with torch.no_grad():
        def _flatten(x):
            return x.detach().to(torch.float32).cpu().view(-1).numpy()

        r = _flatten(real_tensor)
        f = _flatten(fake_tensor)
        mu_r, sd_r = float(r.mean()), float(r.std())
        mu_f, sd_f = float(f.mean()), float(f.std())

        fig, ax = plt.subplots(figsize=(7.5, 4.0))
        ax.hist(r, bins=bins, range=(-1, 1), density=True, alpha=0.5,
                label=f"Real μ={mu_r:.3f}, σ={sd_r:.3f}")
        ax.hist(f, bins=bins, range=(-1, 1), density=True, alpha=0.5,
                label=f"Fake μ={mu_f:.3f}, σ={sd_f:.3f}")
        ax.set_title("Pixel intensity distribution — Real vs Fake", fontsize=12)
        ax.set_xlabel("Intensity ([-1,1])")
        ax.set_ylabel("Density")
        ax.legend(frameon=False)
        plt.tight_layout()
        path = exp_path / f"intensity_stats_epoch_{epoch:04d}.png"
        plt.savefig(path, dpi=dpi, bbox_inches="tight")
        plt.close(fig)
        try:
            experiment.log_image(str(path), name=f"intensity_stats_epoch_{epoch}")
        except Exception:
            pass
        return (mu_r, sd_r), (mu_f, sd_f)


# =====================================================================
# Structural descriptors (ported from DDPM code, trimmed)
# =====================================================================
def _align_and_normalize(x1, y1, x2, y2, eps=1e-12):
    x1 = np.asarray(x1, dtype=float); x2 = np.asarray(x2, dtype=float)
    y1 = np.asarray(y1, dtype=float); y2 = np.asarray(y2, dtype=float)
    y1 = np.clip(np.nan_to_num(y1, nan=0.0, posinf=0.0, neginf=0.0), 0.0, None)
    y2 = np.clip(np.nan_to_num(y2, nan=0.0, posinf=0.0, neginf=0.0), 0.0, None)
    if np.allclose(x1, x2) and len(x1) == len(y1) == len(y2):
        x_common = x1.copy(); p = y1.copy(); q = y2.copy()
    else:
        xmin = max(np.min(x1), np.min(x2)); xmax = min(np.max(x1), np.max(x2))
        if not np.isfinite(xmin) or not np.isfinite(xmax) or xmax <= xmin:
            L = max(min(len(y1), len(y2)), 2)
            x_common = np.arange(L, dtype=float); p = y1[:L]; q = y2[:L]
        else:
            L = max(min(len(y1), len(y2)), 2)
            x_common = np.linspace(xmin, xmax, num=L)
            p = np.interp(x_common, x1, y1, left=0.0, right=0.0)
            q = np.interp(x_common, x2, y2, left=0.0, right=0.0)
    p = p + eps; q = q + eps
    ps_, qs_ = p.sum(), q.sum()
    if ps_ <= 0 or qs_ <= 0:
        p = np.full_like(p, 1.0 / len(p)); q = np.full_like(q, 1.0 / len(q))
    else:
        p = p / ps_; q = q / qs_
    return x_common, p, q


def _kl(p, q): return float(np.sum(p * np.log(p / q)))
def _js_bits(p, q):
    m = 0.5 * (p + q)
    return float(0.5 * (np.sum(p * np.log2(p / m)) + np.sum(q * np.log2(q / m))))
def _wd1d(x, p, q):
    idx = np.argsort(x); x = x[idx]; p = p[idx]; q = q[idx]
    Fp = np.cumsum(p); Fq = np.cumsum(q); dx = np.diff(x)
    if len(dx) == 0: return 0.0
    return float(np.sum(np.abs(Fp[:-1] - Fq[:-1]) * dx))


@torch.no_grad()
def structural_descriptors_compare(
    real_imgs: torch.Tensor,          # (N,H,H) or (N,1,H,H)
    fake_vols: torch.Tensor,          # (M,D,H,W) or (M,1,D,H,W)
    threshold: float,
    exp_path: Path,
    epoch: int,
    experiment,
    vol_axis: int = 0,
    max_slices_per_volume: int | None = 8,
    psd_bins: int = 10,
    tpc_bins: int = 100,
):
    if not _HAS_PS:
        print("porespy not installed; skipping structural descriptors")
        return None

    if real_imgs.ndim == 4:
        real_imgs = real_imgs.squeeze(1)
    if fake_vols.ndim == 5:
        fake_vols = fake_vols.squeeze(1)

    real_np = real_imgs.detach().cpu().numpy()
    fake_np = fake_vols.detach().cpu().numpy()

    N, Hr, Wr = real_np.shape
    M = fake_np.shape[0]
    axis_size = fake_np.shape[1 + vol_axis]
    if max_slices_per_volume is None or max_slices_per_volume >= axis_size:
        slice_indices = np.arange(axis_size)
    else:
        slice_indices = np.linspace(0, axis_size - 1, num=max_slices_per_volume, dtype=int)

    fake_slices = []
    for m in range(M):
        for i in slice_indices:
            if vol_axis == 0:   sl = fake_np[m, i, :, :]
            elif vol_axis == 1: sl = fake_np[m, :, i, :]
            else:               sl = fake_np[m, :, :, i]
            fake_slices.append(sl)
    fake_slices = np.stack(fake_slices, axis=0)

    real_bin = real_np > threshold
    fake_bin = fake_slices > threshold

    def compute_stats(images_bool, descriptor_func):
        xs, ys = [], []
        for im in images_bool:
            try:
                d = descriptor_func(im)
                if hasattr(d, "L") and hasattr(d, "pdf"):
                    xs.append(np.asarray(d.L)); ys.append(np.asarray(d.pdf))
                elif hasattr(d, "bin_centers") and hasattr(d, "pdf"):
                    xs.append(np.asarray(d.bin_centers)); ys.append(np.asarray(d.pdf))
                elif hasattr(d, "bin_centers") and hasattr(d, "frequency"):
                    xs.append(np.asarray(d.bin_centers)); ys.append(np.asarray(d.frequency))
                elif hasattr(d, "distance") and hasattr(d, "correlation"):
                    xs.append(np.asarray(d.distance)); ys.append(np.asarray(d.correlation))
            except Exception:
                continue
        if not xs:
            return None, None, None
        x_ref = xs[0]
        mlen = min(len(y) for y in ys)
        yt = np.stack([y[:mlen] for y in ys], axis=0)
        return x_ref[:mlen], yt.mean(axis=0), yt.std(axis=0)

    def chord_length_func(im_bool):
        ch = ps.filters.apply_chords(im=im_bool)
        return ps.metrics.chord_length_distribution(im=ch, bins=32)

    def lineal_path_func(im_bool):
        lp = ps.filters.distance_transform_lin(im_bool)
        return ps.metrics.lineal_path_distribution(lp, bins=32)

    def pore_size_func(im_bool):
        lt = ps.filters.local_thickness(im_bool)
        return ps.metrics.pore_size_distribution(im=lt, bins=psd_bins, log=False)

    def two_point_func(im):
        return ps.metrics.two_point_correlation(im, bins=tpc_bins)

    chord_real = compute_stats(real_bin, chord_length_func)
    chord_fake = compute_stats(fake_bin, chord_length_func)
    lineal_real = compute_stats(real_bin, lineal_path_func)
    lineal_fake = compute_stats(fake_bin, lineal_path_func)
    psd_real = compute_stats(real_bin, pore_size_func)
    psd_fake = compute_stats(fake_bin, pore_size_func)
    tpc_real = compute_stats(real_bin, two_point_func)
    tpc_fake = compute_stats(fake_bin, two_point_func)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Structural Descriptors: Real vs Generated", fontsize=16, fontweight="bold")

    def plot_desc(ax, real_data, fake_data, title, xlabel, ylabel):
        if real_data[0] is None or fake_data[0] is None:
            ax.text(0.5, 0.5, f"{title}\nfailed", ha="center", va="center", transform=ax.transAxes)
            return None
        x_r, yr_m, yr_s = real_data
        x_f, yf_m, yf_s = fake_data
        x_c, p, q = _align_and_normalize(x_r, yr_m, x_f, yf_m)
        kl = _kl(p, q); js = _js_bits(p, q); wd = _wd1d(x_c, p, q)
        ax.plot(x_r, yr_m, "b-", lw=2, label=f"Real (N={real_bin.shape[0]})")
        ax.fill_between(x_r, yr_m - yr_s, yr_m + yr_s, alpha=0.2, color="blue")
        ax.plot(x_f, yf_m, "r-", lw=2, label=f"Gen  (K={fake_bin.shape[0]})")
        ax.fill_between(x_f, yf_m - yf_s, yf_m + yf_s, alpha=0.2, color="red")
        ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
        ax.set_title(f"{title}\nKL={kl:.3g} | JS={js:.3g} | WD={wd:.3g}", fontweight="bold")
        ax.legend(); ax.grid(True, alpha=0.3)
        return {"KL": kl, "JS": js, "WD": wd}

    d1 = plot_desc(axes[0, 0], chord_real, chord_fake, "Chord Length", "length (px)", "PDF")
    d2 = plot_desc(axes[0, 1], lineal_real, lineal_fake, "Lineal Path", "length (px)", "PDF")
    d3 = plot_desc(axes[1, 0], psd_real, psd_fake, "Pore Size", "size (px)", "PDF")
    d4 = plot_desc(axes[1, 1], tpc_real, tpc_fake, "Two-Point Correlation", "distance (px)", "S2")

    plt.tight_layout()
    path = exp_path / f"structural_descriptors_epoch_{epoch:04d}.png"
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    try:
        experiment.log_image(str(path), name=f"structural_descriptors_epoch_{epoch}")
    except Exception:
        pass

    try:
        for name, d in [("chord", d1), ("lineal", d2), ("psd", d3), ("tpc", d4)]:
            if d is not None:
                experiment.log_metric(f"desc/{name}_KL", d["KL"], step=epoch)
                experiment.log_metric(f"desc/{name}_JS", d["JS"], step=epoch)
                experiment.log_metric(f"desc/{name}_WD", d["WD"], step=epoch)
    except Exception:
        pass
    return {"chord": d1, "lineal": d2, "psd": d3, "tpc": d4}


# =====================================================================
# Train
# =====================================================================
def train(args: ScriptArguments):
    experiment = comet_ml.Experiment(
        project_name=os.environ.get("COMET_PROJECT"),
        workspace=os.environ.get("COMET_WORKSPACE"),
    )
    experiment.log_parameters(vars(args))
    experiment.set_name(args.exp)

    output_dir = Path(args.output_dir) / "cfm" / args.dataset
    fig_dir = output_dir / "figs"
    output_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(args.seed)
    print(f"Using device: {device}")

    # ---- Dataset ----
    dataset = get_image_dataset(
        args.dataset, root=Path(args.data_root), train=True,
        transform=get_train_transform(
            horizontal_flip=args.horizontal_flip,
            image_size=args.image_size, crop_size=args.crop_size,
        ),
        synthetic_length=args.synthetic_length,
        choose_orientation=args.choose_orientation,
    )
    dataloader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True, drop_last=True,
        num_workers=args.num_workers, pin_memory=(device.type == "cuda"),
    )
    adv_real_loader = DataLoader(
        dataset, batch_size=48, shuffle=True, drop_last=False,
        num_workers=args.num_workers, pin_memory=(device.type == "cuda"),
    )
    adv_real_iter = _infinite_real_batches(adv_real_loader)
    print(f"Loaded {args.dataset} dataset ({len(dataset)} samples)")

    img0, _ = dataset[0]
    input_shape = (img0.size(0), args.volume_size, args.volume_size, args.volume_size)

    # ---- Real preview figures (also used for descriptors) ----
    real_preview_loader = DataLoader(
        dataset, batch_size=min(args.eval_num_real_samples, 128),
        shuffle=True, drop_last=False, num_workers=args.num_workers,
    )
    real_preview, _ = next(iter(real_preview_loader))
    for name, norm in [("real_preview_raw.png", False), ("real_preview_norm.png", True)]:
        p = output_dir / name
        save_image(make_grid(real_preview[:25], nrow=5), p, normalize=norm)
        try:
            experiment.log_image(str(p), name=f"{name}_{args.exp}")
        except Exception:
            pass

    # ---- Models ----
    flow = UNetModel(
        input_shape, num_channels=args.unet_num_channels,
        num_res_blocks=args.unet_num_res_blocks, num_classes=1,
        class_cond=False, dims=3, attention_resolutions="999999",  # bottleneck attn is unconditional
        use_checkpoint=args.unet_use_checkpoint, use_fp16=False, dropout=0.0,
        resblock_updown=False, use_scale_shift_norm=False,
    ).to(device)

    flow_ema = copy.deepcopy(flow)
    flow_ema.requires_grad_(False)
    flow_ema.eval()

    disc = ConditionalDiscriminator2D(
        in_channels=input_shape[0], base_channels=args.disc_base_channels,
        channel_multipliers=args.disc_channel_multipliers,
        timestep_embedding_dim=args.disc_timestep_embedding_dim,
        timestep_model_dim=args.disc_timestep_model_dim,
        plane_embedding_dim=args.disc_plane_embedding_dim,
        cond_hidden_dim=args.disc_cond_hidden_dim, num_planes=3,
        dropout=args.disc_dropout, use_sn_D=args.disc_use_sn,
    ).to(device)

    optimizer_G = torch.optim.AdamW(flow.parameters(), lr=args.learning_rate, betas=(0.0, 0.99))
    optimizer_D = torch.optim.AdamW(disc.parameters(), lr=args.disc_learning_rate, betas=(0.0, 0.99))
    scaler_G = GradScaler("cuda", enabled=(args.use_amp and device.type == "cuda"))
    scaler_D = GradScaler("cuda", enabled=(args.use_amp and device.type == "cuda"))

    model_size_summary(flow)
    model_size_summary(disc)

    # ---- LR schedulers ----
    steps_per_epoch = len(dataloader)
    total_steps = steps_per_epoch * args.n_epochs
    warmup_steps = steps_per_epoch * args.warmup_epochs
    scheduler_G = build_lr_scheduler(optimizer_G, total_steps, warmup_steps, args.lr_schedule)
    scheduler_D = build_lr_scheduler(optimizer_D, total_steps, warmup_steps, args.lr_schedule)

    # =================================================================
    # Per-epoch sampling + visualization
    # =================================================================
    def _sample_volumes(n: int, use_ema: bool, method: str) -> torch.Tensor:
        model = flow_ema if use_ema else flow
        model.eval()
        with torch.no_grad():
            x_init = torch.randn((n, *input_shape), dtype=torch.float32, device=device)
            if method == "training_euler":
                vols = rollout_training_euler(args, model, x_init, return_intermediates=False)
            elif method == "ode_midpoint":
                vols = rollout_ode_midpoint(args, model, x_init)
            else:
                raise ValueError(method)
        flow.train()
        return vols.detach().cpu()

    def _save_epoch_figures(epoch_num: int):
        # 8 figures per epoch: 2 samplers * 2 models * 2 norms
        # To keep eval time bounded, sample ONE volume for each (sampler, model) combo.
        for method in ["training_euler", "ode_midpoint"]:
            for use_ema in [True, False]:
                vols = _sample_volumes(1, use_ema=use_ema, method=method)
                vol = vols[0]  # (C, D, H, W)
                tag_m = "ema" if use_ema else "raw"
                for suffix, norm in [("raw", False), ("norm", True)]:
                    fname = f"epoch_{epoch_num:04d}_{method}_{tag_m}_{suffix}.png"
                    fpath = fig_dir / fname
                    title = (
                        f"epoch {epoch_num}  |  sampler={method}  |  model={tag_m}  |  "
                        f"{'normalized' if norm else 'raw [-1,1]'}"
                    )
                    save_three_plane_figure(vol, fpath, normalize=norm, title=title)
                    try:
                        experiment.log_image(str(fpath), name=f"{fname}_{args.exp}")
                    except Exception:
                        pass

    def _save_epoch_diagnostics(epoch_num: int):
        # Use ODE-midpoint + EMA for stats (best-quality samples we can get)
        vols = _sample_volumes(args.eval_num_fake_volumes, use_ema=True, method="ode_midpoint")
        # Gather a batch of real samples
        real_batch = []
        tmp_iter = iter(DataLoader(
            dataset, batch_size=min(args.eval_num_real_samples, 128),
            shuffle=True, num_workers=0, drop_last=False,
        ))
        got = 0
        while got < args.eval_num_real_samples:
            imgs, _ = next(tmp_iter)
            real_batch.append(imgs)
            got += imgs.size(0)
        real_batch = torch.cat(real_batch, dim=0)[:args.eval_num_real_samples]

        log_intensity_stats_and_plot(
            experiment, real_batch, vols, fig_dir, epoch_num
        )

        if args.eval_descriptors and _HAS_PS:
            try:
                structural_descriptors_compare(
                    real_imgs=real_batch,
                    fake_vols=vols,
                    threshold=args.eval_bin_threshold,
                    exp_path=fig_dir,
                    epoch=epoch_num,
                    experiment=experiment,
                )
            except Exception as e:
                print(f"descriptor eval failed: {e}")

    # ---- Gradient logging ----
    def log_comet_gradients(model, step):
        total_sq = sum(
            p.grad.detach().norm(2).item() ** 2
            for p in model.parameters() if p.grad is not None
        )
        experiment.log_metric("flow_grad_l2_step", math.sqrt(total_sq), step=step)

    # ---- Resume ----
    start_epoch, global_step = 0, 0
    if args.resume:
        resume_path = _find_resume_checkpoint(output_dir)
        if resume_path is None:
            print("Resume requested but no checkpoint found. Starting from scratch.")
        else:
            start_epoch, global_step = _load_checkpoint_maybe(
                resume_path, flow, device, optimizer_G, disc, optimizer_D, flow_ema,
            )
            print(f"Resumed from {resume_path} | epoch={start_epoch}, step={global_step}")
            for sched in [scheduler_G, scheduler_D]:
                if sched:
                    for _ in range(global_step):
                        sched.step()

    # =================================================================
    # MAIN LOOP
    # =================================================================
    for epoch in range(start_epoch, args.n_epochs):
        flow.train()
        disc.train()
        pbar = tqdm(dataloader, desc=f"Epoch {epoch + 1:3d}/{args.n_epochs}")
        for real_seed_imgs, _ in pbar:
            real_seed_imgs = real_seed_imgs.to(device, non_blocking=True)
            B = real_seed_imgs.size(0)

            # ---- Generate fake volumes (with gradient) ----
            with autocast(
                device_type=device.type,
                dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
                enabled=(args.use_amp and device.type == "cuda"),
            ):
                z_terminal, inter_vols, inter_t = policy_generate_unrolled(
                    args, flow, B, input_shape, device,
                )

            # Terminal fake slices (grad-enabled)
            fake_term_slices, _fake_term_t, fake_term_pids = sample_slices_from_volumes_multiplane(
                args,
                volumes=z_terminal,
                t_batch=torch.ones(B, device=device),
                device=device,
            )

            # Intermediate fake slices (grad-enabled, possibly empty)
            if inter_vols.numel() > 0:
                fake_inter_slices, fake_inter_t_s, fake_inter_pids = sample_slices_from_volumes_multiplane(
                    args, volumes=inter_vols, t_batch=inter_t, device=device,
                )
            else:
                fake_inter_slices = fake_inter_t_s = fake_inter_pids = None

            # ---- Fetch reals ----
            n_terminal_reals = fake_term_slices.size(0)
            real_clean_imgs, real_clean_pids = _next_real_batch_exact(
                adv_real_iter, n_terminal_reals, device
            )
            if fake_inter_slices is not None:
                n_inter_reals = fake_inter_slices.size(0)
                real_corr_imgs, real_corr_pids = _next_real_batch_exact(
                    adv_real_iter, n_inter_reals, device
                )
                real_corr_t = fake_inter_t_s.detach().clone()
                real_corr_slices = corrupt_images_to_timesteps(real_corr_imgs, real_corr_t)
            else:
                real_corr_slices = real_corr_t = real_corr_pids = None

            # ---- D step(s) ----
            d_metrics = None
            for _ in range(args.n_critic):
                d_metrics = discriminator_train_step(
                    args, disc, optimizer_D, scaler_D,
                    real_clean_slices=real_clean_imgs,
                    real_clean_pids=real_clean_pids,
                    fake_terminal_slices=fake_term_slices,
                    fake_terminal_pids=fake_term_pids,
                    real_corr_slices=real_corr_slices,
                    real_corr_t=real_corr_t,
                    real_corr_pids=real_corr_pids,
                    fake_inter_slices=fake_inter_slices,
                    fake_inter_t=fake_inter_t_s,
                    fake_inter_pids=fake_inter_pids,
                    global_step=global_step,
                    device=device,
                )

            # ---- G step ----
            should_log_grads = (args.grad_log_every > 0 and (global_step % args.grad_log_every == 0))
            g_metrics = generator_train_step(
                args, flow, disc, optimizer_G, scaler_G,
                fake_terminal_slices=fake_term_slices,
                fake_terminal_pids=fake_term_pids,
                fake_inter_slices=fake_inter_slices,
                fake_inter_t=fake_inter_t_s,
                fake_inter_pids=fake_inter_pids,
                real_clean_slices=real_clean_imgs,
                real_clean_pids=real_clean_pids,
                device=device,
                log_grad_norms=should_log_grads,
                experiment=experiment,
                global_step=global_step,
            )

            # EMA
            if global_step >= args.ema_start_step:
                update_ema(flow_ema, flow, args.ema_decay)

            if scheduler_G: scheduler_G.step()
            if scheduler_D: scheduler_D.step()

            # Logging
            experiment.log_metrics({
                "train/loss_D": d_metrics["loss_D"],
                "train/loss_D_term": d_metrics["loss_D_terminal"],
                "train/loss_D_inter": d_metrics["loss_D_inter"],
                "train/r1": d_metrics["r1"],
                "train/r2": d_metrics["r2"],
                "train/loss_G": g_metrics["loss_G"],
                "train/loss_adv": g_metrics["loss_adv"],
                "train/loss_adv_term": g_metrics["loss_adv_term"],
                "train/loss_adv_inter": g_metrics["loss_adv_inter"],
                "train/loss_fm": g_metrics["loss_fm"],
                "train/loss_bin": g_metrics["loss_bin"],
                "train/loss_por": g_metrics["loss_por"],
                "train/real_score_term": d_metrics["real_score_term"],
                "train/fake_score_term": d_metrics["fake_score_term"],
                "train/real_score_inter": d_metrics["real_score_inter"],
                "train/fake_score_inter": d_metrics["fake_score_inter"],
                "train/lr_G": optimizer_G.param_groups[0]["lr"],
                "train/lr_D": optimizer_D.param_groups[0]["lr"],
            }, step=global_step)

            if should_log_grads and "grad_adv_term" in g_metrics:
                grad_metrics = {
                    f"grad/{k.replace('grad_', '')}": v
                    for k, v in g_metrics.items()
                    if k.startswith("grad_")
                }
                # Useful ratios — these are what I actually want to see
                if "grad_adv_term" in g_metrics and g_metrics["grad_adv_term"] > 0:
                    denom = g_metrics["grad_adv_term"]
                    if "grad_bin" in g_metrics:
                        grad_metrics["grad/ratio_bin_over_adv"] = g_metrics["grad_bin"] / denom
                    if "grad_fm" in g_metrics:
                        grad_metrics["grad/ratio_fm_over_adv"]  = g_metrics["grad_fm"] / denom
                    if "grad_por" in g_metrics:
                        grad_metrics["grad/ratio_por_over_adv"] = g_metrics["grad_por"] / denom
                experiment.log_metrics(grad_metrics, step=global_step)

            if args.grad_log_every and (global_step % args.grad_log_every == 0):
                log_comet_gradients(flow, global_step)

            # ---- Flow trajectory diagnostics (laminar vs turbulent) ----
            should_log_flow = (
                args.flow_log_every > 0
                and global_step > 0
                and (global_step % args.flow_log_every == 0)
            )
            if should_log_flow:
                try:
                    real_anchor = (
                        real_clean_imgs[0:1] if real_clean_imgs.size(0) > 0 else None
                    )
                    flow_metrics = _compute_trajectory_diagnostics(
                        args, flow, input_shape, device,
                        real_sample_for_w1=real_anchor,
                    )
                    experiment.log_metrics(flow_metrics, step=global_step)
                except Exception as e:
                    print(f"flow diagnostics skipped: {e}")

            pbar.set_postfix({
                "G": f"{g_metrics['loss_G']:.3f}",
                "D": f"{d_metrics['loss_D']:.3f}",
                "term r/f": f"{d_metrics['real_score_term']:.2f}/{d_metrics['fake_score_term']:.2f}",
            })
            global_step += 1

        # ---- End of epoch ----
        epoch_num = epoch + 1

        if args.save_every > 0 and (epoch_num % args.save_every == 0):
            ckpt_path = output_dir / f"ckpt_epoch_{epoch_num:04d}.pth"
            torch.save({
                "epoch": epoch_num, "global_step": global_step,
                "model_state_dict": flow.state_dict(),
                "ema_state_dict": flow_ema.state_dict(),
                "optimizer_G_state_dict": optimizer_G.state_dict(),
                "optimizer_D_state_dict": optimizer_D.state_dict(),
                "disc_state_dict": disc.state_dict(),
                "args": vars(args), "input_shape": tuple(input_shape),
            }, ckpt_path)
            torch.save(flow.state_dict(), output_dir / "ckpt.pth")
            torch.save(flow_ema.state_dict(), output_dir / "ckpt_ema.pth")
            print(f"Checkpoint saved: {ckpt_path}")

        if args.eval_every > 0 and (epoch_num % args.eval_every == 0):
            _save_epoch_figures(epoch_num)
            try:
                _save_epoch_diagnostics(epoch_num)
            except Exception as e:
                print(f"diagnostics failed at epoch {epoch_num}: {e}")

    torch.save(flow.state_dict(), output_dir / "ckpt.pth")
    torch.save(flow_ema.state_dict(), output_dir / "ckpt_ema.pth")
    print(f"Final checkpoints saved to {output_dir}")


# =====================================================================
# Final-pass sampling (post-training)
# =====================================================================
def generate_samples_and_save_animation(args: ScriptArguments):
    output_dir = Path(args.output_dir) / "cfm" / args.dataset
    assert output_dir.is_dir(), f"Output directory {output_dir} does not exist"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(args.seed)

    dataset = get_image_dataset(
        args.dataset, root=Path(args.data_root), train=False,
        transform=get_test_transform(image_size=args.image_size, crop_size=args.crop_size),
        synthetic_length=16, choose_orientation=args.choose_orientation,
    )
    img0, _ = dataset[0]
    input_shape = (img0.size(0), args.volume_size, args.volume_size, args.volume_size)

    flow = UNetModel(
        input_shape, num_channels=args.unet_num_channels,
        num_res_blocks=args.unet_num_res_blocks, num_classes=1, class_cond=False,
        dims=3, attention_resolutions="999999", use_checkpoint=False,
        use_fp16=False, dropout=0.0,
    ).to(device)

    ema_path = output_dir / "ckpt_ema.pth"
    ckpt_path = ema_path if ema_path.exists() else output_dir / "ckpt.pth"
    flow.load_state_dict(torch.load(ckpt_path, map_location=device))
    flow.eval()
    print(f"Loaded weights from {ckpt_path}")

    x_init = torch.randn((9, *input_shape), dtype=torch.float32, device=device)
    vols = rollout_ode_midpoint(args, flow, x_init).detach().cpu()

    for i in range(vols.size(0)):
        save_three_plane_figure(
            vols[i],
            output_dir / f"final_volume_{i:02d}_norm.png",
            normalize=True,
            title=f"final sample {i} (ODE midpoint, {args.sampler_ode_steps} steps)",
        )
        save_three_plane_figure(
            vols[i],
            output_dir / f"final_volume_{i:02d}_raw.png",
            normalize=False,
            title=f"final sample {i} (ODE midpoint, {args.sampler_ode_steps} steps)",
        )
    print("Final samples saved.")


if __name__ == "__main__":
    parser = HfArgumentParser(ScriptArguments)
    script_args, *_ = parser.parse_args_into_dataclasses()
    if script_args.do_train:
        train(script_args)
    if script_args.do_sample:
        generate_samples_and_save_animation(script_args)