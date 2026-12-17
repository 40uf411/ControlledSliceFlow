# =====================================================================
# Adversarial flow-matching training, v2.
#
# ---------------------------------------------------------------------
# FILE MAP (single-file by design; samplers import UNetModel /
# rollout_ode_midpoint / save_three_plane_figure from this module):
#   1. Imports & global setup
#   2. ScriptArguments            (all config; grouped by concern)
#   3. Checkpoint / EMA helpers
#   4. Prior & rollout            (sample_prior_dc, sample_prior_mixture,
#                                  policy_generate_unrolled, rollout_*)
#   5. Slice extraction
#   6. Train steps                (discriminator_train_step,
#                                  generator_train_step)
#   7. Diagnostics & figures      (trajectory, descriptors, plots)
#   8. Reflow                     (buffer, dataset, regression epoch)
#   9. train()                    (orchestration: phases, cycles, resume)
#  10. sampling entrypoint
#
# SPATIAL-DC CONDITIONING (this version): the per-volume DC latent can be a
# scalar (global porosity) OR a smooth spatial field (local porosity control).
# Training draws a per-batch mode from a mixture {none, scalar, spatial}
# (ScriptArguments.spatial_dc + mix_* weights). spatial_dc=False reproduces the
# scalar-only behaviour exactly. See sample_prior_mixture and the local anchor
# in generator_train_step.
# ---------------------------------------------------------------------
#
# What the defaults train (30 Oct 2026):
#   - Generator: 8-step Euler unroll from x0 = eps + c (prior mixture none /
#     scalar / spatial), full backprop; loss = terminal adversarial loss on 12
#     slices per volume (4 per plane, critic time fixed at t = 1)
#     + lambda_smooth * velocity smoothness + lambda_dc_anchor * DC anchor
#     (projection form). Intermediate adversarial, feature matching,
#     binarisation and porosity losses exist but are off (weights 0).
#   - Critic: plane- and time-conditioned 2D discriminator, spectral norm,
#     gan_loss "nonsat" (independent logistic) or "rpgan" (relativistic
#     pairing), lazy R1 on reals and R2 on fakes every r1_every steps, scaled
#     by r1_every. TTUR with the generator faster than the critic.
#   - Cycle: adv_epochs adversarial then reflow_epochs ReFlow per cycle. ReFlow
#     buffer endpoints from the EMA teacher with the training integrator,
#     re-paired within each prior mode by minimum-cost assignment, regression
#     on straight paths, student initialised from the teacher.
#   - Sampling at eval: training Euler rollout and midpoint ODE
#     (sampler_ode_steps), every eval_every epochs.
# =====================================================================

from __future__ import annotations

import copy
import json
import math
import os
import time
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
from scipy.optimize import linear_sum_assignment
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
from flow_matching.models.backbones import (
    BACKBONES, apply_unet_fast_from_args, build_flow_from_args, describe_global_ops, write_backbone_json,
)
from flow_matching.models.unet import load_base_into_cond_model
from flow_matching.cond_training import (
    CondVolumeCache,
    check_train_eval_disjoint,
    generate_cond_reflow_buffer,
    loss_continuation_band,
    loss_given_clamped_mse,
    reflow_cond_regression_epoch,
    sample_cond_batch,
    sample_slices_mask_aware,
)
from flow_matching.solver import ModelWrapper, ODESolver
from flow_matching.training_utils import (
    assign_pairs, dc_anchor_legacy, dc_anchor_projection, lr_schedule_epochs, reflow_t_sample,
)
from flow_matching.utils import model_size_summary, set_seed
from flow_matching.discriminator import (
    ConditionalDiscriminator2D,
    discriminator_loss_nonsat,
    generator_loss_nonsat,
    discriminator_loss_relativistic,
    generator_loss_relativistic,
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
    data_root: str = "/export/home/aaouf/workspace/images/carbonate_dataset"
    synthetic_length: int = 5000
    crop_size: int | None = 64
    num_workers: int = 4
    batch_size: int = 6
    n_epochs: int = 90
    seed: int = 42
    output_dir: str = "outputs"
    horizontal_flip: bool = True
    image_size: int | None = None
    exp: str = "paper_5_carbonate"

    # Pseudo-3D dataset
    volume_size: int = 64
    k_slices: int = 30
    min_gap: int = 2
    choose_orientation: str = "random"

    # Unroll policy
    train_policy: str = "fm_unrolled"
    unroll_steps: int = 8
    unroll_dt: float = 0.125
    loss_frac: float = 0.0           # A1: 0.0 = terminal-only (no intermediate loss states)
    # A1 experiment: full backprop through the entire unroll (no detachment).
    # detach_every=0 disables all mid-rollout detachment so the gradient of the
    # sampled-rollout loss is unbiased and reaches every step's velocity.
    # Training integrator is Euler (single UNet forward per step) to fit the
    # full graph in memory; inference still uses midpoint-64.
    detach_every: int = 0

    # Optimizer LR — TTUR *flipped* relative to the old script
    learning_rate: float = 1.5e-4    # generator
    disc_learning_rate: float = 2.5e-5 # discriminator

    # Adversarial / regularization
    # gan_loss: "nonsat" = independent logistic losses (what every run up to Oct 2026
    # trained with); "rpgan" = relativistic pairing (R3GAN), reals paired to fakes by plane.
    gan_loss: str = "nonsat"
    # R1 (reals) and R2 (fakes) are computed every r1_every steps (lazy). With
    # r_lazy_scale the penalty is multiplied by r1_every, so r1_gamma / r2_gamma are
    # the true per-step strengths (StyleGAN2 convention). Runs before 30 Oct 2026
    # used gamma 5 WITHOUT the scaling, i.e. an effective 5 / 4 = 1.25: the defaults
    # below reproduce that strength with honest numbers.
    r1_gamma: float = 1.25
    r2_gamma: float = 1.25
    r1_every: int = 4
    r_lazy_scale: bool = True
    n_critic: int = 1

    # Adversarial weights
    lambda_adv_terminal: float = 1.0 # clean terminal GAN loss
    lambda_adv_inter: float = 0.0    # A1: terminal-only, no intermediate adversarial loss
    lambda_fm: float = 0.0           # (was 2.0) per-sample, clean
    lambda_bin: float = 0.0          # terminal binarization prior, set 0 for grayscale
    lambda_por: float = 0.0          # porosity / mean-intensity matching
    use_fm: bool = False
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

    # ---- U-Net memory & speed optimisations (Part A; all default off = exact legacy) ----
    # Run-time choices only: never re-applied from a checkpoint when it is loaded later.
    # (The bf16 output-conv option is inference-only: see generation/sample_cond.py.)
    unet_fast: bool = False               # master switch for the flags below (not compile)
    unet_gn_bf16: bool = False            # GroupNorm in bf16 (autocast off inside call)
    unet_sdpa: bool = False               # F.scaled_dot_product_attention (no [T,T] matrix)
    unet_inplace_silu: bool = False       # inplace SiLU after norm + eager skip before out_layers
    unet_nonreentrant_ckpt: bool = False  # torch.utils.checkpoint(..., use_reentrant=False)
    unet_window_attn: int = -1            # -1 default (8 under --unet-fast, else global); 0 global; >0 w^3 windows
    unet_compile: bool = False            # optional torch.compile(mode="default")

    # ---- Backbone study (flow_matching/models/backbones.py) ----
    # unet_base: the U-Net above, unchanged (arm A). unet_local: A with per-voxel
    # channel norm, no bottleneck attention, padding mode below (arm B).
    # convnext_v2: ConvNeXt V2 U-Net (arm C). Discriminator, losses, unroll,
    # reflow and sampler are identical for every backbone.
    backbone: str = "unet_base"
    bb_norm: str = "layer"             # unet_local: layer | rms | group
    bb_bottleneck_attn: bool = False   # unet_local: keep the global middle-block attention
    bb_padding_mode: str = "zeros"     # unet_local, convnext_v2: zeros | replicate | reflect | circular
    cnx_width: int = 48
    cnx_channel_mult: str = "1,2,4,8"  # comma-separated (strings parse the same in every HfArgumentParser version)
    cnx_depths: str = "3,3,9,3"        # ConvNeXt blocks per encoder level (ConvNeXt-T ratio)
    cnx_dec_depths: str = ""           # per decoder level; "" = same as cnx_depths
    cnx_mid_depth: int = 2
    cnx_kernel_size: int = 7
    cnx_mlp_ratio: int = 4
    cnx_grn: bool = True               # False = ConvNeXt V1-style block
    cnx_dw_impl: str = "auto"          # depthwise conv: "fft" (same maths, cuFFT; 7.6x faster at 7^3 on the
                                       # A100), "conv" (nn.Conv3d), "auto" = fft for kernels >= 5
    cnx_channels_last: bool = False    # Conv3d path only: channels-last -> cuDNN (slower with cuDNN 8.9.2)
    cudnn_benchmark: bool = False      # torch.backends.cudnn.benchmark (fixed input sizes -> faster kernels)
    log_train_cost: bool = True        # per-epoch seconds and peak GPU memory -> train_cost.jsonl

    # AMP
    use_amp: bool = True

    # EMA
    ema_decay: float = 0.999
    ema_start_step: int = 500

    # Grad clip
    grad_clip_G: float = 5.0
    grad_clip_D: float = 5.0

    # LR schedule (steps only in adversarial epochs)
    warmup_epochs: int = 5
    lr_schedule: str = "cosine"
    lr_schedule_epochs: int = 0       # cosine length in adversarial epochs; 0 = all adversarial epochs
                                      # of the plan (num_cycles * adv_epochs with the reflow cycle).
                                      # Runs before 30 Oct 2026 used n_epochs (90), so the LR ended at ~45%.

    # Resume / cadence
    resume: bool = True
    eval_every: int = 5               # figures + descriptors (midpoint sampling, PoreSpy); no effect on training
    save_every: int = 5
    grad_log_every: int = 0

    # Flow trajectory diagnostics (laminar vs turbulent)
    flow_log_every: int = 200
    flow_diag_seeds: int = 4
    flow_diag_spectrum_low_k: int = 8
    flow_diag_spectrum_high_k: int = 16

    # ---- Trajectory regularizers (adversarial phase). ----
    lambda_smooth: float = 0.4       # B2, ON: velocity smoothness, mean_k ||v_{k+1} - v_k||^2 over the unroll
    lambda_straight: float = 0.0     # B1, off: mean_k ||v_k - (z_T - z_0).detach()||^2

    # ---- Per-voxel monotonicity sina plot (once per epoch) ----
    pv_n_volumes: int = 2
    pv_n_voxels: int = 3000

    # ---- Reflow cycle ----
    use_reflow_cycle: bool = False   # master switch for the alternating schedule
    adv_epochs: int = 10
    reflow_epochs: int = 10
    reflow_buffer_refresh_epochs: int = 5
    num_cycles: int = 3
    reflow_buffer_size: int = 1024
    reflow_lr: float = 1.5e-4
    reflow_batch_size: int = 6
    reflow_t_eps: float = 1e-4
    reflow_save_every: int = 2
    # Teacher endpoints for the buffer: "unroll" = the training integrator (Euler,
    # unroll_steps x unroll_dt), whose outputs are what the critic trained; "ode" =
    # midpoint with sampler_ode_steps (64 -> 128 calls; the behaviour before 30 Oct 2026).
    reflow_teacher: str = "unroll"
    reflow_gen_batch: int = 16        # batch for generating the buffer (inference only)
    reflow_gen_amp: bool = True       # bf16 autocast for generating the buffer
    reflow_ema_decay: float = 0.99    # EMA decay during reflow blocks (0.999 left the EMA ~66% pre-block)
    reflow_init_from_ema: bool = True # the student starts from the teacher (the EMA), as in rectified flow
    reflow_warmup_steps: int = 50     # linear LR warmup of the fresh reflow optimizer, per block
    reflow_t_grid_frac: float = 0.5   # share of regression t drawn from the sampler's query times (k * unroll_dt)
    # ReFlow source--endpoint reassignment (thesis/paper coupling).
    # After each EMA buffer refresh, solve
    #   pi* = argmin_pi sum_i ||x0_i - x1_{pi(i)}||_2^2
    # over the complete buffer, then regress on (x0_i, x1_{pi*(i)}).
    reflow_reassign_pairs: bool = True
    reflow_reassign_within_mode: bool = True  # only re-pair within one prior mode (none / scalar / spatial)
    reflow_assignment_device: str = "auto"   # auto | cpu | cuda | cuda:0 ...
    reflow_assignment_batch: int = 8          # distance-computation block size

    # Sampling at eval
    sampler_ode_method: str = "midpoint"
    sampler_ode_steps: int = 64

    # Real sampling for structural descriptors
    eval_num_real_samples: int = 64
    eval_num_fake_volumes: int = 8
    eval_bin_threshold: float = 0.0
    eval_descriptors: bool = True

    # ---- DC-latent prior decomposition (cross-volume diversity fix) ----
    # The iid N(0,1) prior over D*H*W voxels has per-volume spatial-mean std
    # ~1/sqrt(N) (~0.002 at 64^3), ~25x below the data's cross-volume porosity
    # spread. The generator faithfully transports this near-constant DC level,
    # so every sample collapses to the same global porosity. We fix the PRIOR,
    # not the generator: x0 = eps + c*1, eps~N(0,I) zero-mean texture, c~N(0,sigma_c^2)
    # a per-volume global DC scalar. sigma_dc=0.0 reproduces the old iid prior
    # exactly (clean A/B switch).
    sigma_dc: float = 0.14            # std of the per-volume DC latent c. 0 = disabled.

    # ---- Cross-volume diversity loss (adversarial phase only) ----
    # Matches the batch spread of the per-volume global mean to sigma_target.
    # Measured on the TRUE 3D volume mean of z_terminal (NOT on slices: the
    # single DC DOF locks slice-mean and volume-mean together, so slice
    # manipulation cannot game it). Measured in raw output space (monotone in
    # porosity), NOT through a threshold (the binary fraction is threshold-
    # amplified -- see illite sweep -- and gives a misleading gradient).
    lambda_div: float = 0.0          # weight on (std_batch[mean(z_term)] - sigma_target)^2. 0 = disabled.
    sigma_target: float = 0.0936     # target cross-volume std of per-volume mean (RAW output space).
                                     # Estimate from 2D via the dispersion-variance integral, or set
                                     # from GT for a calibration run. For savonnier GT this was ~0.0466.
    lambda_dc_anchor: float = 0.15   # ties per-volume mean(z_term) to the injected c so the optimizer
                                     # cannot ignore the latent (latent-collapse guard). 0 = disabled.
                                     # Recommend a small value (e.g. 0.1) whenever sigma_dc>0.
    div_warmup_steps: int = 500      # ramp lambda_div/lambda_dc_anchor linearly over this many steps.

    # ---- Spatial DC conditioning (mixture prior over {none, scalar, spatial}) ----
    # When spatial_dc=False, training uses the scalar global-DC prior only (the
    # cross-volume diversity fix) -- unchanged behaviour. When True, each batch
    # draws a prior mode from the mixture weights below:
    #   none    -> plain iid eps (keeps unconditional generation sharp)
    #   scalar  -> per-volume constant offset (global porosity diversity)
    #   spatial -> per-volume smooth random field (teaches LOCAL DC control)
    # The model thus learns conditional + unconditional generation together.
    spatial_dc: bool = True
    mix_none: float = 0.4           # mixture weight: plain iid
    mix_scalar: float = 0.3         # mixture weight: scalar global offset
    mix_spatial: float = 0.3        # mixture weight: spatial random field
    spatial_corr_len_min: float = 4.0   # min Gaussian-blur sigma (voxels) for spatial c
    spatial_corr_len_max: float = 10.0  # max; per-batch uniform in [min,max] so the
                                        # model sees DC structure at many scales
    dc_anchor_pool: int = 4          # avg-pool kernel for the LOCAL anchor when
                                     # spatial_dc=True (~ the conditioning eval scale).
                                     # 1 or spatial_dc=False -> global-mean anchor.
    # "projection": penalise only the part of the output that follows c (between and
    # within volumes), so texture and natural porosity spread are free. "legacy": the
    # anchor before 30 Oct 2026, which also pushed every 4^3 block towards the c field
    # (towards a uniform output in "none" batches).
    dc_anchor_mode: str = "projection"
    dc_anchor_target: float = 1.0    # output response per unit c (raw output units)

    # ---- Conditional architecture & fine-tune (Parts B & C; all default off) ----
    cond: bool = False                 # enable multi-scale gated voxel conditioning in UNet
    cond_spade: bool = False           # reserve: SPADE-style scale/shift at the 9 injection points
    disc_join_channel: bool = False    # reserve: join-marking input channel for the critic
    cond_finetune: bool = False        # master flag for Part C conditional fine-tuning
    init_ckpt: str | None = None       # base checkpoint to initialise generator, EMA, critic
    init_disc_ckpt: str | None = None  # optional full ckpt for critic weights when init_ckpt is weights-only
    run_tag: str = ""                  # subfolder under output_dir so base runs are never overwritten
    cond_cache: str | None = None      # directory built by tools/build_cond_cache.py
    cond_uncond_per_batch: int = 2     # stratified unconditioned samples per batch (2 of 6)
    cond_p_plane: float = 0.30         # real 2D training plane (priority)
    cond_p_slab: float = 0.30          # slab (8..40 slices)
    cond_p_lshape: float = 0.25        # L region (two orthogonal slabs, 12..24)
    cond_p_corner: float = 0.15        # corner (three orthogonal slabs, 12..24)
    cond_curriculum_epochs: int = 1    # first N epochs: real planes + slabs only
    cond_binarize_prob: float = 0.85   # probability cached given voxels are binarised (sign)
    cond_c_prior_prob: float = 0.20    # probability conditioned sample draws c from prior (else 0)
    cond_c_from_known: bool = False    # reserve (off): shrunk c from given voxels' porosity
    lambda_given: float = 0.3          # weight on clamped MSE on given voxels (before paste-back)
    lambda_vel_tie: float = 1.0        # weight on velocity tie to frozen base on uncond samples
    cond_cont_band: bool = True        # continuation band target from frozen base on ~50% of slab/L/corner
    lambda_cont_band: float = 0.1      # weight on continuation band loss (within 8 voxels past join)
    cond_cont_radius: int = 8          # radius in voxels for continuation band
    cond_cont_prob: float = 0.50       # fraction of slab/L/corner samples using continuation band
    cond_base_lr_mult: float = 0.25    # base UNet LR = learning_rate * cond_base_lr_mult
    cond_ema_decay: float = 0.995      # EMA decay during conditional fine-tune
    cond_warmup_steps: int = 100       # short linear LR warmup in steps for fine-tune
    cond_reflow: bool = False          # code-ready conditional reflow mode (fp16 buffer, uncond-only reassign)
    cond_reflow_teacher: str = "unroll"  # "unroll" (8 Euler steps) | "midpoint8"
    log_every: int = 50                # console log cadence during conditional fine-tune
    bench_every: int = 2               # micro-benchmark cadence (epochs) during conditional fine-tune
    cond_stop_sv_points: float = 0.05  # early stop if uncond S_V moves > this (fraction of real S_V) from its step-0 value
    cond_stop_min_gain: float = 0.70   # early stop if uncond gain falls below this
    eval_sources: str | None = None    # path to real source.npy for micro-benchmark (eval only)
    eval_gt64: str | None = None       # path to CSF_GT64 folder for micro-benchmark (eval only)
    disable_comet: bool = False        # offline/smoke test switch to disable Comet logging

# =====================================================================
# Checkpoint helpers
# =====================================================================
def _find_resume_checkpoint(output_dir: Path) -> Path | None:
    epoch_ckpts = sorted(output_dir.glob("ckpt_epoch_*.pth"))
    if epoch_ckpts:
        return epoch_ckpts[-1]
    last = output_dir / "ckpt.pth"
    return last if last.exists() else None


def _capture_rng_state(device: torch.device) -> dict:
    import random as _py_random
    state = {
        "python": _py_random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if device.type == "cuda":
        state["torch_cuda"] = torch.cuda.get_rng_state(device)
    return state


def _restore_rng_state(state: dict | None, device: torch.device) -> None:
    if not state:
        return
    import random as _py_random
    try:
        if "python" in state:
            _py_random.setstate(state["python"])
        if "numpy" in state:
            np.random.set_state(state["numpy"])
        if "torch_cpu" in state:
            torch.set_rng_state(state["torch_cpu"].cpu())
        if device.type == "cuda" and "torch_cuda" in state:
            torch.cuda.set_rng_state(state["torch_cuda"].cpu(), device)
    except Exception as e:
        print(f"WARNING: RNG state restore skipped ({e})")


def _load_disc_state(disc: torch.nn.Module, disc_sd: dict, verbose: bool = True) -> None:
    allowed = disc.join_parameter_names() if hasattr(disc, "join_parameter_names") else set()
    missing, unexpected = disc.load_state_dict(disc_sd, strict=False)
    if unexpected:
        raise RuntimeError(f"Unexpected critic keys: {unexpected[:8]}")
    bad = [k for k in missing if k not in allowed]
    if bad:
        raise RuntimeError(f"Missing critic keys: {bad[:8]}")
    if verbose and missing:
        print(f"[cond] Loaded base critic; zero-init join channel keys: {missing}")


def _load_checkpoint_maybe(
    ckpt_path: Path,
    model: torch.nn.Module,
    device: torch.device,
    optimizer_G: torch.optim.Optimizer | None = None,
    disc: torch.nn.Module | None = None,
    optimizer_D: torch.optim.Optimizer | None = None,
    flow_ema: torch.nn.Module | None = None,
    scaler_G: GradScaler | None = None,
    scaler_D: GradScaler | None = None,
    scheduler_G=None,
    scheduler_D=None,
    restore_rng: bool = False,
    load_info: dict | None = None,
) -> tuple[int, int]:
    """Load a checkpoint into model/EMA/critic/optimizers. Every part that fails to load is
    reported with a WARNING (a resume must never degrade silently). ``load_info`` (if given)
    receives which optional states were restored, e.g. ``load_info["scheduler_restored"]``."""
    info = load_info if load_info is not None else {}
    obj = torch.load(ckpt_path, map_location=device, weights_only=False)
    if isinstance(obj, dict) and ("model_state_dict" in obj or "state_dict" in obj):
        sd = obj.get("model_state_dict", obj.get("state_dict"))
        load_base_into_cond_model(model, sd, verbose=True)
        if disc is not None and "disc_state_dict" in obj:
            _load_disc_state(disc, obj["disc_state_dict"], verbose=True)
        if flow_ema is not None:
            ema_sd = obj.get("ema_state_dict", sd)
            try:
                load_base_into_cond_model(flow_ema, ema_sd, verbose=False)
            except Exception as e:
                print(f"WARNING: EMA state load failed ({e}); EMA re-initialised from model weights")
                load_base_into_cond_model(flow_ema, sd, verbose=False)

        def _load_opt(name, target, key):
            if target is None:
                return
            if key not in obj:
                print(f"WARNING: {name} state not in checkpoint; it starts fresh")
                info[f"{name}_restored"] = False
                return
            try:
                target.load_state_dict(obj[key])
                info[f"{name}_restored"] = True
            except Exception as e:
                print(f"WARNING: {name} state load failed ({e}); it starts fresh")
                info[f"{name}_restored"] = False

        _load_opt("optimizer_G", optimizer_G,
                  "optimizer_G_state_dict" if "optimizer_G_state_dict" in obj else "optimizer_state_dict")
        _load_opt("optimizer_D", optimizer_D, "optimizer_D_state_dict")
        _load_opt("scaler_G", scaler_G, "scaler_G_state_dict")
        _load_opt("scaler_D", scaler_D, "scaler_D_state_dict")
        _load_opt("scheduler_G", scheduler_G, "scheduler_G_state_dict")
        _load_opt("scheduler_D", scheduler_D, "scheduler_D_state_dict")
        info["scheduler_restored"] = bool(info.get("scheduler_G_restored", False))
        if restore_rng:
            if "rng_state" in obj:
                _restore_rng_state(obj["rng_state"], device)
            else:
                print("WARNING: rng_state not in checkpoint; RNG streams not restored")
        return int(obj.get("epoch", 0)), int(obj.get("global_step", 0))
    load_base_into_cond_model(model, obj, verbose=True)
    if flow_ema is not None:
        load_base_into_cond_model(flow_ema, obj, verbose=False)
    return 0, 0


# =====================================================================
# EMA
# =====================================================================
def _unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    """Return the underlying module if wrapped by torch.compile."""
    return getattr(model, "_orig_mod", model)


def _normalize_cli_argv(argv: list[str]) -> list[str]:
    """Allow both --foo-bar and --foo_bar with HfArgumentParser.

    Only the dashes inside the option name change; the leading ``--`` and any
    ``=value`` part are kept as they are.
    """
    out = []
    for tok in argv:
        if tok.startswith("--") and len(tok) > 2:
            k, sep, v = tok.partition("=")
            out.append("--" + k[2:].replace("-", "_") + sep + v)
        else:
            out.append(tok)
    return out


@torch.no_grad()
def update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float):
    src = _unwrap_model(model)
    dst = _unwrap_model(ema_model)
    for p_ema, p in zip(dst.parameters(), src.parameters()):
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
    # loss_frac <= 0 means "keep NO intermediate states" (terminal-only / A1).
    # Previously this used max(1, ...) which forced at least one intermediate
    # state even at loss_frac=0, so terminal-only was impossible without also
    # zeroing lambda_adv_inter. Now loss_frac=0 truly disables the branch.
    if loss_frac <= 0.0:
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
# DC-latent prior: x0 = eps + c*1  (cross-volume diversity fix)
# =====================================================================
def _gaussian_blur_3d(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable 3D Gaussian blur on [B,1,D,H,W]. Used to make smooth random
    DC fields. sigma in voxels; kernel truncated at 3 sigma."""
    if sigma <= 0:
        return x
    radius = max(1, int(round(3.0 * sigma)))
    coords = torch.arange(-radius, radius + 1, device=x.device, dtype=torch.float32)
    k1d = torch.exp(-(coords ** 2) / (2 * sigma * sigma))
    k1d = k1d / k1d.sum()
    out = x
    for axis in (2, 3, 4):
        shape = [1, 1, 1, 1, 1]
        shape[axis] = k1d.numel()
        kernel = k1d.view(shape)
        pad = [0, 0, 0, 0, 0, 0]
        pad[(4 - axis) * 2] = radius
        pad[(4 - axis) * 2 + 1] = radius
        out = torch.nn.functional.pad(out, pad, mode="replicate")
        out = torch.nn.functional.conv3d(out, kernel)
    return out


def _make_spatial_c(batch_size, input_shape, device, sigma_dc, corr_len, generator=None):
    """Per-volume smooth random low-frequency DC field, std normalized to
    sigma_dc per volume. Shape [B,1,D,H,W]."""
    raw = torch.randn((batch_size, *input_shape), device=device,
                      dtype=torch.float32, generator=generator)
    c = _gaussian_blur_3d(raw, corr_len)
    std = c.reshape(batch_size, -1).std(dim=1).clamp_min(1e-8)
    c = c / std.view(batch_size, *([1] * len(input_shape)))
    return c * sigma_dc


def sample_prior_dc(
    batch_size: int,
    input_shape: tuple[int, int, int, int],
    device: torch.device,
    sigma_dc: float,
    generator: torch.Generator | None = None,
    *,
    mode: str = "scalar",
    corr_len: float = 8.0,
):
    """Draw the decomposed prior x0 = eps + c, returning (x0, c_field).

    c_field is ALWAYS shaped [B,1,D,H,W] (a scalar offset is just a constant
    field), so downstream anchor/diagnostics handle every mode uniformly.

    mode:
      "none"    -> c = 0           (plain iid prior; exact baseline)
      "scalar"  -> c = per-volume constant ~ N(0, sigma_dc^2)  (global DC fix)
      "spatial" -> c = per-volume smooth random field, std sigma_dc, length
                   scale corr_len  (local DC control)

    sigma_dc <= 0 forces mode "none" regardless, so it remains a clean A/B off.
    """
    eps = torch.randn((batch_size, *input_shape), device=device,
                      dtype=torch.float32, generator=generator)
    if sigma_dc <= 0.0 or mode == "none":
        c_field = torch.zeros((batch_size, *input_shape), device=device, dtype=torch.float32)
        return eps, c_field
    if mode == "spatial":
        c_field = _make_spatial_c(batch_size, input_shape, device, sigma_dc, corr_len, generator)
    else:  # scalar
        c = torch.randn(batch_size, device=device, dtype=torch.float32, generator=generator) * sigma_dc
        c_field = c.view(batch_size, *([1] * len(input_shape))).expand(batch_size, *input_shape).contiguous()
    return eps + c_field, c_field


def sample_prior_mixture(
    batch_size: int,
    input_shape: tuple[int, int, int, int],
    device: torch.device,
    args,
    generator: torch.Generator | None = None,
):
    """Draw a per-BATCH mode from the mixture {none, scalar, spatial} with
    weights (args.mix_none, args.mix_scalar, args.mix_spatial), and a random
    correlation length in [spatial_corr_len_min, spatial_corr_len_max] for the
    spatial case. Returns (x0, c_field, mode_str).

    When args.spatial_dc is False, always uses "scalar" (i.e. the existing
    behaviour) so this is a no-op unless the mixture is switched on.
    """
    if not getattr(args, "spatial_dc", False):
        x0, c_field = sample_prior_dc(batch_size, input_shape, device, args.sigma_dc,
                                      generator, mode="scalar")
        return x0, c_field, "scalar"
    weights = torch.tensor([args.mix_none, args.mix_scalar, args.mix_spatial], dtype=torch.float32)
    weights = weights / weights.sum().clamp_min(1e-8)
    modes = ["none", "scalar", "spatial"]
    idx = int(torch.multinomial(weights, 1, generator=generator).item()) if generator is not None \
        else int(torch.multinomial(weights, 1).item())
    mode = modes[idx]
    corr_len = float(torch.empty(1).uniform_(args.spatial_corr_len_min,
                                             args.spatial_corr_len_max).item())
    x0, c_field = sample_prior_dc(batch_size, input_shape, device, args.sigma_dc,
                                  generator, mode=mode, corr_len=corr_len)
    return x0, c_field, mode

# =====================================================================
# Unrolled policy — FIXED time labels, always-kept terminal state
# =====================================================================
def policy_generate_unrolled_cond(
    args,
    flow: torch.nn.Module,
    batch: dict,
    device: torch.device,
    base_teacher: torch.nn.Module | None = None,
):
    """Unrolled Euler rollout for conditional fine-tune (Part C).

    Calls ``encode_cond(x_known, cond_mask, cond_present)`` ONCE per rollout,
    and computes velocity-tie loss on unconditioned samples against the frozen base checkpoint.
    """
    raw_flow = _unwrap_model(flow)
    x0 = batch["x0"]
    B = x0.size(0)
    n_uncond = int(batch["n_uncond"])
    cond_feats = raw_flow.encode_cond(
        batch["x_known"], batch["cond_mask"], cond_present=batch["cond_present"]
    )

    z_cur = x0
    step_velocities: list[torch.Tensor] = []
    vel_tie_terms: list[torch.Tensor] = []
    want_vel_tie = (base_teacher is not None and float(getattr(args, "lambda_vel_tie", 0.0)) > 0.0 and n_uncond > 0)

    for k in range(args.unroll_steps):
        t_pre = torch.full((B,), k * args.unroll_dt, device=device, dtype=torch.float32)
        if args.detach_every and (k > 0) and (k % args.detach_every == 0):
            z_cur = z_cur.detach()
        v = flow(t=t_pre, x=z_cur, y=None, cond_feats=cond_feats)
        step_velocities.append(v)
        if want_vel_tie:
            with torch.no_grad():
                v_base = base_teacher(t=t_pre[:n_uncond], x=z_cur[:n_uncond].detach(), y=None)
            vel_tie_terms.append((v[:n_uncond].float() - v_base.float()).pow(2).mean())
        z_cur = z_cur + args.unroll_dt * v

    loss_vel_tie = (
        sum(vel_tie_terms) / len(vel_tie_terms)
        if vel_tie_terms else z_cur.new_zeros((), dtype=torch.float32)
    )
    return z_cur, step_velocities, loss_vel_tie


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
      step_velocities: list of per-step velocities (for B1/B2)
      z_init:       [B,C,D,H,W]   the sampled source x0 (= eps + c*1)
      c_dc:         [B]           the per-volume DC latent that was injected
                                  (zeros when sigma_dc<=0)
    """
    # DC-latent prior: x0 = eps + c. Mixture over {none,scalar,spatial} when
    # args.spatial_dc is on; otherwise the scalar global-DC fix.
    z_cur, c_field, prior_mode = sample_prior_mixture(batch_size, input_shape, device, args)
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
    step_velocities: list[torch.Tensor] = []
    z_init = z_cur  # state at t=0 (sampled noise, now DC-decomposed)

    z_terminal = None
    for k in range(args.unroll_steps):
        t_pre = torch.full((batch_size,), k * args.unroll_dt, device=device, dtype=torch.float32)

        if args.detach_every and (k > 0) and (k % args.detach_every == 0):
            z_cur = z_cur.detach()

        v = flow(t=t_pre, x=z_cur, y=None)
        step_velocities.append(v)
        z_cur = z_cur + args.unroll_dt * v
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

    return z_terminal, inter_vols, inter_t, step_velocities, z_init, c_field, prior_mode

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
# =====================================================================
# 6. TRAIN STEPS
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
    real_clean_join_masks: torch.Tensor | None = None,
    fake_terminal_join_masks: torch.Tensor | None = None,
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

    rpgan = getattr(args, "gan_loss", "nonsat") == "rpgan"
    if rpgan:
        # Relativistic pairing compares a real and a fake slice of the SAME plane,
        # since the critic is conditioned on the plane.
        real_clean_slices, real_clean_pids, _ = _pair_reals_to_plane(
            real_clean_slices, real_clean_pids, fake_terminal_pids)
        t_terminal_real = torch.ones(real_clean_slices.size(0), device=device, dtype=torch.float32)

    with autocast(
        device_type=device.type,
        dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        enabled=(args.use_amp and device.type == "cuda"),
    ):
        # ---- Terminal (clean) ----
        real_term_scores = disc(real_clean_slices, timesteps=t_terminal_real, plane_ids=real_clean_pids,
                                join_mask=real_clean_join_masks)
        fake_term_scores = disc(
            fake_terminal_slices.detach(),
            timesteps=t_terminal,
            plane_ids=fake_terminal_pids.detach(),
            join_mask=fake_terminal_join_masks.detach() if fake_terminal_join_masks is not None else None,
        )
        if rpgan:
            d_loss_terminal = discriminator_loss_relativistic(real_term_scores, fake_term_scores)
        else:
            d_loss_terminal = discriminator_loss_nonsat(real_term_scores, fake_term_scores)

        # ---- Intermediate (noisy) ----
        if has_inter:
            real_inter_scores = disc(real_corr_slices, timesteps=real_corr_t, plane_ids=real_corr_pids)
            fake_inter_scores = disc(
                fake_inter_slices.detach(),
                timesteps=fake_inter_t.detach(),
                plane_ids=fake_inter_pids.detach(),
            )
            # rpgan pairs by index here: the corrupted reals share each fake's time t.
            d_loss_inter = (discriminator_loss_relativistic if rpgan else discriminator_loss_nonsat)(
                real_inter_scores, fake_inter_scores)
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

    # Lazy regularisation: applied every r1_every steps, so scale it by r1_every
    # (r_lazy_scale) to keep r1_gamma / r2_gamma the true per-step strengths.
    lazy = float(args.r1_every) if (getattr(args, "r_lazy_scale", False) and args.r1_every > 0) else 1.0
    loss_D_total = d_loss.float() + lazy * (0.5 * args.r1_gamma * r1.float() + 0.5 * args.r2_gamma * r2.float())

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
def _radial_power_spectrum(
    img2d: torch.Tensor,
    low_k: int,
    high_k: int,
) -> tuple[float, float]:
    """
    Compute the average power in two radial bands of a 2D image's FFT.

    Returns (low_band_mean, high_band_mean).
    low_band  = mean power for radii in [0, low_k)
    high_band = mean power for radii in [high_k, H/2)
    """
    img = img2d.detach().float()
    if img.dim() == 3:
        img = img.mean(dim=0)  # collapse channel
    H, W = img.shape
    fft = torch.fft.fft2(img)
    fft_shift = torch.fft.fftshift(fft)
    power = (fft_shift.real ** 2 + fft_shift.imag ** 2)

    cy, cx = H // 2, W // 2
    y = torch.arange(H, device=img.device) - cy
    x = torch.arange(W, device=img.device) - cx
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    r = torch.sqrt(yy.float() ** 2 + xx.float() ** 2)

    low_mask = (r < float(low_k))
    high_mask = (r >= float(high_k)) & (r < float(min(H, W) // 2))

    low_band = float(power[low_mask].mean().item()) if low_mask.any() else 0.0
    high_band = float(power[high_mask].mean().item()) if high_mask.any() else 0.0
    return low_band, high_band


@torch.no_grad()
def _wasserstein1_pixel_hist(
    img_a: torch.Tensor,
    img_b: torch.Tensor,
    nbins: int = 50,
    vmin: float = -1.0,
    vmax: float = 1.0,
) -> float:
    """1D Wasserstein distance between pixel intensity histograms."""
    a = img_a.detach().float().reshape(-1).cpu().numpy()
    b = img_b.detach().float().reshape(-1).cpu().numpy()
    import numpy as np
    edges = np.linspace(vmin, vmax, nbins + 1)
    pa, _ = np.histogram(a, bins=edges, density=True)
    pb, _ = np.histogram(b, bins=edges, density=True)
    pa = pa / (pa.sum() + 1e-12)
    pb = pb / (pb.sum() + 1e-12)
    Fa = np.cumsum(pa)
    Fb = np.cumsum(pb)
    dx = (vmax - vmin) / nbins
    return float(np.sum(np.abs(Fa - Fb)) * dx)


@torch.no_grad()
def _compute_trajectory_diagnostics(
    args,
    flow: torch.nn.Module,
    input_shape: tuple,
    device: torch.device,
    real_sample_for_w1: torch.Tensor | None = None,
) -> dict[str, float]:
    """
    Run a no-grad diagnostic rollout and compute a comprehensive set of
    flow-trajectory metrics. Does not touch training state.

    Returns a flat dict of metric_name -> float. The caller decides where
    to log them (e.g. with prefix "flow/" added by Comet).

    Metrics (all logged at args.flow_log_every cadence):

      TIER 1 — trajectory shape
        flow/vel/step_{k}_norm         per-step ||v_k||
        flow/disp/step_{k}             per-step ||z_{k+1} - z_k||
        flow/vel/peak_to_mean          max(||v_k||) / mean(||v_k||)
        flow/vel/last_to_mean          ||v_last|| / mean(||v_k||)
        flow/vel/std_over_mean         std / mean of velocity norms

      TIER 2 — smoothness
        flow/curv/cos_sim_{k}_to_{k+1} cos(v_k, v_{k+1}) batch-averaged
        flow/curv/mean_cos_sim         average of the above
        flow/curv/min_cos_sim          worst step-to-step direction change
        flow/traj/straightness         ||z_T - z_0|| / total path length

      TIER 3 — spatial structure
        flow/vel/spatial_pk_step_{k}   L_inf / L_2 of velocity at step k
        flow/traj/voxel_var_top5       95th percentile per-voxel variance across seeds
        flow/traj/voxel_var_median     median per-voxel variance across seeds
        flow/spectrum/low_t_{k}        low-frequency power at step k
        flow/spectrum/high_t_{k}       high-frequency power at step k

      TIER 4 — physics
        flow/path/w1_to_ideal_t_{k}    W1(pixel hist, ideal interpolant) at step k
        flow/action/total              total kinetic-energy action
        flow/action/geodesic_gap       action - straight-line action

    Computational cost: ~5 trajectory rollouts (4 for voxel variance + 1
    primary), no backward, no discriminator. ~30s on A100.
    """
    model_was_training = flow.training
    flow.eval()

    metrics: dict[str, float] = {}
    n_steps = args.unroll_steps
    dt = args.unroll_dt

    # ---- Primary trajectory (single sample, full diagnostics) ----
    z_init_primary = torch.randn((1, *input_shape), device=device, dtype=torch.float32)
    z_cur = z_init_primary.clone()
    z_start = z_cur.clone()

    velocity_norms: list[float] = []
    velocity_vectors_flat: list[torch.Tensor] = []
    state_displacements: list[float] = []
    velocity_spatial_peaks: list[float] = []
    spectrum_low: list[float] = []
    spectrum_high: list[float] = []
    w1_to_ideal: list[float] = []
    states_per_step: list[torch.Tensor] = [z_cur.clone()]

    z_data_anchor: torch.Tensor | None = None
    if real_sample_for_w1 is not None:
        # Use a single real 2D slice as the data anchor for the ideal path
        rs = real_sample_for_w1.detach()
        if rs.dim() == 4:
            rs = rs[0]
        z_data_anchor = rs  # [C, H, W]

    for k in range(n_steps):
        t_pre = torch.full((1,), k * dt, device=device, dtype=torch.float32)
        v1 = flow(t=t_pre, x=z_cur, y=None)
        z_mid = z_cur + 0.5 * dt * v1
        t_mid = t_pre + 0.5 * dt
        v2 = flow(t=t_mid, x=z_mid, y=None)

        # Effective velocity used by midpoint update is v2
        v_flat = v2.detach().reshape(1, -1)
        v_norm = float(v_flat.norm(dim=1).item())
        velocity_norms.append(v_norm)
        velocity_vectors_flat.append(v_flat[0])

        # Spatial concentration: L_inf / L_2 normalized by sqrt(N)
        # Healthy diffuse field: ~1. Localized jet: >> 1.
        v_abs = v2.detach().abs()
        l_inf = float(v_abs.max().item())
        l_2 = float(v2.detach().pow(2).mean().sqrt().item())
        spatial_pk = (l_inf / (l_2 + 1e-12))
        velocity_spatial_peaks.append(spatial_pk)

        z_prev = z_cur
        z_cur = z_cur + dt * v2
        states_per_step.append(z_cur.clone())

        disp = float((z_cur - z_prev).reshape(1, -1).norm(dim=1).item())
        state_displacements.append(disp)

        # Radial power spectrum of central XY slice at this step
        z_show = z_cur[0]  # [C, D, H, W]
        D = z_show.shape[1]
        slice_2d = z_show[:, D // 2, :, :]  # [C, H, W]
        low_p, high_p = _radial_power_spectrum(
            slice_2d, args.flow_diag_spectrum_low_k, args.flow_diag_spectrum_high_k
        )
        spectrum_low.append(low_p)
        spectrum_high.append(high_p)

        # W1 to ideal interpolant at this step
        if z_data_anchor is not None:
            t_post_val = (k + 1) * dt
            noise_flat = z_init_primary[0, :, D // 2, :, :]
            ideal_slice = (1.0 - t_post_val) * noise_flat + t_post_val * z_data_anchor
            w1 = _wasserstein1_pixel_hist(slice_2d, ideal_slice)
            w1_to_ideal.append(w1)

    # Per-step metrics
    for k, vn in enumerate(velocity_norms):
        metrics[f"flow/vel/step_{k}_norm"] = vn
        metrics[f"flow/disp/step_{k}"] = state_displacements[k]
        metrics[f"flow/vel/spatial_pk_step_{k}"] = velocity_spatial_peaks[k]
        metrics[f"flow/spectrum/low_t_{k}"] = spectrum_low[k]
        metrics[f"flow/spectrum/high_t_{k}"] = spectrum_high[k]
        if w1_to_ideal:
            metrics[f"flow/path/w1_to_ideal_t_{k}"] = w1_to_ideal[k]

    # Velocity-norm summary scalars
    vn_t = torch.tensor(velocity_norms)
    mean_vn = float(vn_t.mean().item())
    metrics["flow/vel/peak_to_mean"] = float(vn_t.max().item()) / (mean_vn + 1e-12)
    metrics["flow/vel/last_to_mean"] = velocity_norms[-1] / (mean_vn + 1e-12)
    metrics["flow/vel/std_over_mean"] = float(vn_t.std().item()) / (mean_vn + 1e-12)
    metrics["flow/vel/mean_norm"] = mean_vn

    # Cosine similarity between consecutive velocity directions
    cos_sims: list[float] = []
    for k in range(len(velocity_vectors_flat) - 1):
        v_a = velocity_vectors_flat[k]
        v_b = velocity_vectors_flat[k + 1]
        cs = float(F.cosine_similarity(v_a.unsqueeze(0), v_b.unsqueeze(0)).item())
        metrics[f"flow/curv/cos_sim_{k}_to_{k+1}"] = cs
        cos_sims.append(cs)
    if cos_sims:
        metrics["flow/curv/mean_cos_sim"] = sum(cos_sims) / len(cos_sims)
        metrics["flow/curv/min_cos_sim"] = min(cos_sims)

    # Trajectory straightness
    straight_line = float((z_cur - z_start).reshape(1, -1).norm(dim=1).item())
    path_length = sum(state_displacements)
    metrics["flow/traj/straightness"] = straight_line / (path_length + 1e-12)
    metrics["flow/traj/path_length"] = path_length
    metrics["flow/traj/straight_line"] = straight_line

    # Physical action: sum_k dt * 0.5 * ||v_k||^2
    # Compared against straight-line action = 0.5 * ||z_T - z_0||^2 / T (here T=1)
    action_total = float(sum(0.5 * dt * (vn ** 2) for vn in velocity_norms))
    action_straight = 0.5 * (straight_line ** 2)  # T = 1
    metrics["flow/action/total"] = action_total
    metrics["flow/action/geodesic_gap"] = action_total - action_straight

    # ---- Multi-seed pass for voxel-variance metric ----
    # Spawn args.flow_diag_seeds different starting noises, integrate them,
    # then measure the per-voxel variance of their TERMINAL states.
    n_seeds = max(2, args.flow_diag_seeds)
    terminal_states: list[torch.Tensor] = []
    for s in range(n_seeds):
        z_s = torch.randn((1, *input_shape), device=device, dtype=torch.float32)
        for k in range(n_steps):
            t_pre = torch.full((1,), k * dt, device=device, dtype=torch.float32)
            v1 = flow(t=t_pre, x=z_s, y=None)
            z_mid_s = z_s + 0.5 * dt * v1
            t_mid = t_pre + 0.5 * dt
            v2 = flow(t=t_mid, x=z_mid_s, y=None)
            z_s = z_s + dt * v2
        terminal_states.append(z_s.detach())

    terminals = torch.cat(terminal_states, dim=0)  # [S, C, D, H, W]
    per_voxel_var = terminals.var(dim=0)            # [C, D, H, W]
    flat_var = per_voxel_var.reshape(-1)
    metrics["flow/traj/voxel_var_median"] = float(flat_var.median().item())
    metrics["flow/traj/voxel_var_top5"] = float(
        torch.quantile(flat_var.float(), 0.95).item()
    )
    metrics["flow/traj/voxel_var_mean"] = float(flat_var.mean().item())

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
    step_velocities: list[torch.Tensor] | None = None,
    z_init_traj: torch.Tensor | None = None,
    z_terminal_traj: torch.Tensor | None = None,
    z_terminal_vol: torch.Tensor | None = None,   # [B,C,D,H,W] full terminal volumes (for diversity)
    c_field: torch.Tensor | None = None,          # [B,1,D,H,W] injected DC field (for anchor)
    uncond_count: int | None = None,              # if set, restrict dc_anchor/div to [:uncond_count]
    extra_losses: dict[str, tuple[float, torch.Tensor]] | None = None,
    fake_terminal_join_masks: torch.Tensor | None = None,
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
        fake_scores_term = disc(fake_terminal_slices, timesteps=t_terminal, plane_ids=fake_terminal_pids,
                                join_mask=fake_terminal_join_masks)
        if getattr(args, "gan_loss", "nonsat") == "rpgan":
            if has_inter:
                raise ValueError("gan_loss=rpgan supports the terminal loss only "
                                 "(set lambda_adv_inter=0 and loss_frac=0)")
            paired_real, paired_pids, _ = _pair_reals_to_plane(
                real_clean_slices, real_clean_pids, fake_terminal_pids)
            with torch.no_grad():
                real_scores_term = disc(paired_real, timesteps=t_terminal, plane_ids=paired_pids)
            loss_adv_term = generator_loss_relativistic(real_scores_term.detach(), fake_scores_term)
        else:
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

        # Terminal binarization prior (for data in [-1,1]); set lambda_bin=0 for grayscale.
        if args.lambda_bin > 0.0:
            gap_pos = F.relu(1.0 - fake_terminal_slices).mean()
            gap_neg = F.relu(1.0 + fake_terminal_slices).mean()
            loss_bin = 0.3 * gap_pos + 1.0 * gap_neg
        else:
            loss_bin = torch.zeros((), device=device)

        # Porosity / mean-intensity matching on terminal slices (DATASET-LEVEL mean).
        # NOTE: this matches the *mean*; it intentionally says nothing about the
        # cross-volume *spread*, which is what loss_div below targets. The two are
        # orthogonal moments and both are wanted.
        if args.lambda_por > 0.0:
            real_mean = real_clean_slices.mean()
            fake_mean = fake_terminal_slices.mean()
            loss_por = (real_mean.detach() - fake_mean).abs()
        else:
            loss_por = torch.zeros((), device=device)

        # ==========================================================
        # Cross-volume diversity term (the DC-collapse fix, adv phase only)
        #
        # Measure the batch spread of the per-volume GLOBAL MEAN of the TRUE 3D
        # terminal volume and match it to sigma_target. Rationale:
        #   * volume mean (not slice mean): the single DC DOF locks them
        #     together, so this is not gameable by slice-marginal manipulation.
        #   * raw output space (not thresholded fraction): the binary fraction
        #     is threshold-amplified (see illite sweep) and gives a misleading
        #     gradient; the raw mean is monotone in porosity and well-behaved.
        #   * targets the SPREAD, not the mean: dataset-average porosity is left
        #     to loss_por; this only injects between-volume variance.
        # The anchor ties mean(z_term) to the injected c so the optimizer cannot
        # satisfy the spread by other means while ignoring the latent.
        # ==========================================================
        loss_div = torch.zeros((), device=device)
        loss_dc_anchor = torch.zeros((), device=device)
        batch_spread_val = 0.0
        if z_terminal_vol is not None and (args.lambda_div > 0.0 or args.lambda_dc_anchor > 0.0):
            z_dc = z_terminal_vol[:uncond_count] if uncond_count is not None else z_terminal_vol
            c_dc = c_field[:uncond_count] if (c_field is not None and uncond_count is not None) else c_field
            B = z_dc.size(0)
            # per-volume global mean in raw output space, in fp32 for a stable std
            pv_mean = z_dc.float().reshape(B, -1).mean(dim=1)  # [B]

            if args.lambda_div > 0.0 and B >= 2:
                # unbiased sample std (matches how GT sigma_target is measured)
                batch_spread = pv_mean.std(unbiased=True)
                loss_div = (batch_spread - args.sigma_target).pow(2)
                batch_spread_val = float(batch_spread.item())

            if args.lambda_dc_anchor > 0.0 and c_dc is not None and args.sigma_dc > 0.0 and B > 0:
                # Tie the output's response to the injected c (global and local) to
                # dc_anchor_target. "projection" constrains only the c-driven part of
                # the output; "legacy" also flattened texture (see training_utils).
                pool = int(args.dc_anchor_pool) if getattr(args, "spatial_dc", False) else 1
                if getattr(args, "dc_anchor_mode", "projection") == "legacy":
                    loss_dc_anchor = dc_anchor_legacy(z_dc, c_dc, int(args.dc_anchor_pool),
                                                      bool(getattr(args, "spatial_dc", False)))
                else:
                    loss_dc_anchor = dc_anchor_projection(z_dc, c_dc, pool=pool,
                                                          target_gain=float(args.dc_anchor_target))

        # Linear warmup on the diversity/anchor weights (avoids a spread shock
        # early when the generator is still finding the mean).
        if args.div_warmup_steps > 0:
            div_ramp = min(1.0, float(global_step) / float(args.div_warmup_steps))
        else:
            div_ramp = 1.0
        eff_lambda_div = args.lambda_div * div_ramp
        eff_lambda_anchor = args.lambda_dc_anchor * div_ramp

        # ---- Trajectory regularizers (B1/B2) ----
        loss_smooth = torch.zeros((), device=device)   # B2
        loss_straight = torch.zeros((), device=device)  # B1
        if step_velocities is not None and len(step_velocities) >= 2:
            if args.lambda_smooth > 0.0:
                diffs = [
                    (step_velocities[k + 1] - step_velocities[k]).pow(2).mean()
                    for k in range(len(step_velocities) - 1)
                ]
                loss_smooth = sum(diffs) / len(diffs)
            if args.lambda_straight > 0.0 and z_init_traj is not None and z_terminal_traj is not None:
                target_v = (z_terminal_traj - z_init_traj).detach()
                terms = [(v_k - target_v).pow(2).mean() for v_k in step_velocities]
                loss_straight = sum(terms) / len(terms)

        loss_G = (
            loss_adv
            + args.lambda_fm * loss_fm
            + args.lambda_bin * loss_bin
            + args.lambda_por * loss_por
            + eff_lambda_div * loss_div
            + eff_lambda_anchor * loss_dc_anchor
            + args.lambda_smooth * loss_smooth
            + args.lambda_straight * loss_straight
        )
        extra_logged = {}
        if extra_losses:
            for k_ex, (w_ex, t_ex) in extra_losses.items():
                if w_ex > 0.0:
                    loss_G = loss_G + float(w_ex) * t_ex
                extra_logged[k_ex] = float(t_ex.detach().item())

    grad_norms = {}
    if log_grad_norms:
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
            # diversity/anchor grads are taken w.r.t. the terminal VOLUME, not slices
            if z_terminal_vol is not None and z_terminal_vol.requires_grad:
                if args.lambda_div > 0.0 and loss_div.requires_grad:
                    grad_norms["grad_div"] = _compute_term_grad_norm_wrt(
                        eff_lambda_div * loss_div, [z_terminal_vol], scaler_G)
                if args.lambda_dc_anchor > 0.0 and loss_dc_anchor.requires_grad:
                    grad_norms["grad_dc_anchor"] = _compute_term_grad_norm_wrt(
                        eff_lambda_anchor * loss_dc_anchor, [z_terminal_vol], scaler_G)
            if step_velocities is not None and len(step_velocities) >= 2:
                if args.lambda_smooth > 0.0:
                    grad_norms["grad_smooth"] = _compute_term_grad_norm_wrt(
                        args.lambda_smooth * loss_smooth, list(step_velocities), scaler_G)
                if args.lambda_straight > 0.0:
                    grad_norms["grad_straight"] = _compute_term_grad_norm_wrt(
                        args.lambda_straight * loss_straight, list(step_velocities), scaler_G)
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
        "loss_div": float(loss_div.item()),
        "loss_dc_anchor": float(loss_dc_anchor.item()),
        "c_field_std": float(c_field.float().std().item()) if c_field is not None else 0.0,
        "div_batch_spread": batch_spread_val,
        "div_sigma_target": float(args.sigma_target),
        "div_spread_ratio": (batch_spread_val / args.sigma_target) if args.sigma_target > 0 else 0.0,
        "loss_smooth": float(loss_smooth.item()),
        "loss_straight": float(loss_straight.item()),
        "fake_score_term": float(fake_scores_term.mean().item()),
        "fake_score_inter": float(fake_scores_inter.mean().item()) if has_inter else 0.0,
    }
    result.update(extra_logged)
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
def _adversarial_epochs_completed(args, completed_epochs: int) -> int:
    """Adversarial epochs among the first `completed_epochs` of the phase plan
    (all of them without the reflow cycle)."""
    if not args.use_reflow_cycle:
        return int(completed_epochs)
    n, left = 0, int(completed_epochs)
    for _ in range(args.num_cycles):
        a = min(left, args.adv_epochs); n += a; left -= a
        r = min(left, args.reflow_epochs); left -= r
        if left <= 0:
            break
    return n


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


def save_per_voxel_straightness_sina(
    states: torch.Tensor,            # (T, B, C, D, H, W) full trajectory
    path: Path,
    n_voxels_per_volume: int,
    title: str,
):
    """
    Per-voxel trajectory monotonicity, as a two-panel sina plot.

    For each voxel i with values x_i(t_0..t_T):
      straightness ratio = |x_i(t_T) - x_i(t_0)| / sum_k |x_i(t_{k+1}) - x_i(t_k)|
                           in [0, 1].  1 = monotonic, low = zigzag.
      sign-flip count    = number of times the per-step delta changes sign.
    Voxels are randomly subsampled (n_voxels_per_volume per volume).
    Computed on CPU under no-grad; input states should already be detached.
    """
    assert states.dim() == 6, f"expected (T,B,C,D,H,W), got {tuple(states.shape)}"
    T, B = states.size(0), states.size(1)
    x = states.detach().float().cpu().reshape(T, B, -1)
    V = x.size(2)

    ratios_all, flips_all, jitter_all = [], [], []
    rng = np.random.default_rng(0)
    for b in range(B):
        idx = rng.choice(V, size=min(n_voxels_per_volume, V), replace=False)
        xv = x[:, b, idx].numpy()                  # (T, n)
        deltas = np.diff(xv, axis=0)               # (T-1, n)
        total_var = np.abs(deltas).sum(axis=0)     # (n,)
        net_change = np.abs(xv[-1] - xv[0])        # (n,)
        ratio = net_change / (total_var + 1e-8)
        sign = np.sign(deltas)
        sign[np.abs(deltas) < 1e-6] = 0
        flips = np.zeros(sign.shape[1], dtype=float)
        prev = np.zeros(sign.shape[1])
        for k in range(sign.shape[0]):
            s = sign[k]
            flips += ((s != 0) & (prev != 0) & (s != prev)).astype(float)
            prev = np.where(s != 0, s, prev)
        ratios_all.append(ratio)
        flips_all.append(flips)
        jitter_all.append(rng.uniform(-0.18, 0.18, size=ratio.shape[0]))

    ratios = np.concatenate(ratios_all)
    flips = np.concatenate(flips_all)
    jitter = np.concatenate(jitter_all)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(title, fontsize=13)

    ax = axes[0]
    ax.scatter(jitter, ratios, s=2, alpha=0.25, color="#2c7fb8", linewidths=0)
    for q, style in [(50, dict(color="k", lw=2)), (5, dict(color="r", lw=1, ls="--")),
                     (95, dict(color="r", lw=1, ls="--"))]:
        val = float(np.percentile(ratios, q))
        ax.axhline(val, **style)
        ax.text(0.22, val, f" p{q}={val:.2f}", va="center", fontsize=9)
    ax.set_xlim(-0.5, 0.5); ax.set_ylim(-0.02, 1.02); ax.set_xticks([])
    ax.set_ylabel("per-voxel straightness net/total (1=monotonic)")
    ax.set_title("Straightness ratio"); ax.grid(True, axis="y", alpha=0.3)

    ax = axes[1]
    ax.scatter(jitter, flips, s=2, alpha=0.25, color="#d95f0e", linewidths=0)
    for q, style in [(50, dict(color="k", lw=2)), (5, dict(color="b", lw=1, ls="--")),
                     (95, dict(color="b", lw=1, ls="--"))]:
        val = float(np.percentile(flips, q))
        ax.axhline(val, **style)
        ax.text(0.22, val, f" p{q}={val:.1f}", va="center", fontsize=9)
    ax.set_xlim(-0.5, 0.5); ax.set_xticks([])
    ax.set_ylabel("per-voxel direction sign-flips (0=monotonic)")
    ax.set_title("Sign-flip count"); ax.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_timestep_progression_figure(
    states: torch.Tensor,        # (T, B, C, D, H, W)
    times: torch.Tensor,         # (T,)
    path: Path,
    normalize: bool,
    title: str,
):
    """
    Single-row grid: central XY slice (z=D//2) of the FIRST sample at every
    rollout timestep, each panel annotated with its t value. This is the
    'trajectory progression' figure that visualizes how the generation
    evolves from noise (t=0) to data (t=1).
    """
    assert states.dim() == 6, f"expected (T,B,C,D,H,W), got {tuple(states.shape)}"
    T = states.size(0)
    D = states.size(3)
    z_mid = D // 2

    panels = states[:, 0, :, z_mid, :, :].detach().float().cpu()  # (T, C, H, W)

    fig, axes = plt.subplots(1, T, figsize=(2.0 * T, 2.4))
    if T == 1:
        axes = [axes]
    fig.suptitle(title, fontsize=12)

    times_list = times.detach().float().cpu().tolist()
    for ax, panel, t_val in zip(axes, panels, times_list):
        img = panel.numpy()
        if img.shape[0] == 1:
            img = img[0]
            if normalize:
                lo, hi = float(img.min()), float(img.max())
                if hi > lo:
                    img = (img - lo) / (hi - lo)
                ax.imshow(img, cmap="gray", vmin=0.0, vmax=1.0)
            else:
                ax.imshow(img, cmap="gray", vmin=-1.0, vmax=1.0)
        else:
            img = np.transpose(img, (1, 2, 0))
            if not normalize:
                img = np.clip((img + 1.0) / 2.0, 0.0, 1.0)
            ax.imshow(img)
        ax.set_title(f"t={t_val:.3f}", fontsize=10)
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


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
# =====================================================================
# Reflow (Rectified Flow) — analytic straight-line regression
# =====================================================================
@torch.no_grad()
# =====================================================================
# 8. REFLOW (buffer, dataset, regression epoch)
# =====================================================================
def generate_reflow_buffer(
    args,
    ema_model: torch.nn.Module,
    input_shape: tuple[int, int, int, int],
    device: torch.device,
    buffer_dir: Path,
) -> int:
    """
    Generate `args.reflow_buffer_size` (x0, x1) pairs from the EMA teacher,
    stored sharded on DISK (not VRAM). x0 is the prior sample, x1 the teacher's
    endpoint; each shard also records the prior mode of its x0.

    x0 is drawn from the SAME DC-decomposed prior as adversarial training
    (eps + c, mixture none / scalar / spatial): with a plain iid prior, reflow
    would self-distill the model back onto the zero-DC-variance manifold.

    Teacher integrator (args.reflow_teacher):
      "unroll": the training integrator (Euler, unroll_steps x unroll_dt). The
                critic only ever scored these endpoints, so this is the output
                distribution the adversarial phase made realistic; 8 calls.
      "ode":    midpoint with sampler_ode_steps (64 -> 128 calls), the endpoints
                of the continuous ODE, which no loss scored directly.
    Generation runs at reflow_gen_batch, under bf16 autocast if reflow_gen_amp.
    """
    buffer_dir.mkdir(parents=True, exist_ok=True)
    for f in buffer_dir.glob("*.pt"):
        f.unlink()
    n_total = args.reflow_buffer_size
    bs = max(1, int(getattr(args, "reflow_gen_batch", 0) or args.reflow_batch_size))
    teacher = getattr(args, "reflow_teacher", "ode")
    if teacher not in ("unroll", "ode"):
        raise ValueError(f"reflow_teacher must be 'unroll' or 'ode', got {teacher!r}")
    amp = bool(getattr(args, "reflow_gen_amp", False)) and device.type == "cuda"
    ema_model.eval()
    shard, written = 0, 0
    while written < n_total:
        n = min(bs, n_total - written)
        x0, _c, mode = sample_prior_mixture(n, input_shape, device, args)
        with torch.no_grad(), autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            if teacher == "unroll":
                x1 = rollout_training_euler(args, ema_model, x0)
            else:
                x1 = rollout_ode_midpoint(args, ema_model, x0)
        torch.save(
            {"x0": x0.detach().float().cpu(), "x1": x1.detach().float().cpu(), "mode": mode},
            buffer_dir / f"shard_{shard:05d}.pt",
        )
        written += n
        shard += 1
    return shard

def _resolve_reflow_assignment_device(spec: str) -> torch.device:
    """Resolve the device used only for pairwise reassignment costs."""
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
    block_size: int,
) -> torch.Tensor:
    """Exact full-volume squared-Euclidean pair costs, returned on CPU."""
    if tuple(x0.shape[1:]) != tuple(x1.shape[1:]):
        raise ValueError(
            f"ReFlow reassignment shape mismatch: x0={tuple(x0.shape)}, "
            f"x1={tuple(x1.shape)}"
        )

    a = x0.detach().reshape(x0.size(0), -1)
    b = x1.detach().reshape(x1.size(0), -1)
    out = torch.empty((a.size(0), b.size(0)), dtype=torch.float64, device="cpu")
    block_size = max(1, int(block_size))

    for i0 in range(0, a.size(0), block_size):
        i1 = min(i0 + block_size, a.size(0))
        aa = a[i0:i1].to(device=device, dtype=torch.float32, non_blocking=True)
        aa2 = (aa * aa).sum(dim=1, keepdim=True)

        for j0 in range(0, b.size(0), block_size):
            j1 = min(j0 + block_size, b.size(0))
            bb = b[j0:j1].to(device=device, dtype=torch.float32, non_blocking=True)
            bb2 = (bb * bb).sum(dim=1).unsqueeze(0)
            # ||a-b||^2 = ||a||^2 + ||b||^2 - 2 a.b
            d2 = aa2 + bb2 - 2.0 * (aa @ bb.transpose(0, 1))
            d2.clamp_min_(0.0)  # guard tiny negative round-off
            out[i0:i1, j0:j1] = d2.to(dtype=torch.float64, device="cpu")

    return out


def reassign_reflow_buffer(args, buffer_dir: Path) -> dict[str, float]:
    """Globally re-couple ReFlow sources and EMA endpoints before regression.

    The source and endpoint marginals are left unchanged. Only the one-to-one
    coupling is replaced by the minimum-total squared-Euclidean assignment:

        pi* = argmin_pi sum_i ||x0_i - x1_{pi(i)}||_2^2,

    within each prior mode when reflow_reassign_within_mode (an x0 carrying a
    spatial c pattern is then never paired with an endpoint generated without
    one). Logged: total cost before / after, and the share of pairs that
    changed partner, overall and per mode. A moved pair is a target the network
    cannot infer from its x0; if many move, compare a cycle with reassignment off.

    The endpoint population is first copied to CPU, so the original endpoint
    set remains available while individual shard files are rewritten in place.
    """
    shard_paths = sorted(buffer_dir.glob("shard_*.pt"))
    if not shard_paths:
        raise RuntimeError(f"No ReFlow shards found in {buffer_dir}")

    # First pass: validate the buffer and establish global offsets.
    counts: list[int] = []
    modes: list[str] = []
    sample_shape = None
    endpoint_dtype = None
    for sp in shard_paths:
        d = torch.load(sp, map_location="cpu")
        modes += [str(d.get("mode", "unknown"))] * int(d["x0"].size(0))
        if "x0" not in d or "x1" not in d:
            raise KeyError(f"ReFlow shard {sp} does not contain x0/x1")
        x0, x1 = d["x0"], d["x1"]
        if x0.size(0) != x1.size(0) or tuple(x0.shape[1:]) != tuple(x1.shape[1:]):
            raise ValueError(
                f"Invalid ReFlow shard {sp}: x0={tuple(x0.shape)}, x1={tuple(x1.shape)}"
            )
        if sample_shape is None:
            sample_shape = tuple(x0.shape[1:])
            endpoint_dtype = x1.dtype
        elif tuple(x0.shape[1:]) != sample_shape:
            raise ValueError(
                f"Inconsistent ReFlow volume shape in {sp}: "
                f"{tuple(x0.shape[1:])} vs {sample_shape}"
            )
        counts.append(int(x0.size(0)))

    offsets = np.cumsum([0] + counts)
    total = int(offsets[-1])
    if total < 2:
        print("  reassignment skipped: buffer has fewer than two pairs")
        return {
            "n_pairs": float(total),
            "original_total_cost": float("nan"),
            "reassigned_total_cost": float("nan"),
            "cost_ratio": float("nan"),
        }

    # Preserve the complete original endpoint population before any shard is
    # overwritten. For a 256 x 64^3 float32 buffer this is about 256 MiB.
    endpoints = torch.empty((total, *sample_shape), dtype=endpoint_dtype, device="cpu")
    for si, sp in enumerate(shard_paths):
        d = torch.load(sp, map_location="cpu")
        g0, g1 = int(offsets[si]), int(offsets[si + 1])
        endpoints[g0:g1].copy_(d["x1"])

    assignment_device = _resolve_reflow_assignment_device(args.reflow_assignment_device)
    block_size = max(1, int(args.reflow_assignment_batch))
    print(
        f"  reassignment: building {total}x{total} full-volume cost matrix "
        f"on {assignment_device} (block={block_size})"
    )

    cost = np.empty((total, total), dtype=np.float64)
    for si, sp in enumerate(shard_paths):
        d = torch.load(sp, map_location="cpu")
        x0 = d["x0"]
        g0, g1 = int(offsets[si]), int(offsets[si + 1])
        cost[g0:g1, :] = _pairwise_squared_euclidean(
            x0, endpoints, device=assignment_device, block_size=block_size
        ).numpy()
        if assignment_device.type == "cuda":
            torch.cuda.empty_cache()

    # The original generated coupling is the diagonal: endpoint i came from x0_i.
    original_total_cost = float(np.trace(cost))
    within = bool(getattr(args, "reflow_reassign_within_mode", False))
    modes_arr = np.asarray(modes)
    permutation = assign_pairs(cost, groups=modes_arr if within else None)
    if not np.array_equal(np.sort(permutation), np.arange(total)):
        raise RuntimeError("reassignment did not return a permutation")
    reassigned_total_cost = float(cost[np.arange(total), permutation].sum())
    moved = permutation != np.arange(total)
    moved_stats = {"moved_fraction": float(moved.mean()),
                   "cross_mode_fraction": float((modes_arr != modes_arr[permutation]).mean())}
    for m in np.unique(modes_arr):
        sel = modes_arr == m
        moved_stats[f"moved_fraction_{m}"] = float(moved[sel].mean())
        moved_stats[f"n_{m}"] = float(sel.sum())
    cost_ratio = (
        reassigned_total_cost / original_total_cost
        if original_total_cost > 0.0 else float("nan")
    )

    print(
        "  reassignment solved: "
        f"original={original_total_cost:.6e}, "
        f"reassigned={reassigned_total_cost:.6e}, ratio={cost_ratio:.6f}, "
        f"pairs moved {moved_stats['moved_fraction']:.1%} "
        f"(within mode: {within}; "
        + ", ".join(f"{m} {moved_stats[f'moved_fraction_{m}']:.1%}" for m in np.unique(modes_arr)) + ")"
    )

    # Rewrite only x1. x0 and all other shard contents are preserved.
    for si, sp in enumerate(shard_paths):
        d = torch.load(sp, map_location="cpu")
        g0, g1 = int(offsets[si]), int(offsets[si + 1])
        idx = torch.as_tensor(permutation[g0:g1], dtype=torch.long)
        d["x1"] = endpoints.index_select(0, idx).clone()
        torch.save(d, sp)

    return {
        "n_pairs": float(total),
        "original_total_cost": original_total_cost,
        "reassigned_total_cost": reassigned_total_cost,
        "cost_ratio": cost_ratio,
        **moved_stats,
    }

class _ReflowBufferDataset(torch.utils.data.Dataset):
    """Streams (x0, x1) pairs from disk shards, flattened to individual samples."""
    def __init__(self, buffer_dir: Path):
        self.shards = sorted(buffer_dir.glob("shard_*.pt"))
        self.index = []  # (shard_idx, within_idx)
        self._cache_shard = None
        self._cache_data = None
        for si, sp in enumerate(self.shards):
            d = torch.load(sp, map_location="cpu")
            n = d["x0"].size(0)
            for j in range(n):
                self.index.append((si, j))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        si, j = self.index[i]
        if self._cache_shard != si:
            self._cache_data = torch.load(self.shards[si], map_location="cpu")
            self._cache_shard = si
        return self._cache_data["x0"][j], self._cache_data["x1"][j]


def reflow_regression_epoch(
    args,
    flow: torch.nn.Module,
    flow_ema: torch.nn.Module,
    optimizer_R: torch.optim.Optimizer,
    scaler_R: GradScaler,
    buffer_dir: Path,
    device: torch.device,
    experiment,
    global_step: int,
    scheduler_R=None,
    ema_decay: float | None = None,
) -> int:
    """
    One epoch of analytic Rectified-Flow regression over the (x0,x1) buffer.
    Objective: || v_theta(x_t, t) - (x1 - x0) ||^2  with x_t = (1-t) x0 + t x1,
    one network call per minibatch (NOT unrolled). t ~ U(eps, 1-eps), except a
    share reflow_t_grid_frac drawn from the times the few-step sampler queries
    (k * unroll_dt). Updates flow + EMA (decay: ema_decay, else
    reflow_ema_decay, else ema_decay of the run). Returns the new global_step.
    """
    if ema_decay is None:
        ema_decay = float(getattr(args, "reflow_ema_decay", 0.0) or args.ema_decay)
    grid = torch.arange(args.unroll_steps, dtype=torch.float32) * args.unroll_dt
    grid_frac = float(getattr(args, "reflow_t_grid_frac", 0.0))
    ds = _ReflowBufferDataset(buffer_dir)
    loader = DataLoader(
        ds, batch_size=args.reflow_batch_size, shuffle=True, drop_last=True,
        num_workers=0, pin_memory=(device.type == "cuda"),
    )
    flow.train()
    pbar = tqdm(loader, desc="  reflow", leave=False)
    for x0, x1 in pbar:
        x0 = x0.to(device, non_blocking=True)
        x1 = x1.to(device, non_blocking=True)
        bsz = x0.size(0)
        t = reflow_t_sample(bsz, device, args.reflow_t_eps, grid, grid_frac)
        t_b = t.view(-1, 1, 1, 1, 1)
        x_t = (1.0 - t_b) * x0 + t_b * x1
        target_v = x1 - x0

        optimizer_R.zero_grad(set_to_none=True)
        with autocast(
            device_type=device.type,
            dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
            enabled=(args.use_amp and device.type == "cuda"),
        ):
            v_pred = flow(t=t, x=x_t, y=None)
            loss_reflow = (v_pred - target_v).pow(2).mean()

        scaler_R.scale(loss_reflow).backward()
        scaler_R.unscale_(optimizer_R)
        torch.nn.utils.clip_grad_norm_(flow.parameters(), max_norm=args.grad_clip_G)
        scaler_R.step(optimizer_R)
        scaler_R.update()
        if scheduler_R is not None:
            scheduler_R.step()

        if global_step >= args.ema_start_step:
            update_ema(flow_ema, flow, ema_decay)

        experiment.log_metrics({"reflow/loss": float(loss_reflow.item())}, step=global_step)
        pbar.set_postfix({"reflow_mse": f"{loss_reflow.item():.4f}"})
        global_step += 1
    return global_step


# =====================================================================
# 9. TRAIN (orchestration: phases, cycles, resume)
# =====================================================================
class _NoOpExperiment:
    def log_parameters(self, *a, **kw): pass
    def set_name(self, *a, **kw): pass
    def log_image(self, *a, **kw): pass
    def log_metrics(self, *a, **kw): pass
    def log_metric(self, *a, **kw): pass


def apply_cond_finetune_policy(args) -> None:
    """Validate and pin the settings a conditional fine-tune (--cond-finetune) depends on.

    Shared by train() and tools/smoke_cond.py so both run the same configuration.
    """
    args.cond = True
    if args.lambda_adv_inter <= 0.0:
        args.loss_frac = 0.0
    if not args.run_tag:
        raise ValueError("--cond-finetune requires a non-empty --run-tag so the base run is never overwritten")
    if not args.init_ckpt:
        raise ValueError(
            "--cond-finetune requires --init-ckpt: without it the model starts from random weights and the "
            "velocity tie and continuation band (which need the frozen base model) are silently disabled"
        )
    if float(args.lambda_div) > 0.0:
        # Diversity is a batch statistic over unconditioned samples only (2 per batch here),
        # which is mostly noise. The velocity tie to the frozen base guards unconditional output.
        print(f"[cond] lambda_div={args.lambda_div} forced to 0.0 for the conditional fine-tune "
              f"(batch spread from {args.cond_uncond_per_batch} volumes is noise); dc_anchor kept")
        args.lambda_div = 0.0


def _base_sd_from_obj(obj) -> dict:
    """State dict of the base generator from a full checkpoint (EMA preferred) or a bare export."""
    if isinstance(obj, dict) and any(k in obj for k in ("ema_state_dict", "model_state_dict", "state_dict")):
        return obj.get("ema_state_dict") or obj.get("model_state_dict") or obj.get("state_dict")
    return obj


def build_base_teacher(args, input_shape, base_sd: dict, device: torch.device) -> torch.nn.Module:
    """Frozen, unconditional copy of the base checkpoint (velocity tie, continuation band, U baseline).

    Gets the current run's speed flags so it runs like the model it is compared against.
    """
    t_args = copy.copy(args)
    t_args.cond = False
    t_args.cond_finetune = False
    teacher = build_flow_from_args(t_args, input_shape, use_checkpoint=False).to(device)
    cond_prefixes = ("cond_input_conv.", "cond_encoder.", "cond_inject_enc.", "cond_inject_mid.", "cond_inject_dec.")
    n_cond = sum(1 for k in base_sd if k.startswith(cond_prefixes))
    if n_cond:
        # A conditional checkpoint (e.g. --init-ckpt of a fine-tuned run for --cond-reflow): its
        # unconditional path never touches the cond_* weights, so dropping them is exact.
        base_sd = {k: v for k, v in base_sd.items() if not k.startswith(cond_prefixes)}
        print(f"[cond] Teacher built from a conditional checkpoint: {n_cond} cond_* keys dropped (unconditional path)")
    teacher.load_state_dict(base_sd, strict=True)
    teacher, _ = apply_unet_fast_from_args(teacher, args, allow_compile=False)
    teacher.requires_grad_(False)
    teacher.eval()
    return teacher


# Settings that define the base model's training distribution. A fine-tune that differs on
# any of these trains under a different prior, rollout or critic setup than the base saw.
_BASE_MATCH_KEYS = (
    "sigma_dc", "spatial_dc", "dc_anchor_pool", "dc_anchor_mode", "dc_anchor_target",
    "unroll_steps", "unroll_dt", "adv_slices_per_sample", "adv_slice_strategy",
    "volume_size", "crop_size", "image_size", "gan_loss", "unet_num_channels", "unet_num_res_blocks",
)


def warn_base_args_mismatch(args, *ckpt_paths) -> None:
    """Warn (never fail) where this run's settings differ from the base run's saved args."""
    for p in ckpt_paths:
        if not p:
            continue
        try:
            obj = torch.load(Path(p), map_location="cpu", weights_only=False)
        except Exception as e:
            print(f"[cond] WARNING: could not read {p} to compare settings ({e})")
            continue
        saved = obj.get("args") if isinstance(obj, dict) else None
        if saved is None:
            continue
        if not isinstance(saved, dict):
            saved = vars(saved)
        diffs = [(k, saved[k], getattr(args, k)) for k in _BASE_MATCH_KEYS
                 if k in saved and hasattr(args, k) and saved[k] != getattr(args, k)]
        if diffs:
            print(f"[cond] WARNING: settings differ from the base run saved in {p}:")
            for k, old, new in diffs:
                print(f"         {k}: base={old!r}  this run={new!r}")
        else:
            print(f"[cond] Settings match the base run saved in {p} ({len(_BASE_MATCH_KEYS)} keys checked)")
        return
    print("[cond] NOTE: no saved base-run args found to compare settings against")


def train(args: ScriptArguments):
    is_cond_ft = bool(getattr(args, "cond_finetune", False))
    if is_cond_ft:
        apply_cond_finetune_policy(args)

    if bool(getattr(args, "disable_comet", False)):
        experiment = _NoOpExperiment()
    else:
        experiment = comet_ml.Experiment(
            project_name=os.environ.get("COMET_PROJECT"),
            workspace=os.environ.get("COMET_WORKSPACE"),
        )
    experiment.log_parameters(vars(args))
    experiment.set_name(args.run_tag or args.exp)

    base_out = Path(args.output_dir) / args.run_tag if args.run_tag else Path(args.output_dir)
    output_dir = base_out / "cfm" / args.dataset
    fig_dir = output_dir / "figs"
    output_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    if is_cond_ft:
        check_train_eval_disjoint(
            args.data_root,
            eval_gt64=args.eval_gt64 or os.environ.get("CSF_GT64"),
            eval_sources=args.eval_sources,
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(args.seed)
    print(f"Using device: {device}")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = bool(args.cudnn_benchmark)
        print(f"cuDNN {torch.backends.cudnn.version()}, benchmark={torch.backends.cudnn.benchmark}")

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
    if args.backbone not in BACKBONES:
        raise ValueError(f"backbone={args.backbone!r}; choose from {BACKBONES}")
    flow = build_flow_from_args(args, input_shape, use_checkpoint=args.unet_use_checkpoint).to(device)
    flow_fast_info = {}
    if (args.unet_fast or args.unet_gn_bf16 or args.unet_sdpa
            or args.unet_inplace_silu or args.unet_nonreentrant_ckpt
            or args.unet_window_attn >= 0):
        flow, flow_fast_info = apply_unet_fast_from_args(flow, args, allow_compile=False)
        print(f"U-Net fast flags active: {flow_fast_info}")
    write_backbone_json(output_dir / "backbone.json", args, input_shape)
    n_flow_params = sum(p.numel() for p in flow.parameters())
    print(f"Backbone: {args.backbone}  ({n_flow_params / 1e6:.2f} M params)  "
          f"whole-volume layers: {describe_global_ops(flow)}")
    try:
        experiment.log_parameters({"backbone/params": n_flow_params,
                                   **{f"backbone/global_{k}": v for k, v in describe_global_ops(flow).items()}})
    except Exception:
        pass

    flow_ema = copy.deepcopy(flow)
    flow_ema.requires_grad_(False)
    flow_ema.eval()
    if args.unet_compile:
        flow = torch.compile(flow, mode="default")
        print("Applied torch.compile(mode='default') to flow")

    disc = ConditionalDiscriminator2D(
        in_channels=input_shape[0], base_channels=args.disc_base_channels,
        channel_multipliers=args.disc_channel_multipliers,
        timestep_embedding_dim=args.disc_timestep_embedding_dim,
        timestep_model_dim=args.disc_timestep_model_dim,
        plane_embedding_dim=args.disc_plane_embedding_dim,
        cond_hidden_dim=args.disc_cond_hidden_dim, num_planes=3,
        dropout=args.disc_dropout, use_sn_D=args.disc_use_sn,
        use_join_channel=bool(getattr(args, "disc_join_channel", False)),
    ).to(device)

    # ---- Optional base checkpoint init (--init-ckpt) & frozen base teacher ----
    base_teacher: torch.nn.Module | None = None
    cond_cache: CondVolumeCache | None = None
    if is_cond_ft:
        if args.cond_cache:
            cond_cache = CondVolumeCache(args.cond_cache)
            print(f"[cond] Loaded conditioning cache: {args.cond_cache} ({len(cond_cache)} volumes)")
        else:
            print("[cond] WARNING: --cond-cache not provided; slab/L/corner conditions will be generated on the fly")

    def _init_from_base_ckpt():
        nonlocal base_teacher
        if not args.init_ckpt:
            return
        init_p = Path(args.init_ckpt)
        if not init_p.exists():
            raise FileNotFoundError(f"--init-ckpt not found: {init_p}")
        obj = torch.load(init_p, map_location=device, weights_only=False)
        # Prefer EMA weights when starting from an export or full ckpt; fallback to model_state_dict
        base_sd = _base_sd_from_obj(obj)
        disc_sd = obj.get("disc_state_dict") if isinstance(obj, dict) else None
        load_base_into_cond_model(_unwrap_model(flow), base_sd, verbose=True)
        load_base_into_cond_model(flow_ema, base_sd, verbose=False)
        if disc_sd is None and args.init_disc_ckpt:
            d_obj = torch.load(Path(args.init_disc_ckpt), map_location=device, weights_only=False)
            disc_sd = d_obj.get("disc_state_dict") if isinstance(d_obj, dict) else d_obj
        if disc_sd is not None:
            _load_disc_state(disc, disc_sd, verbose=True)
            print(f"[cond] Loaded critic state from {args.init_disc_ckpt or args.init_ckpt}")
        else:
            print(f"[cond] WARNING: no disc_state_dict found in {init_p} (and --init-disc-ckpt not set); critic starts fresh")

        if is_cond_ft:
            # Frozen base teacher (plain unconditional copy) for velocity tie & continuation band
            base_teacher = build_base_teacher(args, input_shape, base_sd, device)
            print(f"[cond] Initialised frozen base_teacher from {init_p}")
            warn_base_args_mismatch(args, args.init_ckpt, args.init_disc_ckpt)

    # Build optimizer (differential LRs and zero weight decay on cond modules during fine-tune)
    if is_cond_ft:
        raw_f = _unwrap_model(flow)
        pg_map = raw_f.split_cond_parameters()
        base_lr = args.learning_rate * float(args.cond_base_lr_mult)
        param_groups = [
            {"name": "base", "params": pg_map["base"], "lr": base_lr, "weight_decay": 0.01},
            {"name": "encoder", "params": pg_map["encoder"], "lr": args.learning_rate, "weight_decay": 0.0},
            {"name": "injections", "params": pg_map["injections"], "lr": args.learning_rate, "weight_decay": 0.0},
            {"name": "input_cond", "params": pg_map["input_cond"], "lr": args.learning_rate, "weight_decay": 0.0},
        ]
        param_groups = [g for g in param_groups if len(g["params"]) > 0]
        optimizer_G = torch.optim.AdamW(param_groups, betas=(0.0, 0.99))
        print(f"[cond] Optimizer G param groups: " + ", ".join(
            f"{g['name']}={sum(p.numel() for p in g['params'])/1e6:.3f}M (lr={g['lr']:.2e}, wd={g['weight_decay']})"
            for g in param_groups
        ))
    else:
        optimizer_G = torch.optim.AdamW(flow.parameters(), lr=args.learning_rate, betas=(0.0, 0.99))
    optimizer_D = torch.optim.AdamW(disc.parameters(), lr=args.disc_learning_rate, betas=(0.0, 0.99))
    scaler_G = GradScaler("cuda", enabled=(args.use_amp and device.type == "cuda"))
    scaler_D = GradScaler("cuda", enabled=(args.use_amp and device.type == "cuda"))

    model_size_summary(flow)
    model_size_summary(disc)

    # ---- LR schedulers ----
    steps_per_epoch = len(dataloader)
    sched_epochs = lr_schedule_epochs(args)
    total_steps = steps_per_epoch * sched_epochs
    if is_cond_ft:
        warmup_steps = min(int(args.cond_warmup_steps), max(1, total_steps // 4))
        print(f"[cond] LR schedule: {args.lr_schedule} over {sched_epochs} epochs ({total_steps} steps, warmup {warmup_steps} steps)")
    else:
        warmup_steps = steps_per_epoch * args.warmup_epochs
        print(f"LR schedule: {args.lr_schedule} over {sched_epochs} adversarial epochs "
              f"({total_steps} steps, warmup {args.warmup_epochs} epochs)")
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

    def _sample_volume_trajectory(use_ema: bool):
        """Return (states, times) for one sample's full rollout.
        states: (T, 1, C, D, H, W), times: (T,)."""
        model = flow_ema if use_ema else flow
        model.eval()
        with torch.no_grad():
            x_init = torch.randn((1, *input_shape), dtype=torch.float32, device=device)
            states, times = rollout_training_euler(
                args, model, x_init, return_intermediates=True
            )
        flow.train()
        return states.detach().cpu(), times.detach().cpu()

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

        # Trajectory progression: central XY slice at every Euler step.
        # This is the figure that had been missing. Saved for ema + raw,
        # in raw and per-panel-normalized variants. NOTE: deliberately NOT
        # wrapped in a blanket try/except so any failure surfaces in logs
        # instead of silently dropping the figure.
        for use_ema in [True, False]:
            tag_m = "ema" if use_ema else "raw"
            states, times = _sample_volume_trajectory(use_ema=use_ema)
            for suffix, norm in [("raw", False), ("norm", True)]:
                fname = f"epoch_{epoch_num:04d}_progression_{tag_m}_{suffix}.png"
                fpath = fig_dir / fname
                title = (
                    f"epoch {epoch_num}  |  XY central-slice progression  |  "
                    f"model={tag_m}  |  {'per-panel normalized' if norm else 'raw [-1,1]'}"
                )
                save_timestep_progression_figure(states, times, fpath, normalize=norm, title=title)
                try:
                    experiment.log_image(str(fpath), name=f"{fname}_{args.exp}")
                except Exception:
                    pass

        # Per-voxel monotonicity sina plot (EMA, args.pv_n_volumes volumes).
        try:
            model = flow_ema
            model.eval()
            with torch.no_grad():
                x_init = torch.randn((args.pv_n_volumes, *input_shape),
                                     dtype=torch.float32, device=device)
                pv_states, _pv_times = rollout_training_euler(
                    args, model, x_init, return_intermediates=True
                )
            flow.train()
            fname = f"epoch_{epoch_num:04d}_per_voxel_monotonicity.png"
            fpath = fig_dir / fname
            save_per_voxel_straightness_sina(
                pv_states.detach().cpu(), fpath,
                n_voxels_per_volume=args.pv_n_voxels,
                title=f"epoch {epoch_num}  |  per-voxel trajectory monotonicity (EMA)",
            )
            experiment.log_image(str(fpath), name=f"{fname}_{args.exp}")
            del pv_states
            if device.type == "cuda":
                torch.cuda.empty_cache()
        except Exception as e:
            print(f"per-voxel sina plot failed at epoch {epoch_num}: {e}")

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

    # ---- Resume or init from base checkpoint ----
    start_epoch, global_step = 0, 0
    resumed_existing = False
    if args.resume:
        resume_path = _find_resume_checkpoint(output_dir)
        if resume_path is None:
            print("Resume requested but no checkpoint found in output_dir.")
        else:
            resumed_existing = True
            resume_info: dict = {}
            start_epoch, global_step = _load_checkpoint_maybe(
                resume_path, _unwrap_model(flow), device, optimizer_G, disc, optimizer_D, flow_ema,
                scaler_G=scaler_G, scaler_D=scaler_D, scheduler_G=scheduler_G, scheduler_D=scheduler_D,
                restore_rng=is_cond_ft, load_info=resume_info,
            )
            print(f"Resumed from {resume_path} | epoch={start_epoch}, step={global_step}")
            # Fast-forward each scheduler whose state was not restored from the checkpoint
            n_sched = _adversarial_epochs_completed(args, start_epoch) * steps_per_epoch
            for name, sched in (("scheduler_G", scheduler_G), ("scheduler_D", scheduler_D)):
                if sched and not resume_info.get(f"{name}_restored", False):
                    print(f"  {name}: fast-forwarding {n_sched} steps (state not restored)")
                    for _ in range(n_sched):
                        sched.step()
            # Ensure frozen base_teacher is still built on resume during --cond-finetune
            if is_cond_ft and args.init_ckpt:
                obj_b = torch.load(Path(args.init_ckpt), map_location=device, weights_only=False)
                base_teacher = build_base_teacher(args, input_shape, _base_sd_from_obj(obj_b), device)
                del obj_b
                print(f"[cond] Rebuilt frozen base_teacher from {args.init_ckpt} on resume")
    if not resumed_existing and args.init_ckpt:
        _init_from_base_ckpt()

    # =================================================================
    # MAIN LOOP
    # =================================================================
    # =================================================================
    # Reusable epoch bodies (shared by plain training and the reflow cycle)
    # =================================================================
    cost_log_path = output_dir / "train_cost.jsonl"
    epoch_clock = {"t": time.perf_counter(), "step": 0}

    def _log_epoch_cost(epoch_num: int, phase: str):
        """Wall time and peak GPU memory of the epoch's training work.

        The clock runs from the end of the previous epoch's checkpoint/eval to
        here, so it counts the optimisation steps (and, in reflow, the buffer
        regeneration and reassignment) but not the figures and diagnostics.
        """
        if not args.log_train_cost:
            return
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        seconds = time.perf_counter() - epoch_clock["t"]
        row = {
            "epoch": int(epoch_num), "phase": phase, "backbone": args.backbone,
            "parameters": int(n_flow_params), "seconds": float(seconds),
            "steps": int(global_step - epoch_clock["step"]),
            "batch_size": int(args.batch_size if phase == "adv" else args.reflow_batch_size),
            "unroll_steps": int(args.unroll_steps), "use_checkpoint": bool(args.unet_use_checkpoint),
            "peak_memory_gb": (torch.cuda.max_memory_allocated(device) / 1024 ** 3
                               if device.type == "cuda" else None),
            "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        }
        row["seconds_per_step"] = row["seconds"] / row["steps"] if row["steps"] else None
        with open(cost_log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
        try:
            experiment.log_metrics({f"cost/{phase}_seconds": row["seconds"],
                                    f"cost/{phase}_seconds_per_step": row["seconds_per_step"],
                                    f"cost/{phase}_peak_memory_gb": row["peak_memory_gb"] or 0.0}, step=global_step)
        except Exception:
            pass

    def _reset_epoch_clock():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        epoch_clock["t"] = time.perf_counter()
        epoch_clock["step"] = global_step

    early_stop_state = {"copy_streak": 0, "stop_reason": None, "u_baseline": None}

    def _bench_enabled() -> bool:
        return bool(is_cond_ft and args.eval_sources and args.eval_gt64 and args.bench_every > 0)

    def _init_u_baseline():
        """Step-0 reference for the paired S_V early-stop rule.

        Task U is unconditional, and the conditional model's unconditional path is bit-identical
        to the base at step 0, so the frozen base teacher gives the step-0 value on the SAME 20
        fixed noise/c draws used at every later check. Cached in bench_baseline.json so a resumed
        run compares against the same numbers.
        """
        if not _bench_enabled():
            return
        bl_path = output_dir / "bench_baseline.json"
        if bl_path.exists():
            early_stop_state["u_baseline"] = json.loads(bl_path.read_text(encoding="utf-8"))
            print(f"[cond] Loaded step-0 U baseline from {bl_path}: S_V={early_stop_state['u_baseline']['U_SV']:.4f}")
            return
        if base_teacher is None:
            print("[cond] WARNING: no base teacher; paired S_V early-stop rule disabled")
            return
        from tools.bench_cond import run_uncond_micro
        u0 = run_uncond_micro(base_teacher, args.eval_gt64, device, use_amp=args.use_amp)
        bl = {"U_SV": u0["S_V"], "real_SV": u0["real_S_V"], "U_gain": u0["gain"],
              "init_ckpt": str(args.init_ckpt), "step": int(global_step)}
        bl_path.write_text(json.dumps(bl, indent=2), encoding="utf-8")
        early_stop_state["u_baseline"] = bl
        drift0 = (bl["U_SV"] - bl["real_SV"]) / max(bl["real_SV"], 1e-8)
        print(f"[cond] Step-0 U baseline: S_V={bl['U_SV']:.4f} (real {bl['real_SV']:.4f}, {drift0:+.1%}), "
              f"gain={bl['U_gain']:.3f}; stop if S_V moves > {args.cond_stop_sv_points:.0%} of real from here")
    warn_state = {"given_early": [], "given_late": [], "given_warned": False, "d_recent": []}

    def _run_micro_bench_and_check_stop(epoch_num: int):
        if not _bench_enabled():
            return
        try:
            from tools.bench_cond import run_micro_benchmark
        except Exception as e:
            print(f"[cond] micro-benchmark unavailable ({e})")
            return
        flow_ema.eval()
        row = run_micro_benchmark(
            model=flow_ema,
            source_path=args.eval_sources,
            gt64_dir=args.eval_gt64,
            device=device,
            use_amp=args.use_amp,
            epoch=epoch_num,
            step=global_step,
            out_csv=output_dir / "bench.csv",
        )
        print(
            f"[bench e{epoch_num:02d}] T1z repr={row['T1z_reproduced']:.3f} c1={row['T1z_cont_d1']:.3f} | "
            f"T2 repr={row['T2_reproduced']:.3f} c1={row['T2_cont_d1']:.3f} c2={row['T2_cont_d2']:.3f} "
            f"c4={row['T2_cont_d4']:.3f} slope={row['T2_porosity_slope']:+.2f} | "
            f"U S_V={row['U_SV']:.4f} (real {row['real_SV']:.4f}) gain={row['U_gain']:.3f}"
        )
        # Early-stop rule 1: copying without continuing on T2 twice in a row
        if row["T2_reproduced"] > 0.75 and row["T2_cont_d1"] < 0.25:
            early_stop_state["copy_streak"] += 1
            if early_stop_state["copy_streak"] >= 2:
                early_stop_state["stop_reason"] = (
                    f"copying without continuing twice in a row (T2_repr={row['T2_reproduced']:.3f} > 0.75, "
                    f"T2_cont_d1={row['T2_cont_d1']:.3f} < 0.25)"
                )
        else:
            early_stop_state["copy_streak"] = 0
        # Early-stop rule 2 (paired): unconditional S_V moved more than cond_stop_sv_points
        # (as a fraction of real S_V) from its step-0 value on the same 20 noise/c draws,
        # or gain fell below cond_stop_min_gain.
        bl = early_stop_state["u_baseline"]
        if bl is not None:
            sv_move = abs(row["U_SV"] - bl["U_SV"]) / max(bl["real_SV"], 1e-8)
            print(f"[bench e{epoch_num:02d}] U S_V moved {sv_move:.1%} of real from step 0 "
                  f"({bl['U_SV']:.4f} -> {row['U_SV']:.4f}; limit {args.cond_stop_sv_points:.0%})")
            if sv_move > float(args.cond_stop_sv_points):
                early_stop_state["stop_reason"] = (
                    f"unconditional S_V moved {sv_move:.1%} of real from its step-0 value "
                    f"({bl['U_SV']:.4f} -> {row['U_SV']:.4f}, paired draws)"
                )
        if early_stop_state["stop_reason"] is None and row["U_gain"] < float(args.cond_stop_min_gain):
            early_stop_state["stop_reason"] = (
                f"unconditional gain fell below {args.cond_stop_min_gain:.2f} ({row['U_gain']:.3f})"
            )

    def do_epoch_end(epoch_num: int, phase: str, is_final: bool = False):
        """Checkpoint + eval/figures at the end of any epoch (either phase)."""
        _log_epoch_cost(epoch_num, phase)
        eff_save_every = 1 if is_cond_ft else args.save_every
        if eff_save_every > 0 and (epoch_num % eff_save_every == 0):
            ckpt_path = output_dir / f"ckpt_epoch_{epoch_num:04d}.pth"
            payload = {
                "epoch": epoch_num, "global_step": global_step,
                "phase": phase,
                "model_state_dict": _unwrap_model(flow).state_dict(),
                "ema_state_dict": flow_ema.state_dict(),
                "optimizer_G_state_dict": optimizer_G.state_dict(),
                "optimizer_D_state_dict": optimizer_D.state_dict(),
                "scaler_G_state_dict": scaler_G.state_dict(),
                "scaler_D_state_dict": scaler_D.state_dict(),
                "disc_state_dict": disc.state_dict(),
                "rng_state": _capture_rng_state(device),
                "args": vars(args), "input_shape": tuple(input_shape),
            }
            if scheduler_G is not None:
                payload["scheduler_G_state_dict"] = scheduler_G.state_dict()
            if scheduler_D is not None:
                payload["scheduler_D_state_dict"] = scheduler_D.state_dict()
            torch.save(payload, ckpt_path)
            torch.save(_unwrap_model(flow).state_dict(), output_dir / "ckpt.pth")
            torch.save(flow_ema.state_dict(), output_dir / "ckpt_ema.pth")
            print(f"Checkpoint saved: {ckpt_path}  (phase={phase})")

        if is_cond_ft and args.bench_every > 0 and ((epoch_num % args.bench_every == 0) or is_final):
            _run_micro_bench_and_check_stop(epoch_num)

        if args.eval_every > 0 and (epoch_num % args.eval_every == 0):
            _save_epoch_figures(epoch_num)
            try:
                _save_epoch_diagnostics(epoch_num)
            except Exception as e:
                print(f"diagnostics failed at epoch {epoch_num}: {e}")
        _reset_epoch_clock()

    def run_adversarial_epoch(epoch_idx: int, total_label: int):
        """One adversarial epoch. Mutates flow/disc/optimizers/EMA and the
        enclosing global_step. Returns nothing; updates nonlocal global_step."""
        nonlocal global_step
        flow.train()
        disc.train()
        pbar = tqdm(dataloader, desc=f"[adv] Epoch {epoch_idx + 1:3d}/{total_label}")
        for real_seed_imgs, real_seed_pids in pbar:
            step_t0 = time.perf_counter()
            real_seed_imgs = real_seed_imgs.to(device, non_blocking=True)
            real_seed_pids = real_seed_pids.to(device, non_blocking=True)
            B = real_seed_imgs.size(0)

            fake_term_jmasks = None
            real_clean_jmasks = None
            extra_g_losses = None
            uncond_count = None

            if is_cond_ft:
                cond_batch = sample_cond_batch(
                    batch_size=B, input_shape=input_shape, device=device, args=args,
                    epoch_idx=epoch_idx, real_planes_imgs=real_seed_imgs, real_planes_pids=real_seed_pids,
                    cache=cond_cache, base_teacher=base_teacher, sample_prior_fn=sample_prior_mixture,
                )
                with autocast(
                    device_type=device.type,
                    dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
                    enabled=(args.use_amp and device.type == "cuda"),
                ):
                    z_terminal_raw, step_velocities, loss_vel_tie = policy_generate_unrolled_cond(
                        args, flow, cond_batch, device, base_teacher=base_teacher,
                    )
                loss_given = loss_given_clamped_mse(
                    z_terminal_raw, cond_batch["x_known"], cond_batch["cond_mask"], cond_batch["cond_present"]
                )
                loss_cont = loss_continuation_band(
                    z_terminal_raw, cond_batch["cont_target"], cond_batch["cont_mask"]
                )
                extra_g_losses = {
                    "loss_given": (float(args.lambda_given), loss_given),
                    "loss_vel_tie": (float(args.lambda_vel_tie), loss_vel_tie),
                    "loss_cont_band": (float(args.lambda_cont_band) if args.cond_cont_band else 0.0, loss_cont),
                }
                # Paste given voxels on the terminal volume ONLY (conditioned samples only)
                cp_view = cond_batch["cond_present"].view(B, 1, 1, 1, 1)
                m_paste = cond_batch["cond_mask"] * cp_view
                z_terminal_pasted = m_paste * cond_batch["x_known"].to(dtype=z_terminal_raw.dtype) + (1.0 - m_paste) * z_terminal_raw
                z_terminal = z_terminal_raw
                z_init = cond_batch["x0"]
                c_field = cond_batch["c_field"]
                uncond_count = int(cond_batch["n_uncond"])
                inter_vols = torch.empty((0, *input_shape), device=device, dtype=z_terminal_raw.dtype)
                inter_t = torch.empty((0,), device=device, dtype=torch.float32)

                fake_term_slices, fake_term_pids, fake_term_jmasks = sample_slices_mask_aware(
                    volumes=z_terminal_pasted,
                    cond_mask=cond_batch["cond_mask"],
                    cond_present=cond_batch["cond_present"],
                    slices_per_sample=args.adv_slices_per_sample,
                    crossing_frac=0.5,
                    return_join_masks=bool(args.disc_join_channel),
                    strategy=args.adv_slice_strategy,
                )
                fake_inter_slices = fake_inter_t_s = fake_inter_pids = None
            else:
                # ---- Generate fake volumes (with gradient) ----
                with autocast(
                    device_type=device.type,
                    dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
                    enabled=(args.use_amp and device.type == "cuda"),
                ):
                    z_terminal, inter_vols, inter_t, step_velocities, z_init, c_field, prior_mode = policy_generate_unrolled(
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
            if args.disc_join_channel and fake_term_jmasks is not None:
                real_clean_jmasks = torch.zeros_like(real_clean_imgs)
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
                    real_clean_join_masks=real_clean_jmasks,
                    fake_terminal_join_masks=fake_term_jmasks,
                )

            # ---- G step ----
            should_log_grads = (args.grad_log_every > 0 and (global_step % args.grad_log_every == 0))
            disc.requires_grad_(False)   # the G step needs no critic weight gradients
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
                step_velocities=step_velocities,
                z_init_traj=z_init,
                z_terminal_traj=z_terminal,
                z_terminal_vol=z_terminal,   # full volumes for the diversity statistic
                c_field=c_field,             # injected DC field for the anchor
                uncond_count=uncond_count,
                extra_losses=extra_g_losses,
                fake_terminal_join_masks=fake_term_jmasks,
                log_grad_norms=should_log_grads,
                experiment=experiment,
                global_step=global_step,
            )
            disc.requires_grad_(True)

            # EMA (in cond fine-tune, update from step 0 with cond_ema_decay = 0.995)
            if is_cond_ft:
                update_ema(flow_ema, flow, float(args.cond_ema_decay))
            elif global_step >= args.ema_start_step:
                update_ema(flow_ema, flow, args.ema_decay)

            if scheduler_G: scheduler_G.step()
            if scheduler_D: scheduler_D.step()

            # Per-50-step console logging & non-fatal warnings in conditional fine-tune
            if is_cond_ft:
                lg_val = g_metrics.get("loss_given", 0.0)
                if global_step < 200:
                    warn_state["given_early"].append(lg_val)
                elif 1500 <= global_step <= 2000:
                    warn_state["given_late"].append(lg_val)
                if global_step >= 2000 and not warn_state["given_warned"] and warn_state["given_early"] and warn_state["given_late"]:
                    if float(np.mean(warn_state["given_late"])) >= float(np.mean(warn_state["given_early"])):
                        print(f"[WARNING step {global_step}] loss_given has not fallen after 2000 steps "
                              f"({np.mean(warn_state['given_early']):.4f} -> {np.mean(warn_state['given_late']):.4f})")
                    warn_state["given_warned"] = True
                warn_state["d_recent"].append(d_metrics["loss_D"])
                if len(warn_state["d_recent"]) > 50:
                    warn_state["d_recent"].pop(0)
                if global_step > 0 and (global_step % max(1, int(args.log_every)) == 0):
                    if len(warn_state["d_recent"]) >= 50 and float(np.mean(warn_state["d_recent"])) < 0.02:
                        print(f"[WARNING step {global_step}] critic loss collapsed near 0 "
                              f"(mean50={np.mean(warn_state['d_recent']):.4f})")
                    # Gradient norms per group (base, encoder, injections, input_cond)
                    gn_parts = []
                    for pg in optimizer_G.param_groups:
                        sq = sum(p.grad.detach().float().pow(2).sum().item() for p in pg["params"] if p.grad is not None)
                        gn_parts.append(f"{pg.get('name','g')}={math.sqrt(sq):.3f}")
                    step_dt = time.perf_counter() - step_t0
                    peak_gb = (torch.cuda.max_memory_allocated(device) / (1024 ** 3)) if device.type == "cuda" else 0.0
                    print(
                        f"[step {global_step:5d} | e{epoch_idx+1}/{total_label}] "
                        f"G={g_metrics['loss_G']:.3f} D={d_metrics['loss_D']:.3f} adv={g_metrics['loss_adv_term']:.3f} "
                        f"given={g_metrics.get('loss_given',0):.4f} vtie={g_metrics.get('loss_vel_tie',0):.4f} "
                        f"cont={g_metrics.get('loss_cont_band',0):.4f} sm={g_metrics['loss_smooth']:.4f} "
                        f"dc={g_metrics['loss_dc_anchor']:.5f} | grad({', '.join(gn_parts)}) "
                        f"| {step_dt:.2f}s/step | peak={peak_gb:.2f}GB",
                        flush=True,
                    )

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
                "train/loss_smooth": g_metrics["loss_smooth"],
                "train/loss_straight": g_metrics["loss_straight"],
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
        # end of run_adversarial_epoch

    # ---- Disk offload of the discriminator stack during reflow ----
    def _offload_disc_to_disk() -> Path:
        """Move disc + optimizer_D + scaler_D to CPU/disk and free VRAM."""
        offload_path = output_dir / "_disc_offload.pt"
        torch.save({
            "disc": disc.state_dict(),
            "optimizer_D": optimizer_D.state_dict(),
            "scaler_D": scaler_D.state_dict(),
        }, offload_path)
        disc.to("cpu")
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return offload_path

    def _reload_disc_from_disk(offload_path: Path):
        disc.to(device)
        obj = torch.load(offload_path, map_location=device)
        disc.load_state_dict(obj["disc"])
        optimizer_D.load_state_dict(obj["optimizer_D"])
        scaler_D.load_state_dict(obj["scaler_D"])
        try:
            offload_path.unlink()
        except Exception:
            pass

    def run_reflow_block(n_epochs: int, start_local_epoch: int, total_label: int,
                         global_epoch_at_start: int):
        """Run a contiguous block of reflow epochs. Offloads the disc, uses a
        fresh AdamW at reflow_lr, refreshes the buffer from the LIVE EMA every
        reflow_buffer_refresh_epochs, runs do_epoch_end after each epoch.
        Updates nonlocal global_step. Returns the global epoch after the block."""
        nonlocal global_step
        buffer_dir = output_dir / "reflow_buffer"
        offload_path = _offload_disc_to_disk()
        # Student starts from the teacher (the EMA), as in rectified flow; the raw
        # weights are otherwise a step ahead of the teacher they regress onto.
        # (Only at the start of a block: a run resumed inside the block keeps its student.)
        if getattr(args, "reflow_init_from_ema", False) and start_local_epoch == 0:
            _unwrap_model(flow).load_state_dict(flow_ema.state_dict())
        # Fresh optimizer + scaler for the reflow objective (do NOT reuse adv Adam state),
        # with a short linear warmup so the first Adam steps do not jolt the model.
        optimizer_R = torch.optim.AdamW(flow.parameters(), lr=args.reflow_lr, betas=(0.9, 0.99))
        scaler_R = GradScaler("cuda", enabled=(args.use_amp and device.type == "cuda"))
        scheduler_R = None
        if int(getattr(args, "reflow_warmup_steps", 0)) > 0:
            from torch.optim.lr_scheduler import LinearLR
            scheduler_R = LinearLR(optimizer_R, start_factor=0.1, total_iters=int(args.reflow_warmup_steps))
        # Target generator = a frozen copy of the current EMA.
        target_gen = copy.deepcopy(flow_ema).to(device)
        target_gen.requires_grad_(False); target_gen.eval()

        refresh = max(1, args.reflow_buffer_refresh_epochs)
        ge = global_epoch_at_start
        try:
            for le in range(start_local_epoch, n_epochs):
                # Refresh buffer at block start and every `refresh` epochs after,
                # always from the LIVE EMA (mini-iterated reflow).
                if (le == start_local_epoch) or (le % refresh == 0):
                    target_gen.load_state_dict(flow_ema.state_dict())
                    target_gen.eval()
                    print(f"[reflow] (re)generating buffer from EMA at local epoch {le}...")
                    if bool(getattr(args, "cond_reflow", False)):
                        n_sh = generate_cond_reflow_buffer(
                            args, target_gen, input_shape, device, buffer_dir,
                            real_iter=adv_real_iter, cache=cond_cache,
                            sample_prior_fn=sample_prior_mixture, next_real_fn=_next_real_batch_exact,
                        )
                        print(f"  wrote {n_sh} conditional fp16 shards")
                    else:
                        n_sh = generate_reflow_buffer(args, target_gen, input_shape, device, buffer_dir)
                        print(f"  wrote {n_sh} shards")
                        if args.reflow_reassign_pairs:
                            assign_stats = reassign_reflow_buffer(args, buffer_dir)
                            try:
                                experiment.log_metrics({f"reflow_assignment/{k}": v for k, v in assign_stats.items()},
                                                       step=global_step)
                            except Exception as e:
                                print(f"  reassignment metrics not logged: {e}")
                        else:
                            print("  source--endpoint reassignment disabled")
                if bool(getattr(args, "cond_reflow", False)):
                    global_step = reflow_cond_regression_epoch(
                        args, flow, flow_ema, optimizer_R, scaler_R,
                        buffer_dir, device, experiment, global_step,
                        update_ema_fn=update_ema, unwrap_fn=_unwrap_model,
                        scheduler_R=scheduler_R,
                    )
                else:
                    global_step = reflow_regression_epoch(
                        args, flow, flow_ema, optimizer_R, scaler_R,
                        buffer_dir, device, experiment, global_step,
                        scheduler_R=scheduler_R,
                    )
                ge += 1
                do_epoch_end(ge, phase="reflow")
        finally:
            del target_gen, optimizer_R, scaler_R, scheduler_R
            if device.type == "cuda":
                torch.cuda.empty_cache()
            _reload_disc_from_disk(offload_path)
        return ge

    # =================================================================
    # Cycle / phase planning  (block-alternation)
    # =================================================================
    def build_phase_plan():
        """Return a flat list of ('adv'|'reflow', count) blocks in order, plus
        the total epoch count. Plain training (no cycle) is a single adv block
        of length n_epochs."""
        if not args.use_reflow_cycle:
            return [("adv", args.n_epochs)], args.n_epochs
        plan = []
        for _ in range(args.num_cycles):
            plan.append(("adv", args.adv_epochs))
            plan.append(("reflow", args.reflow_epochs))
        total = sum(c for _, c in plan)
        return plan, total

    def locate_global_epoch(plan, ge: int):
        """Given a global epoch index `ge` already COMPLETED, return
        (block_idx, local_epoch_completed_in_block) telling where to resume."""
        acc = 0
        for bi, (_, count) in enumerate(plan):
            if ge < acc + count:
                return bi, ge - acc
            acc += count
        return len(plan), 0  # past the end

    phase_plan, total_epochs = build_phase_plan()

    # =================================================================
    # MAIN DRIVER (phase-aware, resume-aware)
    # =================================================================
    # `start_epoch` is the number of globally-COMPLETED epochs (from resume).
    completed = start_epoch
    start_block, start_local = locate_global_epoch(phase_plan, completed)
    if completed > 0:
        print(f"Resuming at global epoch {completed}: block {start_block} "
              f"({phase_plan[start_block][0] if start_block < len(phase_plan) else 'done'}), "
              f"local epoch {start_local}")

    global_epoch = completed
    _init_u_baseline()
    _reset_epoch_clock()
    for bi in range(start_block, len(phase_plan)):
        if early_stop_state["stop_reason"] is not None:
            print(f"[EARLY STOP] {early_stop_state['stop_reason']}")
            break
        phase, count = phase_plan[bi]
        local0 = start_local if bi == start_block else 0
        if phase == "adv":
            for le in range(local0, count):
                if early_stop_state["stop_reason"] is not None:
                    print(f"[EARLY STOP] {early_stop_state['stop_reason']}")
                    break
                run_adversarial_epoch(global_epoch, total_epochs)
                global_epoch += 1
                do_epoch_end(global_epoch, phase="adv", is_final=(global_epoch == total_epochs))
        else:  # reflow
            global_epoch = run_reflow_block(
                n_epochs=count, start_local_epoch=local0,
                total_label=total_epochs, global_epoch_at_start=global_epoch,
            )

    torch.save(_unwrap_model(flow).state_dict(), output_dir / "ckpt.pth")
    torch.save(flow_ema.state_dict(), output_dir / "ckpt_ema.pth")
    print(f"Final checkpoints saved to {output_dir}")


# =====================================================================
# Final-pass sampling (post-training)
# =====================================================================
def generate_samples_and_save_animation(args: ScriptArguments):
    if args.cond_finetune:
        args.cond = True
    output_dir = (
        Path(args.output_dir) / args.run_tag / "cfm" / args.dataset
        if args.run_tag
        else Path(args.output_dir) / "cfm" / args.dataset
    )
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

    flow = build_flow_from_args(args, input_shape, use_checkpoint=False).to(device)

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
    import sys as _sys
    parser = HfArgumentParser(ScriptArguments)
    script_args, *_ = parser.parse_args_into_dataclasses(args=_normalize_cli_argv(_sys.argv[1:]))
    if script_args.do_train:
        train(script_args)
    if script_args.do_sample:
        generate_samples_and_save_animation(script_args)
