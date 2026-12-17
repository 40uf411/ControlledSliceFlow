#!/usr/bin/env python3
"""Part C verification: 100-step conditional fine-tune smoke test + save/resume check.

Runs from a base checkpoint (or --synthetic on CPU) at batch 6 with all Part C features ON:
  - stratified batch (2 uncond + 4 cond: real 2D planes + slab/L/corner),
  - mask-aware critic slice sampler (no wholly-given fake slices),
  - L_given (0.3), L_vel_tie (1.0), L_cont_band (0.1), L_dc_anchor on uncond only,
  - differential LRs (base 0.25x, encoder/injections/input_cond 1x with wd=0), EMA 0.995.

Checks:
  1. All losses finite across all steps;
  2. Finite, non-zero gradients on every parameter group (base, encoder, injections, input_cond);
  3. Peak GPU memory < 34.0 GB (on CUDA);
  4. loss_given falls (last 25% of steps < first 25% of steps);
  5. loss_vel_tie stays small (< 0.25 at end of smoke);
  6. Save checkpoint after N steps, run 20 more steps, resume from saved checkpoint and verify
     loss continues smoothly with finite values.

Timing (printed, not gated): seconds per conditional step against an unconditional step of the
same model (base-training step: unrolled rollout + stratified slices + D and G steps), with a
breakdown of the conditional-only work, and the projected hours for --n-epochs epochs.
If the conditional step is > 20% slower, the breakdown shows where the time goes.

Usage (workstation):
  python tools/smoke_cond.py --ckpt outputs_bb/unet_base/cfm/p3D/export_e90/ckpt_ema.pth \
      --init-disc-ckpt outputs_bb/unet_base/cfm/p3D/ckpt_epoch_0100.pth \
      --data-root /export/home/aaouf/workspace/images/carbonate_dataset \
      --cond-cache cond_cache_e90 --unet-fast
"""
from __future__ import annotations

import argparse
import copy
import math
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from torch.amp import autocast, GradScaler

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from flow_matching.models.backbones import apply_unet_fast_from_args, build_flow, load_flow_from_checkpoint
from flow_matching.models.unet import load_base_into_cond_model
from flow_matching.discriminator import ConditionalDiscriminator2D
from flow_matching.cond_training import (
    CondVolumeCache,
    loss_continuation_band,
    loss_given_clamped_mse,
    sample_cond_batch,
    sample_slices_mask_aware,
)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="100-step + save/resume smoke test for conditional fine-tune.")
    p.add_argument("--ckpt", default=None, help="Base checkpoint path")
    p.add_argument("--init-disc-ckpt", default=None, help="Optional full ckpt containing disc_state_dict")
    p.add_argument("--data-root", default=None, help="2D training images folder (optional; synthetic binary planes if omitted)")
    p.add_argument("--cond-cache", default=None, help="Cache dir from tools/build_cond_cache.py (optional)")
    p.add_argument("--synthetic", action="store_true", help="Random weights (CPU CI test)")
    p.add_argument("--unet-fast", action="store_true", help="Enable --unet-fast")
    p.add_argument("--steps", type=int, default=100, help="Primary smoke steps before checkpoint save")
    p.add_argument("--extra-steps", type=int, default=20, help="Extra steps after save before resume check")
    p.add_argument("--resume-steps", type=int, default=5, help="Steps to run after resuming from saved ckpt")
    p.add_argument("--batch", type=int, default=6, help="Stratified batch size (2 uncond + 4 cond)")
    p.add_argument("--size", type=int, default=64, help="Cube size (64 on GPU, 32 on CPU)")
    p.add_argument("--unroll-steps", type=int, default=8)
    p.add_argument("--mem-limit-gb", type=float, default=34.0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--uncond-steps", type=int, default=12, help="Unconditional steps timed for comparison (0 = skip)")
    p.add_argument("--n-epochs", type=int, default=6, help="Epochs for the projected run time")
    p.add_argument("--steps-per-epoch", type=int, default=0,
                   help="Steps per epoch for the projection (0 = synthetic_length // batch, as train.py)")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if not args.synthetic and not args.ckpt:
        sys.exit("ERROR: --ckpt is empty (is $CKPT_BASE set? run: source cond_ft_env.sh). "
                 "Pass --synthetic to test with random weights.")
    import train as T

    device = torch.device(args.device)
    use_amp = (not args.no_amp) and (device.type == "cuda")
    S = int(args.size)
    B = int(args.batch)
    input_shape = (1, S, S, S)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    targs = T.ScriptArguments(
        batch_size=B,
        volume_size=S,
        unroll_steps=args.unroll_steps,
        unroll_dt=1.0 / float(args.unroll_steps),
        use_amp=use_amp,
        unet_use_checkpoint=True,
        unet_fast=args.unet_fast,
        cond=True,
        cond_finetune=True,
        run_tag="smoke_cond",
        init_ckpt=args.ckpt or "<synthetic>",
        disable_comet=True,
    )
    T.apply_cond_finetune_policy(targs)   # same pinned settings as train.py --cond-finetune

    # Build base teacher + conditional flow + EMA + critic
    flow = build_flow(input_shape, "unet_base", num_channels=48, num_res_blocks=2,
                      use_checkpoint=True, use_cond=True).to(device)
    base_teacher = build_flow(input_shape, "unet_base", num_channels=48, num_res_blocks=2,
                              use_checkpoint=False, use_cond=False).to(device)
    disc = ConditionalDiscriminator2D(
        in_channels=1, base_channels=targs.disc_base_channels,
        channel_multipliers=targs.disc_channel_multipliers,
        timestep_embedding_dim=targs.disc_timestep_embedding_dim,
        timestep_model_dim=targs.disc_timestep_model_dim,
        plane_embedding_dim=targs.disc_plane_embedding_dim,
        cond_hidden_dim=targs.disc_cond_hidden_dim, num_planes=3,
        dropout=targs.disc_dropout, use_sn_D=targs.disc_use_sn,
    ).to(device)

    if args.ckpt and not args.synthetic:
        obj = torch.load(Path(args.ckpt), map_location=device, weights_only=False)
        if isinstance(obj, dict) and any(k in obj for k in ("ema_state_dict", "model_state_dict", "state_dict")):
            base_sd = obj.get("ema_state_dict") or obj.get("model_state_dict") or obj.get("state_dict")
            disc_sd = obj.get("disc_state_dict")
        else:
            base_sd, disc_sd = obj, None
        load_base_into_cond_model(flow, base_sd, verbose=True)
        base_teacher.load_state_dict(base_sd, strict=True)
        if disc_sd is None and args.init_disc_ckpt:
            d_obj = torch.load(Path(args.init_disc_ckpt), map_location=device, weights_only=False)
            disc_sd = d_obj.get("disc_state_dict") if isinstance(d_obj, dict) else d_obj
        if disc_sd is not None:
            T._load_disc_state(disc, disc_sd, verbose=True)
    else:
        with torch.no_grad():
            for p in base_teacher.out[-1].parameters():
                p.normal_(0.0, 0.05)
        load_base_into_cond_model(flow, base_teacher.state_dict(), verbose=True)

    if args.unet_fast:
        flow, finfo = apply_unet_fast_from_args(flow, targs, allow_compile=False)
        base_teacher, _ = apply_unet_fast_from_args(base_teacher, targs, allow_compile=False)
        print(f"Applied --unet-fast: {finfo}")

    base_teacher.requires_grad_(False).eval()
    flow_ema = copy.deepcopy(flow).requires_grad_(False).eval()

    pg_map = flow.split_cond_parameters()
    param_groups = [
        {"name": "base", "params": pg_map["base"], "lr": targs.learning_rate * targs.cond_base_lr_mult, "weight_decay": 0.01},
        {"name": "encoder", "params": pg_map["encoder"], "lr": targs.learning_rate, "weight_decay": 0.0},
        {"name": "injections", "params": pg_map["injections"], "lr": targs.learning_rate, "weight_decay": 0.0},
        {"name": "input_cond", "params": pg_map["input_cond"], "lr": targs.learning_rate, "weight_decay": 0.0},
    ]
    opt_G = torch.optim.AdamW(param_groups, betas=(0.0, 0.99))
    opt_D = torch.optim.AdamW(disc.parameters(), lr=targs.disc_learning_rate, betas=(0.0, 0.99))
    scaler_G = GradScaler("cuda", enabled=use_amp)
    scaler_D = GradScaler("cuda", enabled=use_amp)

    cache = CondVolumeCache(args.cond_cache) if args.cond_cache else None
    real_iter = None
    if args.data_root and Path(args.data_root).is_dir():
        from flow_matching.datasets.image_datasets_p3D_ad import get_image_dataset, get_train_transform
        ds = get_image_dataset(
            "p3D", root=Path(args.data_root), train=True,
            transform=get_train_transform(horizontal_flip=True, crop_size=S),
            synthetic_length=max(500, (args.steps + args.extra_steps + 20) * 64),
        )
        dl = torch.utils.data.DataLoader(ds, batch_size=48, shuffle=True, num_workers=0)
        real_iter = T._infinite_real_batches(dl)

    def fetch_reals(n: int):
        if real_iter is not None:
            return T._next_real_batch_exact(real_iter, n, device)
        imgs = torch.where(torch.randn((n, 1, S, S), device=device) < 0.25, -1.0, 1.0)
        pids = torch.randint(0, 3, (n,), device=device)
        return imgs, pids

    cuda = device.type == "cuda"

    def _sync():
        if cuda:
            torch.cuda.synchronize(device)

    timing = {"batch": [], "slices": [], "total": []}

    def run_one_step(step_i: int, epoch_i: int = 1):
        _sync(); t_start = time.perf_counter()
        r_seed_imgs, r_seed_pids = fetch_reals(B)
        cb = sample_cond_batch(
            batch_size=B, input_shape=input_shape, device=device, args=targs, epoch_idx=epoch_i,
            real_planes_imgs=r_seed_imgs, real_planes_pids=r_seed_pids, cache=cache,
            base_teacher=base_teacher, sample_prior_fn=T.sample_prior_mixture,
        )
        _sync(); t_batch = time.perf_counter()
        with autocast(device_type=device.type, dtype=torch.bfloat16 if device.type == "cuda" else torch.float32, enabled=use_amp):
            z_raw, step_vels, l_vtie = T.policy_generate_unrolled_cond(targs, flow, cb, device, base_teacher=base_teacher)
        l_given = loss_given_clamped_mse(z_raw, cb["x_known"], cb["cond_mask"], cb["cond_present"])
        l_cont = loss_continuation_band(z_raw, cb["cont_target"], cb["cont_mask"])
        m_paste = cb["cond_mask"] * cb["cond_present"].view(B, 1, 1, 1, 1)
        z_pasted = m_paste * cb["x_known"].to(dtype=z_raw.dtype) + (1.0 - m_paste) * z_raw

        _sync(); t_s0 = time.perf_counter()
        fake_s, fake_pids, _ = sample_slices_mask_aware(
            volumes=z_pasted, cond_mask=cb["cond_mask"], cond_present=cb["cond_present"],
            slices_per_sample=targs.adv_slices_per_sample, crossing_frac=0.5,
            strategy=targs.adv_slice_strategy,
        )
        _sync(); t_s1 = time.perf_counter()
        real_imgs, real_pids = fetch_reals(fake_s.size(0))
        d_m = T.discriminator_train_step(
            targs, disc, opt_D, scaler_D,
            real_clean_slices=real_imgs, real_clean_pids=real_pids,
            fake_terminal_slices=fake_s, fake_terminal_pids=fake_pids,
            real_corr_slices=None, real_corr_t=None, real_corr_pids=None,
            fake_inter_slices=None, fake_inter_t=None, fake_inter_pids=None,
            global_step=step_i, device=device,
        )
        disc.requires_grad_(False)
        g_m = T.generator_train_step(
            targs, flow, disc, opt_G, scaler_G,
            fake_terminal_slices=fake_s, fake_terminal_pids=fake_pids,
            fake_inter_slices=None, fake_inter_t=None, fake_inter_pids=None,
            real_clean_slices=real_imgs, real_clean_pids=real_pids,
            device=device, step_velocities=step_vels, z_init_traj=cb["x0"],
            z_terminal_traj=z_raw, z_terminal_vol=z_raw, c_field=cb["c_field"],
            uncond_count=int(cb["n_uncond"]),
            extra_losses={
                "loss_given": (targs.lambda_given, l_given),
                "loss_vel_tie": (targs.lambda_vel_tie, l_vtie),
                "loss_cont_band": (targs.lambda_cont_band, l_cont),
            },
            global_step=step_i,
        )
        disc.requires_grad_(True)
        T.update_ema(flow_ema, flow, targs.cond_ema_decay)
        _sync(); t_end = time.perf_counter()
        timing["batch"].append(t_batch - t_start)
        timing["slices"].append(t_s1 - t_s0)
        timing["total"].append(t_end - t_start)

        gn = {}
        for pg in opt_G.param_groups:
            sq = sum(p.grad.detach().float().pow(2).sum().item() for p in pg["params"] if p.grad is not None)
            gn[pg["name"]] = math.sqrt(sq)
        return g_m, d_m, gn

    def time_uncond_steps(n: int) -> float:
        """Mean s/step of an unconditional base-training step on copies of the same model."""
        if n <= 0:
            return float("nan")
        f_u = copy.deepcopy(flow)
        d_u = copy.deepcopy(disc)
        o_g = torch.optim.AdamW(f_u.parameters(), lr=targs.learning_rate, betas=(0.0, 0.99))
        o_d = torch.optim.AdamW(d_u.parameters(), lr=targs.disc_learning_rate, betas=(0.0, 0.99))
        s_g = GradScaler("cuda", enabled=use_amp)
        s_d = GradScaler("cuda", enabled=use_amp)
        times = []
        for i in range(n):
            _sync(); ts = time.perf_counter()
            with autocast(device_type=device.type, dtype=torch.bfloat16 if cuda else torch.float32, enabled=use_amp):
                z_t, _iv, _it, s_vels, z_i, c_f, _pm = T.policy_generate_unrolled(targs, f_u, B, input_shape, device)
            f_s, _ft, f_p = T.sample_slices_from_volumes_multiplane(
                targs, volumes=z_t, t_batch=torch.ones(B, device=device), device=device)
            r_i, r_p = fetch_reals(f_s.size(0))
            T.discriminator_train_step(
                targs, d_u, o_d, s_d, real_clean_slices=r_i, real_clean_pids=r_p,
                fake_terminal_slices=f_s, fake_terminal_pids=f_p,
                real_corr_slices=None, real_corr_t=None, real_corr_pids=None,
                fake_inter_slices=None, fake_inter_t=None, fake_inter_pids=None,
                global_step=i, device=device)
            d_u.requires_grad_(False)
            T.generator_train_step(
                targs, f_u, d_u, o_g, s_g, fake_terminal_slices=f_s, fake_terminal_pids=f_p,
                fake_inter_slices=None, fake_inter_t=None, fake_inter_pids=None,
                real_clean_slices=r_i, real_clean_pids=r_p, device=device, step_velocities=s_vels,
                z_init_traj=z_i, z_terminal_traj=z_t, z_terminal_vol=z_t, c_field=c_f, global_step=i)
            d_u.requires_grad_(True)
            _sync(); times.append(time.perf_counter() - ts)
        del f_u, d_u, o_g, o_d
        if cuda:
            torch.cuda.empty_cache()
        warm = min(2, max(0, len(times) - 1))
        return float(np.mean(times[warm:]))

    print(f"=== Timing {args.uncond_steps} unconditional steps of the same model (reference) ===")
    uncond_step = time_uncond_steps(args.uncond_steps)

    if cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.perf_counter()
    hist_given, hist_vtie, hist_G = [], [], []
    non_finite = 0
    seen_nonzero_grad = {k: False for k in ("base", "encoder", "injections", "input_cond")}

    print(f"=== Running {args.steps} smoke steps (batch={B}, size={S}^3, unroll={args.unroll_steps}, device={device}) ===")
    for step in range(args.steps):
        g_m, d_m, gn = run_one_step(step, epoch_i=0 if step < args.steps // 2 else 1)
        hist_given.append(g_m["loss_given"])
        hist_vtie.append(g_m["loss_vel_tie"])
        hist_G.append(g_m["loss_G"])
        for k, v in gn.items():
            if not math.isfinite(v):
                non_finite += 1
            elif v > 0.0:
                seen_nonzero_grad[k] = True
        if not (math.isfinite(g_m["loss_G"]) and math.isfinite(d_m["loss_D"]) and math.isfinite(g_m["loss_given"])):
            non_finite += 1
        if (step + 1) % max(1, min(25, args.steps // 4)) == 0 or step == 0:
            pk = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if cuda else 0.0
            print(f"  step {step+1:3d}/{args.steps} | G={g_m['loss_G']:.3f} D={d_m['loss_D']:.3f} "
                  f"given={g_m['loss_given']:.4f} vtie={g_m['loss_vel_tie']:.4f} cont={g_m['loss_cont_band']:.4f} "
                  f"| grads(base={gn['base']:.3f}, enc={gn['encoder']:.3f}, inj={gn['injections']:.3f}, inp={gn['input_cond']:.3f}) "
                  f"| peak={pk:.2f}GB", flush=True)

    warm = min(2, max(0, len(timing["total"]) - 1))
    step_time = float(np.mean(timing["total"][warm:args.steps]))
    t_batch_mean = float(np.mean(timing["batch"][warm:args.steps]))
    t_slices_mean = float(np.mean(timing["slices"][warm:args.steps]))
    peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3) if cuda else 0.0

    # Save checkpoint at step N, run extra_steps, then resume from step N and verify continuity
    with tempfile.TemporaryDirectory() as td:
        ckpt_p = Path(td) / "smoke_step100.pth"
        torch.save({
            "epoch": 1, "global_step": args.steps,
            "model_state_dict": flow.state_dict(),
            "ema_state_dict": flow_ema.state_dict(),
            "disc_state_dict": disc.state_dict(),
            "optimizer_G_state_dict": opt_G.state_dict(),
            "optimizer_D_state_dict": opt_D.state_dict(),
            "scaler_G_state_dict": scaler_G.state_dict(),
            "scaler_D_state_dict": scaler_D.state_dict(),
            "rng_state": T._capture_rng_state(device),
        }, ckpt_p)

        post_save_losses = []
        for s in range(args.extra_steps):
            gm, _, _ = run_one_step(args.steps + s, epoch_i=1)
            post_save_losses.append(gm["loss_given"])

        # Resume from ckpt_p and verify continuity
        T._load_checkpoint_maybe(
            ckpt_p, flow, device, opt_G, disc, opt_D, flow_ema,
            scaler_G=scaler_G, scaler_D=scaler_D, restore_rng=True,
        )
        resumed_losses = []
        for s in range(args.resume_steps):
            gm, dm, _ = run_one_step(args.steps + s, epoch_i=1)
            if not (math.isfinite(gm["loss_G"]) and math.isfinite(dm["loss_D"])):
                non_finite += 1
            resumed_losses.append(gm["loss_given"])

    q = max(1, len(hist_given) // 4)
    given_start = float(np.mean(hist_given[:q]))
    given_end = float(np.mean(hist_given[-q:]))
    vtie_end = float(np.mean(hist_vtie[-q:]))
    resume_ok = (len(resumed_losses) == args.resume_steps) and all(math.isfinite(v) for v in resumed_losses)
    # With RNG restored, first resumed step should closely match first post-save step
    resume_diff = abs(resumed_losses[0] - post_save_losses[0]) if (resumed_losses and post_save_losses) else 0.0

    checks = [
        ("all losses & grads finite", non_finite == 0, f"non_finite={non_finite}"),
        ("every param group receives non-zero grad", all(seen_nonzero_grad.values()), str(seen_nonzero_grad)),
        (f"peak VRAM < {args.mem_limit_gb:.1f} GB", (not cuda) or (peak_gb < args.mem_limit_gb), f"peak={peak_gb:.2f} GB"),
        ("loss_given falls over smoke run", (args.steps < 10) or (given_end < given_start), f"{given_start:.4f} -> {given_end:.4f}"),
        ("loss_vel_tie stays small (< 0.25)", vtie_end < 0.25, f"end={vtie_end:.4f}"),
        ("save -> extra steps -> resume continues", resume_ok, f"first_step_diff={resume_diff:.2e}, resumed={resumed_losses[:3]}"),
    ]
    all_pass = True
    spe = int(args.steps_per_epoch) or int(targs.synthetic_length) // B
    h_epoch = step_time * spe / 3600.0
    print(f"\n=== Timing ===")
    print(f"  conditional step   : {step_time:.2f} s/step "
          f"(cond batch build {t_batch_mean:.2f} s incl. base rollouts for continuation band, "
          f"mask-aware slicing {t_slices_mean:.3f} s)")
    if math.isfinite(uncond_step) and uncond_step > 0:
        ratio = step_time / uncond_step
        print(f"  unconditional step : {uncond_step:.2f} s/step  ->  conditional is {ratio:.2f}x "
              f"({(ratio - 1.0):+.0%})" + ("  ** > +20%: see breakdown above **" if ratio > 1.20 else ""))
    print(f"  projection         : {spe} steps/epoch -> {h_epoch:.2f} h/epoch -> "
          f"{h_epoch * args.n_epochs:.1f} h for {args.n_epochs} epochs "
          f"(+ micro-benchmarks, ~1-2 min each)")
    print(f"\n=== Smoke summary ===")
    for name, ok, det in checks:
        if not ok:
            all_pass = False
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:42s} | {det}")
    print(f"\nOVERALL: {'PASS' if all_pass else 'FAIL'}")
    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
