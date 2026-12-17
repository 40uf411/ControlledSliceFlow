#!/usr/bin/env python3
"""Part A verification: U-Net memory and speed flags (--unet-fast).

Checks on a base checkpoint (or synthetic weights with --synthetic):
  0. Raw-velocity error per sub-flag: for EACH flag alone (and --unet-fast together), the
     relative L2 error ||v_fast - v_base|| / ||v_base|| at every network call of the
     midpoint sampler, both models evaluated on the SAME inputs (the base trajectory).
     PASS if the worst call is <= --vel-rel-tol. (Sign agreement alone hides velocity error.)
  1. Inference parity at 64^3 (base vs --unet-fast incl. 8^3 windowed attention):
     sign-flip rate (PASS <= 1e-3), porosity diff, max abs diff, time, peak VRAM.
  2. Inference parity at 128^3 (base vs fast-global: PASS <= 1e-3; also reports
     fast + 8^3 windowed attention cost & porosity at 128^3).
  3. 256^3 one-pass inference with all --unet-fast flags ON (fits/OOM, peak VRAM, time).
  4. Training benchmark: 100 steps at 64^3 with the real 8-step unrolled rollout
     (batch 6, gradient checkpointing, critic + generator steps), comparing
     current setup vs --unet-fast side by side: step time, peak memory, losses,
     and gradient norms.

Usage (workstation):
  python tools/check_unet_fast.py --ckpt outputs_bb/unet_base/cfm/p3D/export_e100/ckpt_ema.pth
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from flow_matching.models.backbones import build_flow, load_flow_from_checkpoint
from flow_matching.models.unet import configure_unet_fast
from flow_matching.discriminator import ConditionalDiscriminator2D


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Verify --unet-fast parity, 256^3 fit, and 100-step training cost.")
    p.add_argument("--ckpt", default=None, help="Path to base checkpoint (export or ckpt_epoch_*.pth)")
    p.add_argument("--synthetic", action="store_true", help="Use random weights (for CPU smoke testing)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--no-amp", action="store_true", help="Disable bf16 autocast")
    p.add_argument("--steps", type=int, default=4, help="Midpoint sampler steps (4 = 8 network calls)")
    p.add_argument("--sigma-dc", type=float, default=0.14)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--sizes", nargs="+", type=int, default=[64, 128], help="Parity test sizes")
    p.add_argument("--n-per-size", type=int, default=2, help="Volumes per parity size")
    p.add_argument("--skip-256", action="store_true", help="Skip 256^3 single-pass test")
    p.add_argument("--skip-train", action="store_true", help="Skip training step benchmark")
    p.add_argument("--train-steps", type=int, default=100, help="Training steps per config")
    p.add_argument("--train-batch", type=int, default=6, help="Training batch size")
    p.add_argument("--train-size", type=int, default=64, help="Training cube size")
    p.add_argument("--data-root", default=None, help="Optional real 2D slice dataset root for training bench")
    p.add_argument("--compile", action="store_true", help="Also enable torch.compile(mode='default')")
    p.add_argument("--sign-tol", type=float, default=1e-3, help="PASS threshold on sign-flip fraction")
    p.add_argument("--vel-rel-tol", type=float, default=1e-2,
                   help="PASS threshold on the worst per-call relative L2 velocity error (per sub-flag)")
    p.add_argument("--vel-n", type=int, default=2, help="Volumes per size for the velocity-error check")
    p.add_argument("--floor-mult", type=float, default=1.0,
                   help="A flag also passes if its error is <= floor-mult x the bf16-vs-fp32 error of the "
                        "base model itself (velocity per call, and sign_diff). 0 = absolute tolerances only.")
    p.add_argument("--out-json", default=None, help="Optional path to save JSON report")
    return p.parse_args(argv)


def _amp_ctx(device: torch.device, use_amp: bool):
    if use_amp and device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return nullcontext()


@torch.no_grad()
def sample_midpoint(model: torch.nn.Module, x0: torch.Tensor, steps: int, device: torch.device, use_amp: bool) -> torch.Tensor:
    x = x0.float().clone()
    dt = 1.0 / float(steps)
    B = x.shape[0]
    for k in range(steps):
        t = torch.full((B,), k * dt, device=device, dtype=torch.float32)
        with _amp_ctx(device, use_amp):
            v1 = model(t=t, x=x, y=None).float()
        xm = x + 0.5 * dt * v1
        tm = torch.full((B,), (k + 0.5) * dt, device=device, dtype=torch.float32)
        with _amp_ctx(device, use_amp):
            v2 = model(t=tm, x=xm, y=None).float()
        x = x + dt * v2
    return x


SUBFLAG_CONFIGS = (
    ("gn_bf16", dict(gn_bf16=True)),
    ("sdpa", dict(sdpa=True)),
    ("inplace_silu", dict(inplace_silu=True)),
    ("nonreentrant_ckpt", dict(nonreentrant_ckpt=True)),
    ("window_attn_8", dict(window_attn=8)),
    ("cast_after_out", dict(cast_after_out=True)),      # inference-only option, not in --unet-fast
    ("unet_fast", dict(unet_fast=True)),
)


@torch.no_grad()
def velocity_rel_errors(base: torch.nn.Module, fast: torch.nn.Module, x0: torch.Tensor, steps: int,
                        device: torch.device, use_amp: bool, fast_amp: bool | None = None) -> list[float]:
    """Relative L2 velocity error at each of the 2*steps midpoint calls, on the base trajectory.

    ``fast_amp`` overrides autocast for the second model only (``False`` = fp32 reference,
    used to measure the bf16-autocast noise floor of the base model itself).
    """
    x = x0.float().clone()
    dt = 1.0 / float(steps)
    B = x.shape[0]
    errs: list[float] = []
    amp_f = use_amp if fast_amp is None else fast_amp

    def _both(t, xin):
        with _amp_ctx(device, use_amp):
            vb = base(t=t, x=xin, y=None).float()
        with _amp_ctx(device, amp_f):
            vf = fast(t=t, x=xin.clone(), y=None).float()
        errs.append(float((vf - vb).norm() / vb.norm().clamp_min(1e-12)))
        return vb

    for k in range(steps):
        t = torch.full((B,), k * dt, device=device, dtype=torch.float32)
        v1 = _both(t, x)
        xm = x + 0.5 * dt * v1
        tm = torch.full((B,), (k + 0.5) * dt, device=device, dtype=torch.float32)
        v2 = _both(tm, xm)
        x = x + dt * v2
    return errs


def make_noise_and_c(S: int, seed: int, sigma_dc: float, device: torch.device) -> torch.Tensor:
    g = torch.Generator(device="cpu").manual_seed(seed)
    eps = torch.randn((1, 1, S, S, S), generator=g, dtype=torch.float32)
    c = float(torch.randn((1,), generator=g, dtype=torch.float32).item()) * sigma_dc
    return (eps + c).to(device)


def load_base(args, device: torch.device, size: int = 64):
    if not args.synthetic and not args.ckpt:
        sys.exit("ERROR: --ckpt is empty (is $CKPT_BASE set? run: source cond_ft_env.sh). "
                 "Pass --synthetic to test with random weights.")
    if args.synthetic:
        torch.manual_seed(0)
        model = build_flow((1, size, size, size), "unet_base", num_channels=48, num_res_blocks=2, use_checkpoint=False)
        # Zero-initialised layers (output conv, residual out-convs, attention proj_out) would make
        # the velocity identically 0 and every comparison trivially equal: randomise them.
        with torch.no_grad():
            for name, p in model.named_parameters():
                if p.dim() > 1 and float(p.abs().max()) == 0.0:
                    p.normal_(0.0, 0.05)
        return model.to(device).eval(), {"weights": "synthetic"}
    model, info = load_flow_from_checkpoint(args.ckpt, device=device, prefer_ema=True)
    return model, info


def run_inference_cfg(model: torch.nn.Module, S: int, n: int, args, device: torch.device, use_amp: bool):
    cuda = device.type == "cuda"
    outs, times = [], []
    if cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    for i in range(n):
        x0 = make_noise_and_c(S, args.seed + 100_000 + i, args.sigma_dc, device)
        if cuda:
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        y = sample_midpoint(model, x0, args.steps, device, use_amp)
        if cuda:
            torch.cuda.synchronize(device)
        times.append(time.perf_counter() - t0)
        outs.append(y[0, 0].cpu().numpy())
        del x0, y
    return {
        "vols": np.stack(outs),
        "time_s": float(np.mean(times[1:] or times)),
        "peak_alloc_gb": round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 3) if cuda else 0.0,
        "peak_res_gb": round(torch.cuda.max_memory_reserved(device) / (1024 ** 3), 3) if cuda else 0.0,
    }


def run_train_bench(args, base_sd: dict, fast_mode: bool, device: torch.device, use_amp: bool):
    import train as T

    S = int(args.train_size)
    B = int(args.train_batch)
    input_shape = (1, S, S, S)
    targs = T.ScriptArguments(
        batch_size=B,
        volume_size=S,
        use_amp=use_amp,
        unet_use_checkpoint=True,
        unet_fast=fast_mode,
        unet_compile=(fast_mode and args.compile),
    )

    torch.manual_seed(1234)
    np.random.seed(1234)
    flow = build_flow(input_shape, "unet_base", num_channels=48, num_res_blocks=2, use_checkpoint=True).to(device)
    flow.load_state_dict(base_sd, strict=True)
    if fast_mode:
        flow, fast_info = configure_unet_fast(flow, unet_fast=True, compile_model=args.compile)
    else:
        fast_info = {}

    disc = ConditionalDiscriminator2D(
        in_channels=1, base_channels=targs.disc_base_channels,
        channel_multipliers=targs.disc_channel_multipliers,
        timestep_embedding_dim=targs.disc_timestep_embedding_dim,
        timestep_model_dim=targs.disc_timestep_model_dim,
        plane_embedding_dim=targs.disc_plane_embedding_dim,
        cond_hidden_dim=targs.disc_cond_hidden_dim,
        num_planes=3, dropout=targs.disc_dropout, use_sn_D=targs.disc_use_sn,
    ).to(device)

    opt_G = torch.optim.AdamW(flow.parameters(), lr=targs.learning_rate, betas=(0.0, 0.99))
    opt_D = torch.optim.AdamW(disc.parameters(), lr=targs.disc_learning_rate, betas=(0.0, 0.99))
    scaler_G = torch.amp.GradScaler("cuda", enabled=(use_amp and device.type == "cuda"))
    scaler_D = torch.amp.GradScaler("cuda", enabled=(use_amp and device.type == "cuda"))

    real_iter = None
    if args.data_root and Path(args.data_root).is_dir():
        from flow_matching.datasets.image_datasets_p3D_ad import get_image_dataset, get_train_transform
        ds = get_image_dataset(
            "p3D", root=Path(args.data_root), train=True,
            transform=get_train_transform(horizontal_flip=True, crop_size=S),
            synthetic_length=max(500, args.train_steps * 48),
        )
        dl = torch.utils.data.DataLoader(ds, batch_size=48, shuffle=True, num_workers=0)
        real_iter = T._infinite_real_batches(dl)

    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    step_times, g_losses, d_losses, adv_losses, sm_losses, dc_losses = [], [], [], [], [], []
    g_gnorms, d_gnorms = [], []
    non_finite = 0

    for step in range(args.train_steps):
        if cuda:
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()

        with _amp_ctx(device, use_amp):
            z_term, inter_vols, inter_t, step_vels, z_init, c_field, _ = T.policy_generate_unrolled(
                targs, flow, B, input_shape, device,
            )

        fake_s, _, fake_pids = T.sample_slices_from_volumes_multiplane(
            targs, volumes=z_term, t_batch=torch.ones(B, device=device), device=device,
        )
        n_reals = fake_s.size(0)
        if real_iter is not None:
            real_imgs, real_pids = T._next_real_batch_exact(real_iter, n_reals, device)
        else:
            real_imgs = torch.where(torch.randn((n_reals, 1, S, S), device=device) < 0.25, -1.0, 1.0)
            real_pids = torch.randint(0, 3, (n_reals,), device=device)

        d_m = T.discriminator_train_step(
            targs, disc, opt_D, scaler_D,
            real_clean_slices=real_imgs, real_clean_pids=real_pids,
            fake_terminal_slices=fake_s, fake_terminal_pids=fake_pids,
            real_corr_slices=None, real_corr_t=None, real_corr_pids=None,
            fake_inter_slices=None, fake_inter_t=None, fake_inter_pids=None,
            global_step=step, device=device,
        )
        d_gn = math.sqrt(sum(p.grad.detach().float().pow(2).sum().item() for p in disc.parameters() if p.grad is not None))

        disc.requires_grad_(False)
        g_m = T.generator_train_step(
            targs, flow, disc, opt_G, scaler_G,
            fake_terminal_slices=fake_s, fake_terminal_pids=fake_pids,
            fake_inter_slices=None, fake_inter_t=None, fake_inter_pids=None,
            real_clean_slices=real_imgs, real_clean_pids=real_pids,
            device=device, step_velocities=step_vels, z_init_traj=z_init,
            z_terminal_traj=z_term, z_terminal_vol=z_term, c_field=c_field,
            log_grad_norms=False, global_step=step,
        )
        disc.requires_grad_(True)
        g_gn = math.sqrt(sum(p.grad.detach().float().pow(2).sum().item() for p in flow.parameters() if p.grad is not None))

        if cuda:
            torch.cuda.synchronize(device)
        dt = time.perf_counter() - t0
        step_times.append(dt)
        g_losses.append(g_m["loss_G"])
        d_losses.append(d_m["loss_D"])
        adv_losses.append(g_m["loss_adv_term"])
        sm_losses.append(g_m["loss_smooth"])
        dc_losses.append(g_m["loss_dc_anchor"])
        g_gnorms.append(g_gn)
        d_gnorms.append(d_gn)
        if not (math.isfinite(g_m["loss_G"]) and math.isfinite(d_m["loss_D"]) and math.isfinite(g_gn)):
            non_finite += 1

    warm = min(5, max(0, len(step_times) - 1))
    res = {
        "fast_mode": fast_mode,
        "fast_info": fast_info,
        "steps": args.train_steps,
        "non_finite": non_finite,
        "step_time_s": round(float(np.mean(step_times[warm:])), 4),
        "peak_alloc_gb": round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 3) if cuda else 0.0,
        "peak_res_gb": round(torch.cuda.max_memory_reserved(device) / (1024 ** 3), 3) if cuda else 0.0,
        "mean_loss_G": round(float(np.mean(g_losses)), 4),
        "mean_loss_D": round(float(np.mean(d_losses)), 4),
        "mean_loss_adv": round(float(np.mean(adv_losses)), 4),
        "mean_loss_smooth": round(float(np.mean(sm_losses)), 4),
        "mean_loss_dc_anchor": round(float(np.mean(dc_losses)), 6),
        "mean_grad_G": round(float(np.mean(g_gnorms)), 4),
        "mean_grad_D": round(float(np.mean(d_gnorms)), 4),
    }
    del flow, disc, opt_G, opt_D
    if cuda:
        torch.cuda.empty_cache()
    return res


def main(argv=None):
    args = parse_args(argv)
    device = torch.device(args.device)
    use_amp = not args.no_amp
    print(f"Device: {device} | bf16 AMP: {use_amp and device.type == 'cuda'} | ckpt: {args.ckpt or 'synthetic'}")

    base_model, info = load_base(args, device, size=args.train_size)
    base_sd = copy.deepcopy(base_model.state_dict())
    report = {"device": str(device), "ckpt": args.ckpt or "synthetic", "info": info, "parity": [], "size_256": None, "train": {}}
    all_pass = True
    report["velocity"] = []

    # ---- 0. Raw-velocity error per sub-flag (same inputs to both models) ----
    print(f"\n=== Raw-velocity relative L2 error per network call (midpoint-{args.steps}, "
          f"{args.vel_n} vols/size, tol {args.vel_rel_tol:.0e}) ===")
    amp_on = use_amp and device.type == "cuda"
    for S in args.sizes:
        m_base = copy.deepcopy(base_model).to(device).eval()
        # Noise floor: how far bf16 autocast alone moves the base model's velocity from fp32.
        floor = np.zeros(2 * args.steps)
        if amp_on:
            for i in range(args.vel_n):
                x0 = make_noise_and_c(S, args.seed + 100_000 + i, args.sigma_dc, device)
                floor = np.maximum(floor, velocity_rel_errors(m_base, m_base, x0, args.steps, device,
                                                              use_amp, fast_amp=False))
            report["velocity"].append({"size": S, "config": "floor_bf16_vs_fp32", "status": "REF",
                                       "worst_rel_err": float(floor.max()),
                                       "per_call_rel_err": [float(e) for e in floor]})
            calls = " ".join(f"{e:.1e}" for e in floor)
            print(f"  [REF ] {S}^3 {'floor bf16 vs fp32':18s} | worst={floor.max():.2e} | per call: {calls}")
        tol_call = np.maximum(args.vel_rel_tol, args.floor_mult * floor)
        for label, kw in SUBFLAG_CONFIGS:
            m_fast = copy.deepcopy(base_model).to(device).eval()
            m_fast, finfo = configure_unet_fast(m_fast, **kw)
            per_call = np.zeros(2 * args.steps)
            for i in range(args.vel_n):
                x0 = make_noise_and_c(S, args.seed + 100_000 + i, args.sigma_dc, device)
                per_call = np.maximum(per_call, velocity_rel_errors(m_base, m_fast, x0, args.steps, device, use_amp))
            del m_fast
            worst = float(per_call.max())
            # Windowed attention is identical to global only while the bottleneck is one window (64^3)
            windowed = ("window" in label or label == "unet_fast") and S > 64
            gated = not windowed
            ok = bool(np.all(per_call <= tol_call))
            ratio = float(np.max(per_call / np.maximum(floor, 1e-12))) if amp_on else float("nan")
            if gated and not ok:
                all_pass = False
            status = ("PASS" if ok else "FAIL") if gated else "INFO (windowed>64)"
            report["velocity"].append({"size": S, "config": label, "status": status, "worst_rel_err": worst,
                                       "worst_over_floor": ratio,
                                       "per_call_rel_err": [float(e) for e in per_call], "flags": finfo})
            calls = " ".join(f"{e:.1e}" for e in per_call)
            rtxt = f" | x floor {ratio:.2f}" if amp_on else ""
            print(f"  [{status}] {S}^3 {label:18s} | worst={worst:.2e}{rtxt} | per call: {calls}")
        del m_base

    # ---- 1 & 2. Inference parity at 64^3 and 128^3 ----
    print("\n=== Inference parity (midpoint-{}, {} vols/size) ===".format(args.steps, args.n_per_size))
    for S in args.sizes:
        m_base = copy.deepcopy(base_model).to(device).eval()
        ref = run_inference_cfg(m_base, S, args.n_per_size, args, device, use_amp)
        sign_floor = 0.0
        if amp_on:
            ref32 = run_inference_cfg(m_base, S, args.n_per_size, args, device, False)
            sign_floor = float(((ref32["vols"] < 0) != (ref["vols"] < 0)).mean())
            phi32 = float((ref32["vols"] < 0).mean())
            report["parity"].append({"size": S, "config": "floor_bf16_vs_fp32", "status": "REF",
                                     "sign_diff": sign_floor, "phi_fp32": phi32,
                                     "phi_bf16": float((ref["vols"] < 0).mean())})
            print(f"  [REF ] {S}^3 {'floor bf16 vs fp32':16s} | sign_diff={sign_floor:.2e} "
                  f"| phi fp32 {phi32:.4f} vs bf16 {float((ref['vols'] < 0).mean()):.4f}")
            del ref32
        sign_tol_S = max(args.sign_tol, args.floor_mult * sign_floor)
        del m_base

        # Exact-equivalent fast flags (at 64^3 window_attn=8 IS identical to global;
        # at 128^3 test global first for exact parity, then window_attn=8 separately).
        cfgs_to_run = [("unet_fast", dict(unet_fast=True, compile_model=args.compile))]
        if S > 64:
            cfgs_to_run = [
                ("unet_fast_global", dict(unet_fast=True, window_attn=0, compile_model=args.compile)),
                ("unet_fast_win8", dict(unet_fast=True, compile_model=args.compile)),
            ]

        for label, kw in cfgs_to_run:
            m_fast = copy.deepcopy(base_model).to(device).eval()
            m_fast, finfo = configure_unet_fast(m_fast, **kw)
            out = run_inference_cfg(m_fast, S, args.n_per_size, args, device, use_amp)
            del m_fast

            sign_diff = float(((out["vols"] < 0) != (ref["vols"] < 0)).mean())
            max_abs = float(np.abs(out["vols"] - ref["vols"]).max())
            phi_ref = float((ref["vols"] < 0).mean())
            phi_fast = float((out["vols"] < 0).mean())
            phi_diff = phi_fast - phi_ref
            is_gated = not (S > 64 and label == "unet_fast_win8")
            passed = (sign_diff <= sign_tol_S) if is_gated else True
            if is_gated and not passed:
                all_pass = False
            status = ("PASS" if passed else "FAIL") if is_gated else "INFO (windowed>64)"
            row = {
                "size": S, "config": label, "status": status,
                "sign_diff": sign_diff, "max_abs_diff": max_abs,
                "phi_fast": phi_fast, "phi_ref": phi_ref, "phi_diff": phi_diff,
                "time_base_s": round(ref["time_s"], 3), "time_fast_s": round(out["time_s"], 3),
                "peak_base_gb": ref["peak_alloc_gb"], "peak_fast_gb": out["peak_alloc_gb"],
                "peak_fast_res_gb": out["peak_res_gb"], "flags": finfo,
            }
            report["parity"].append(row)
            print(
                f"  [{status}] {S}^3 {label:16s} | sign_diff={sign_diff:.2e} (tol {sign_tol_S:.2e}) "
                f"| d_phi={phi_diff:+.4f} ({phi_fast:.4f} vs {phi_ref:.4f}) "
                f"| time {out['time_s']:.2f}s vs {ref['time_s']:.2f}s "
                f"| peak {out['peak_alloc_gb']:.2f} GB vs {ref['peak_alloc_gb']:.2f} GB"
            )

    # ---- 3. 256^3 single pass with all --unet-fast flags ----
    if not args.skip_256:
        print("\n=== 256^3 single-pass test (--unet-fast, all flags incl. 8^3 window attn) ===")
        m_256 = copy.deepcopy(base_model).to(device).eval()
        m_256, finfo_256 = configure_unet_fast(m_256, unet_fast=True, compile_model=args.compile)
        try:
            out256 = run_inference_cfg(m_256, 256, 1, args, device, use_amp)
            phi256 = float((out256["vols"] < 0).mean())
            report["size_256"] = {
                "status": "FITS", "time_s": round(out256["time_s"], 2),
                "peak_alloc_gb": out256["peak_alloc_gb"], "peak_res_gb": out256["peak_res_gb"],
                "porosity": round(phi256, 4), "flags": finfo_256,
            }
            print(f"  [FITS] 256^3 | time={out256['time_s']:.2f}s | peak_alloc={out256['peak_alloc_gb']:.2f} GB "
                  f"(res {out256['peak_res_gb']:.2f} GB) | phi={phi256:.4f}")
        except RuntimeError as e:
            report["size_256"] = {"status": "OOM/ERROR", "error": str(e).splitlines()[0][:200]}
            print(f"  [OOM/ERROR] 256^3 | {report['size_256']['error']}")
        finally:
            del m_256
            if device.type == "cuda":
                torch.cuda.empty_cache()

    # ---- 4. 100 training steps side by side ----
    if not args.skip_train:
        print(f"\n=== Training benchmark ({args.train_steps} steps, batch={args.train_batch}, {args.train_size}^3, unrolled 8 steps) ===")
        t_base = run_train_bench(args, base_sd, fast_mode=False, device=device, use_amp=use_amp)
        t_fast = run_train_bench(args, base_sd, fast_mode=True, device=device, use_amp=use_amp)
        report["train"] = {"base": t_base, "unet_fast": t_fast}
        if t_fast["non_finite"] > 0:
            all_pass = False
        print(f"  base      | {t_base['step_time_s']:.3f} s/step | peak {t_base['peak_alloc_gb']:.2f} GB (res {t_base['peak_res_gb']:.2f}) "
              f"| loss_G={t_base['mean_loss_G']:.4f} loss_D={t_base['mean_loss_D']:.4f} "
              f"| grad_G={t_base['mean_grad_G']:.3f} grad_D={t_base['mean_grad_D']:.3f} | non_finite={t_base['non_finite']}")
        print(f"  unet_fast | {t_fast['step_time_s']:.3f} s/step | peak {t_fast['peak_alloc_gb']:.2f} GB (res {t_fast['peak_res_gb']:.2f}) "
              f"| loss_G={t_fast['mean_loss_G']:.4f} loss_D={t_fast['mean_loss_D']:.4f} "
              f"| grad_G={t_fast['mean_grad_G']:.3f} grad_D={t_fast['mean_grad_D']:.3f} | non_finite={t_fast['non_finite']}")
        if t_base["step_time_s"] > 0:
            print(f"  speedup   | {t_base['step_time_s'] / max(t_fast['step_time_s'], 1e-6):.2f}x | "
                  f"memory delta: {t_fast['peak_alloc_gb'] - t_base['peak_alloc_gb']:+.2f} GB")

    verdict = "PASS" if all_pass else "FAIL"
    report["verdict"] = verdict
    print(f"\nOVERALL: {verdict}")
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved {args.out_json}")
    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
