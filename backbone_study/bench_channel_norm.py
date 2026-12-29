#!/usr/bin/env python
"""Parity test and 64^3 / 128^3 / 256^3 speed + peak-VRAM benchmark for
ChannelNorm ('legacy' vs 'chunked' fused bf16) on Arm B (unet_local).

Checks:
  1. Parity on B_e60 (or --synthetic on CPU) at 64^3:
     - single forward call max abs diff and RMS diff;
     - full 8-call midpoint-4 rollout (x0 = eps + c): max abs diff, mean abs diff,
       and exact voxel flip rate ((x_a < 0) != (x_b < 0)).
  2. Speed and peak VRAM at 64^3, 128^3, 256^3 (batch 1, bf16 autocast, no_grad),
     catching OOM cleanly for 'legacy' at 256^3 and recording 'chunked' peak GB.

Usage (workstation; 256^3 takes ~17-20 GB, so run AFTER A training finishes;
64^3 parity alone takes <3 GB and can run next to training with --sizes 64):
    python backbone_study/bench_channel_norm.py \
        --ckpt outputs_bb/unet_local/cfm/p3D/export_e60/ckpt.pth \
        --sizes 64 128 256 --out runs/bench_channel_norm.json

CPU quick check:
    python backbone_study/bench_channel_norm.py --synthetic --sizes 16 32
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from flow_matching.models.backbones import (  # noqa: E402
    build_flow,
    load_flow_from_checkpoint,
    set_channel_norm_impl,
)


def _sync(device: torch.device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def _midpoint4(model, x0: torch.Tensor, amp_ctx, steps: int = 4) -> torch.Tensor:
    B = x0.shape[0]
    device = x0.device
    x = x0.float()
    dt = 1.0 / steps
    for k in range(steps):
        t = k * dt
        with amp_ctx():
            v = model(t=torch.full((B,), t, device=device), x=x, y=None).float()
        xm = x + 0.5 * dt * v
        with amp_ctx():
            vm = model(t=torch.full((B,), t + 0.5 * dt, device=device), x=xm, y=None).float()
        x = x + dt * vm
    return x


def _load_or_build(args, device: torch.device):
    if args.synthetic:
        m = build_flow((1, 64, 64, 64), "unet_local", num_channels=args.width, num_res_blocks=args.res_blocks,
                       norm="layer", bottleneck_attn=False, padding_mode="zeros").to(device).eval()
        g = torch.Generator(device="cpu").manual_seed(0)
        with torch.no_grad():
            for p in m.parameters():
                p.add_(torch.randn(p.shape, generator=g).to(device) * 0.03)
        return m, {"backbone": "unet_local (synthetic)", "ckpt_sigma_dc": 0.14}
    if not args.ckpt or not args.ckpt.is_file():
        sys.exit("--ckpt <B_e60/ckpt.pth> is required (or pass --synthetic)")
    return load_flow_from_checkpoint(args.ckpt, device=device)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", type=Path, help="B_e60 checkpoint (export_e60/ckpt.pth)")
    ap.add_argument("--sizes", nargs="+", type=int, default=[64, 128, 256])
    ap.add_argument("--parity-size", type=int, default=64)
    ap.add_argument("--parity-n", type=int, default=4, help="number of volumes for 8-call parity check")
    ap.add_argument("--chunk-elems", type=int, default=16 * 1024 * 1024)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--width", type=int, default=16)
    ap.add_argument("--res-blocks", type=int, default=1)
    a = ap.parse_args(argv)

    device = torch.device(a.device)
    use_amp = (not a.no_amp) and (device.type == "cuda")
    amp_ctx = (lambda: torch.autocast(device_type="cuda", dtype=torch.bfloat16)) if use_amp else nullcontext

    model, info = _load_or_build(a, device)
    p_size = a.parity_size if not a.synthetic else min(a.parity_size, a.sizes[0])

    # ---- 1. Parity check (single call + 8-call midpoint-4) ----
    gen = torch.Generator(device="cpu").manual_seed(42)
    x0 = torch.randn((a.parity_n, 1, p_size, p_size, p_size), generator=gen).to(device)
    c = torch.randn((a.parity_n, 1, 1, 1, 1), generator=gen).to(device) * float(info.get("ckpt_sigma_dc") or 0.14)
    x0 = x0 + c
    t0 = torch.full((a.parity_n,), 0.25, device=device)

    set_channel_norm_impl(model, "legacy")
    with torch.no_grad(), amp_ctx():
        v_leg = model(t=t0, x=x0, y=None).float()
    out_leg = _midpoint4(model, x0, amp_ctx, steps=4)

    n_cn = set_channel_norm_impl(model, "chunked", chunk_elems=a.chunk_elems)
    with torch.no_grad(), amp_ctx():
        v_chk = model(t=t0, x=x0, y=None).float()
    out_chk = _midpoint4(model, x0, amp_ctx, steps=4)

    diff_1 = (v_leg - v_chk).abs()
    diff_8 = (out_leg - out_chk).abs()
    flips = ((out_leg < 0.0) != (out_chk < 0.0)).float()
    parity = {
        "n_channel_norm_layers": n_cn,
        "size": p_size,
        "n_volumes": a.parity_n,
        "amp_bf16": use_amp,
        "single_call_max_abs_diff": float(diff_1.max().item()),
        "single_call_rms_diff": float(diff_1.pow(2).mean().sqrt().item()),
        "rollout8_max_abs_diff": float(diff_8.max().item()),
        "rollout8_mean_abs_diff": float(diff_8.mean().item()),
        "rollout8_voxel_flip_rate": float(flips.mean().item()),
        "rollout8_porosity_abs_diff": float(((out_leg < 0).float().mean() - (out_chk < 0).float().mean()).abs().item()),
    }
    print(f"\n=== ChannelNorm parity ({info.get('backbone')}, {p_size}^3, bf16={use_amp}) ===")
    for k, v in parity.items():
        print(f"  {k}: {v}")

    # ---- 2. Speed and peak VRAM benchmark across sizes ----
    bench_rows = []
    print(f"\n=== Speed & peak VRAM (batch 1, bf16={use_amp}, chunk_elems={a.chunk_elems}) ===")
    print(f"{'size':>6} {'impl':>9} {'1-call ms':>11} {'8-call s':>10} {'peak GB':>9} {'status'}")
    for s in a.sizes:
        for impl in ("legacy", "chunked"):
            set_channel_norm_impl(model, impl, chunk_elems=a.chunk_elems)
            if device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
            row = {"size": s, "impl": impl, "ms_1call": None, "s_8call": None, "peak_gb": None, "status": "ok"}
            try:
                x = torch.randn((1, 1, s, s, s), device=device)
                t = torch.full((1,), 0.25, device=device)
                with torch.no_grad(), amp_ctx():
                    _ = model(t=t, x=x, y=None)
                _sync(device)
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)
                t_start = time.perf_counter()
                with torch.no_grad(), amp_ctx():
                    _ = model(t=t, x=x, y=None)
                _sync(device)
                ms1 = (time.perf_counter() - t_start) * 1000.0

                t_start = time.perf_counter()
                _ = _midpoint4(model, x, amp_ctx, steps=4)
                _sync(device)
                s8 = time.perf_counter() - t_start
                pk = (torch.cuda.max_memory_allocated(device) / 1024 ** 3) if device.type == "cuda" else 0.0
                row.update({"ms_1call": round(ms1, 2), "s_8call": round(s8, 3), "peak_gb": round(pk, 3)})
                del x
            except RuntimeError as e:
                row["status"] = str(e).splitlines()[0][:100]
            if device.type == "cuda":
                torch.cuda.empty_cache()
            bench_rows.append(row)
            ms_s = f"{row['ms_1call']:.1f}" if row["ms_1call"] is not None else "n/a"
            s8_s = f"{row['s_8call']:.3f}" if row["s_8call"] is not None else "n/a"
            pk_s = f"{row['peak_gb']:.2f}" if row["peak_gb"] is not None else "OOM"
            print(f"{s:>6} {impl:>9} {ms_s:>11} {s8_s:>10} {pk_s:>9} {row['status']}")

    report = {"ckpt": str(a.ckpt) if a.ckpt else "synthetic", "parity": parity, "bench": bench_rows}
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
