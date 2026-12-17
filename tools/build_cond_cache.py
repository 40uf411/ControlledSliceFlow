#!/usr/bin/env python3
"""Part C: Build the one-off fp16 interior-64^3 conditioning cache from a base checkpoint.

Generates N (default 2000) 80^3 (or 96^3) volumes with the base checkpoint (midpoint-4),
dropping volumes whose sampled scalar c exceeds 2 * sigma_dc, crops the interior 64^3
to avoid face artefacts, saves:
  <out-dir>/volumes_fp16.npy   [N, 64, 64, 64] float16 (~1.0 GB for N=2000)
  <out-dir>/c.npy              [N] float32
  <out-dir>/meta.json          checkpoint, timing, porosity stats, and fitted porosity
                               shrinkage slopes per mask type (plane, slab, lshape, corner).

Usage (workstation):
  python tools/build_cond_cache.py --ckpt outputs_bb/unet_base/cfm/p3D/export_e90/ckpt_ema.pth \
      --out-dir cond_cache_e90 --n 2000 --gen-size 80 --batch 8 --unet-fast
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from flow_matching.models.backbones import build_flow, load_flow_from_checkpoint
from flow_matching.models.unet import configure_unet_fast


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Generate fp16 interior-64^3 conditioning cache from base checkpoint.")
    p.add_argument("--ckpt", default=None, help="Path to base checkpoint (export_e90 or export_e100)")
    p.add_argument("--synthetic", action="store_true", help="Use random weights (CPU smoke test)")
    p.add_argument("--out-dir", required=True, help="Output cache directory")
    p.add_argument("--n", type=int, default=2000, help="Number of cached 64^3 volumes")
    p.add_argument("--gen-size", type=int, default=80, help="Generated cube size before interior crop (80 or 96)")
    p.add_argument("--crop-size", type=int, default=64, help="Interior crop size (default 64)")
    p.add_argument("--batch", type=int, default=8, help="Generation batch size")
    p.add_argument("--steps", type=int, default=4, help="Midpoint sampler steps (4 = 8 network calls)")
    p.add_argument("--sigma-dc", type=float, default=None, help="Prior std of c (default: ckpt sigma_dc or 0.14)")
    p.add_argument("--max-c-sd", type=float, default=2.0, help="Leave out volumes with |c| > max_c_sd * sigma_dc")
    p.add_argument("--unet-fast", action="store_true", help="Enable --unet-fast for faster generation")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--seed", type=int, default=2026)
    return p.parse_args(argv)


@torch.no_grad()
def sample_midpoint(model, x0, steps, device, use_amp):
    amp = (torch.autocast(device_type="cuda", dtype=torch.bfloat16)
           if (use_amp and device.type == "cuda") else nullcontext())
    x = x0.float()
    dt = 1.0 / float(steps)
    B = x.size(0)
    for k in range(steps):
        t = torch.full((B,), k * dt, device=device, dtype=torch.float32)
        with amp:
            v1 = model(t=t, x=x, y=None).float()
        xm = x + 0.5 * dt * v1
        tm = torch.full((B,), (k + 0.5) * dt, device=device, dtype=torch.float32)
        with amp:
            v2 = model(t=tm, x=xm, y=None).float()
        x = x + dt * v2
    return x


def fit_shrinkage_slopes(vols_fp16: np.ndarray, seed: int = 0) -> dict[str, float]:
    """Fit slope of full-volume raw mean on given-region raw mean for each mask kind."""
    rng = np.random.default_rng(seed)
    N, D, H, W = vols_fp16.shape
    sub = min(N, 512)
    idx = rng.choice(N, size=sub, replace=False) if N > sub else np.arange(N)
    V = vols_fp16[idx].astype(np.float32)
    full_m = V.mean(axis=(1, 2, 3))

    def _slope(part_m: np.ndarray) -> float:
        vx = float(np.var(part_m))
        if vx < 1e-8:
            return 0.5
        cov = float(np.mean((part_m - part_m.mean()) * (full_m - full_m.mean())))
        return float(np.clip(cov / vx, 0.0, 1.0))

    # Plane (single middle z slice), slab (half z), L (z<18 or x<18), corner (z<18 or x<18 or y<18)
    s_plane = _slope(V[:, D // 2, :, :].mean(axis=(1, 2)))
    s_slab = _slope(V[:, : D // 2, :, :].mean(axis=(1, 2, 3)))
    w_l = max(1, min(18, D // 3))
    m_l = np.zeros((D, H, W), dtype=bool); m_l[:w_l, :, :] = True; m_l[:, :, :w_l] = True
    s_l = _slope(V[:, m_l].mean(axis=1))
    m_c = m_l.copy(); m_c[:, :w_l, :] = True
    s_c = _slope(V[:, m_c].mean(axis=1))
    return {"plane": round(s_plane, 4), "slab": round(s_slab, 4), "lshape": round(s_l, 4), "corner": round(s_c, 4)}


def main(argv=None):
    args = parse_args(argv)
    device = torch.device(args.device)
    use_amp = not args.no_amp
    G, C = int(args.gen_size), int(args.crop_size)
    if G < C or (G - C) % 2 != 0:
        raise SystemExit(f"gen_size ({G}) must be >= crop_size ({C}) with even margin")
    pad = (G - C) // 2

    if not args.synthetic and not args.ckpt:
        sys.exit("ERROR: --ckpt is empty (is $CKPT_BASE set? run: source cond_ft_env.sh). "
                 "Pass --synthetic to test with random weights.")
    if args.synthetic:
        torch.manual_seed(args.seed)
        model = build_flow((1, C, C, C), "unet_base", num_channels=48, num_res_blocks=2, use_checkpoint=False).to(device).eval()
        info = {"weights": "synthetic", "ckpt_sigma_dc": 0.14}
    else:
        model, info = load_flow_from_checkpoint(args.ckpt, device=device, prefer_ema=True)
    if args.unet_fast:
        # Note: at 80^3, bottleneck is 10^3 (not divisible by 8), so window_attn=8 automatically
        # falls back to global SDPA; all other fast flags remain active.
        model, finfo = configure_unet_fast(model, unet_fast=True)
        print(f"Applied --unet-fast: {finfo}")

    sigma_dc = float(args.sigma_dc if args.sigma_dc is not None else (info.get("ckpt_sigma_dc") or 0.14))
    max_c = float(args.max_c_sd) * sigma_dc
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Pre-sample N accepted c values within [-2*sigma_dc, +2*sigma_dc]
    rng = np.random.default_rng(args.seed)
    cs = []
    rejected = 0
    while len(cs) < args.n:
        cand = float(rng.normal(0.0, sigma_dc))
        if abs(cand) <= max_c:
            cs.append(cand)
        else:
            rejected += 1
    c_arr = np.asarray(cs, dtype=np.float32)

    vol_path = out_dir / "volumes_fp16.npy"
    vols_mm = np.lib.format.open_memmap(vol_path, mode="w+", dtype=np.float16, shape=(args.n, C, C, C))

    print(f"Building cache: N={args.n}, gen={G}^3 -> crop={C}^3 (pad={pad}), sigma_dc={sigma_dc}, "
          f"|c|<={max_c:.3f} (rejected {rejected}), batch={args.batch}, device={device}")
    t0 = time.perf_counter()
    g_cpu = torch.Generator(device="cpu").manual_seed(args.seed + 1)
    done = 0
    while done < args.n:
        bs = min(args.batch, args.n - done)
        eps = torch.randn((bs, 1, G, G, G), generator=g_cpu, dtype=torch.float32)
        c_t = torch.from_numpy(c_arr[done:done + bs]).view(bs, 1, 1, 1, 1)
        x0 = (eps + c_t).to(device)
        out = sample_midpoint(model, x0, args.steps, device, use_amp)
        crop = out[:, 0, pad:pad + C, pad:pad + C, pad:pad + C].half().cpu().numpy()
        vols_mm[done:done + bs] = crop
        done += bs
        if done % max(bs, min(200, args.n)) == 0 or done == args.n:
            dt = time.perf_counter() - t0
            rate = dt / done
            eta = rate * (args.n - done)
            print(f"  [{done:4d}/{args.n}] {dt:.1f}s elapsed | {rate:.2f} s/vol | ETA {eta/60:.1f} min", flush=True)

    vols_mm.flush()
    del vols_mm
    total_s = time.perf_counter() - t0

    np.save(out_dir / "c.npy", c_arr)
    vols_ro = np.load(vol_path, mmap_mode="r")
    shrink = fit_shrinkage_slopes(vols_ro, seed=args.seed)
    phi_vals = np.array([(vols_ro[i] < 0).mean() for i in range(args.n)], dtype=np.float32)
    raw_means = np.array([vols_ro[i].astype(np.float32).mean() for i in range(args.n)], dtype=np.float32)
    # Fit dc_slope: raw_mean vs c
    dc_slope = float(np.polyfit(c_arr, raw_means, 1)[0]) if np.std(c_arr) > 1e-6 else 1.0

    meta = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "ckpt": str(Path(args.ckpt).resolve()) if args.ckpt else "synthetic",
        "n": int(args.n),
        "gen_size": G,
        "crop_size": C,
        "steps_midpoint": int(args.steps),
        "sigma_dc": sigma_dc,
        "max_c_sd": float(args.max_c_sd),
        "rejected_c_count": int(rejected),
        "total_seconds": round(total_s, 2),
        "seconds_per_volume": round(total_s / max(1, args.n), 3),
        "porosity_mean": round(float(phi_vals.mean()), 4),
        "porosity_std": round(float(phi_vals.std()), 4),
        "mean_raw": round(float(raw_means.mean()), 4),
        "dc_slope": round(dc_slope, 4),
        "porosity_shrinkage": shrink,
        "size_mb": round(vol_path.stat().st_size / (1024 ** 2), 1),
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Done in {total_s:.1f}s ({meta['seconds_per_volume']} s/vol) | size={meta['size_mb']} MB | "
          f"phi={meta['porosity_mean']:.4f}+-{meta['porosity_std']:.4f} | shrinkage={shrink}")


if __name__ == "__main__":
    main()
