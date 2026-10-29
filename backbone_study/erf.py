#!/usr/bin/env python
"""Receptive field of a trained generator, measured two ways.

1. gradient: the effective receptive field (ERF) of one network call.
   The midpoint-4 sampler is run from the training prior (x0 = eps + c,
   c ~ N(0, sigma_dc^2)) and the network input at each of its 8 calls is kept.
   At each call, |d v(x)[p] / d x| is taken for one output voxel p, averaged
   over samples. Summaries per call time t:
     r50 / r90 / r99   radius (voxels) holding 50 / 90 / 99% of the gradient mass
     mass_beyond_16/32 share of the mass farther than 16 / 32 voxels from p
     far_floor         median |grad| beyond 0.4 * size, over the largest |grad|. A
                       whole-volume operation (GroupNorm statistics, global
                       attention, GRN) leaves a floor at every distance; a
                       network of local operations decays towards 0.
   The theoretical receptive field of every arm exceeds 64^3 (~400 voxels for
   the conv path of the base U-Net alone), so it does not separate the arms;
   these effective measures do. p is the volume centre and, optionally, a voxel
   one slice from a face (the padding's influence).

2. swap: the reach of the full sampler (noise-swap test).
   Two starts that differ only in the noise of the half z >= S/2 (same c,
   same noise elsewhere) are integrated with the 8-call sampler. Along z, the
   mean |difference| of the outputs and the share of voxels whose phase flips
   (sign in model space: pore < 0 < solid) are reported against the distance
   d from the swap plane into the unchanged half. reach_10 / reach_05: first
   distance where the difference falls below 10 / 5% of its value deep in the
   swapped half. Separates "the network cannot see that far" from "the sample
   is decided early" (summary 28 Oct, Next item 3).

Run from the repo root:
    python backbone_study/erf.py --ckpt <ckpt> --label unet_base --out runs/erf_unet_base.json
    python backbone_study/erf.py --ckpt <ckpt> --label convnext_v2 --sizes 64 128 --n-grad 8 --n-swap 32

Outputs <out> (JSON with every number and profile) and <out stem>_maps.npz
(mean |grad| on the XZ plane through p, per size, position and call).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flow_matching.models.backbones import (  # noqa: E402
    describe_global_ops, load_flow_from_checkpoint, set_grad_checkpoint,
)


# ---------------------------------------------------------------------
def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--label", default=None, help="backbone name in the output (default: from the checkpoint)")
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--modes", nargs="+", choices=["gradient", "swap"], default=["gradient", "swap"])
    p.add_argument("--sizes", nargs="+", type=int, default=[64, 128])
    p.add_argument("--positions", nargs="+", choices=["centre", "face"], default=["centre", "face"])
    p.add_argument("--n-grad", type=int, default=8, help="samples per size for the gradient ERF")
    p.add_argument("--n-swap", type=int, default=32, help="pairs per size for the swap test")
    p.add_argument("--swap-batch", type=int, default=4)
    p.add_argument("--steps", type=int, default=4, help="midpoint steps (4 = 8 network calls)")
    p.add_argument("--sigma-dc", type=float, default=None, help="default: the checkpoint's training value")
    p.add_argument("--mean-dc", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--amp", action="store_true",
                   help="bf16 autocast for the swap rollouts (as generation). The gradient ERF always runs in "
                        "float32: bf16 rounding would bury the far-field gradients this measures")
    p.add_argument("--grad-checkpoint", action="store_true",
                   help="gradient checkpointing for the ERF backward (128^3 on a small GPU)")
    return p.parse_args(argv)


# ---------------------------------------------------------------------
def midpoint_calls(flow, x0, steps, amp_ctx):
    """Midpoint integration t: 0 -> 1 (the sampler used for generation: torchdiffeq
    'midpoint' on a uniform grid). Returns the output and the network inputs
    [(t, x)] of every call, on the CPU."""
    dt = 1.0 / steps
    x = x0
    calls = []
    for k in range(steps):
        t0 = k * dt
        tt = torch.full((x.shape[0],), t0, device=x.device)
        calls.append((t0, x.detach().cpu()))
        with amp_ctx:
            v1 = flow(t=tt, x=x, y=None).float()
        xm = x + 0.5 * dt * v1
        calls.append((t0 + 0.5 * dt, xm.detach().cpu()))
        with amp_ctx:
            v2 = flow(t=tt + 0.5 * dt, x=xm, y=None).float()
        x = x + dt * v2
    return x, calls


def prior(shape, n, sigma_dc, mean_dc, gen, device):
    eps = torch.randn((n, *shape), generator=gen, device=device)
    c = torch.randn((n,), generator=gen, device=device) * sigma_dc + mean_dc
    return eps, c


def position(size, where):
    m = size // 2
    return (1, m, m) if where == "face" else (m, m, m)


def distance_grid(size, pos):
    z, y, x = np.meshgrid(*(np.arange(size),) * 3, indexing="ij")
    return np.sqrt((z - pos[0]) ** 2 + (y - pos[1]) ** 2 + (x - pos[2]) ** 2)


def erf_summary(G, size, pos):
    """G: mean |grad| map (S, S, S) for output voxel pos."""
    r = distance_grid(size, pos)
    mass = G / max(G.sum(), 1e-30)
    order = np.argsort(r, axis=None)
    cum = np.cumsum(mass.reshape(-1)[order])
    rs = r.reshape(-1)[order]

    def radius(q):
        i = int(np.searchsorted(cum, q))
        return float(rs[min(i, len(rs) - 1)])

    peak = float(G.max())   # normally at p; the max is used because it cannot be ~0 by accident
    far = r > 0.4 * size
    shells = np.floor(r).astype(int)
    prof = np.bincount(shells.reshape(-1), weights=G.reshape(-1)) / np.maximum(np.bincount(shells.reshape(-1)), 1)
    axis = {}
    for name, sl in (("z", (slice(None), pos[1], pos[2])), ("y", (pos[0], slice(None), pos[2])),
                     ("x", (pos[0], pos[1], slice(None)))):
        axis[name] = (G[sl] / max(peak, 1e-30)).tolist()
    return {
        "r50": radius(0.50), "r90": radius(0.90), "r99": radius(0.99),
        "mass_beyond_16": float(mass[r > 16].sum()), "mass_beyond_32": float(mass[r > 32].sum()),
        "far_floor": float(np.median(G[far]) / max(peak, 1e-30)) if far.any() else None,
        "radial_profile": (prof / max(peak, 1e-30)).tolist(),
        "axis_profiles": axis,
    }


def gradient_erf(flow, sizes, positions, n, steps, sigma_dc, mean_dc, seed, device, grad_ckpt, log):
    if grad_ckpt:
        set_grad_checkpoint(flow, True)
        flow.requires_grad_(True)   # the base U-Net's checkpoint helper differentiates the parameters
    else:
        flow.requires_grad_(False)
    out, maps = {}, {}
    nocast = nullcontext()
    for S in sizes:
        shape = (1, S, S, S)
        gen = torch.Generator(device=device).manual_seed(seed + 10_000 * S)
        sums = {}
        t_start = time.perf_counter()
        for i in range(n):
            eps, c = prior(shape, 1, sigma_dc, mean_dc, gen, device)
            with torch.no_grad():
                _, calls = midpoint_calls(flow, eps + c.view(-1, 1, 1, 1, 1), steps, nocast)
            for t, xc in calls:
                for where in positions:
                    pz, py, px = position(S, where)
                    x = xc.to(device).requires_grad_(True)
                    v = flow(t=torch.full((1,), t, device=device), x=x, y=None)
                    g, = torch.autograd.grad(v[0, 0, pz, py, px], x)
                    key = (where, round(t, 6))
                    a = g[0, 0].abs().double().cpu().numpy()
                    sums[key] = sums.get(key, 0.0) + a
                    del x, v, g
            if device.type == "cuda":
                torch.cuda.empty_cache()
            log(f"  gradient {S}^3: sample {i + 1}/{n} ({time.perf_counter() - t_start:.0f} s)")
        res = {}
        for (where, t), s in sorted(sums.items()):
            G = s / n
            pos = position(S, where)
            res.setdefault(where, []).append({"t": t, **erf_summary(G, S, pos)})
            maps[f"s{S}_{where}_t{t:.4f}"] = G[:, :, pos[2]].astype(np.float32)   # XZ plane through p
        out[str(S)] = res
    flow.requires_grad_(False)
    set_grad_checkpoint(flow, False)
    return out, maps


@torch.no_grad()
def swap_test(flow, sizes, n, batch, steps, sigma_dc, mean_dc, seed, device, amp, log):
    out = {}
    ctx = (torch.autocast(device_type="cuda", dtype=torch.bfloat16) if amp and device.type == "cuda"
           else nullcontext())
    for S in sizes:
        shape = (1, S, S, S)
        h = S // 2
        gen = torch.Generator(device=device).manual_seed(seed + 20_000 * S)
        diff = np.zeros(S)
        flip = np.zeros(S)
        done = 0
        t_start = time.perf_counter()
        while done < n:
            b = min(batch, n - done)
            eps, c = prior(shape, b, sigma_dc, mean_dc, gen, device)
            eps2 = eps.clone()
            eps2[:, :, h:] = torch.randn(eps2[:, :, h:].shape, generator=gen, device=device)
            cc = c.view(-1, 1, 1, 1, 1)
            try:
                y1, _ = midpoint_calls(flow, eps + cc, steps, ctx)
                y2, _ = midpoint_calls(flow, eps2 + cc, steps, ctx)
            except RuntimeError as e:
                if "out of memory" in str(e).lower() and device.type == "cuda" and batch > 1:
                    torch.cuda.empty_cache()
                    batch = max(1, batch // 2)
                    log(f"  [OOM] swap batch -> {batch}")
                    continue
                raise
            d = (y1 - y2).abs()[:, 0].mean(dim=(2, 3)).sum(0).cpu().numpy()
            f = ((y1 > 0) != (y2 > 0))[:, 0].float().mean(dim=(2, 3)).sum(0).cpu().numpy()
            diff += d
            flip += f
            done += b
            log(f"  swap {S}^3: {done}/{n} pairs ({time.perf_counter() - t_start:.0f} s)")
        diff /= n
        flip /= n
        deep = slice(h + 4, S - 4) if S >= 24 else slice(h, S)
        ref_d, ref_f = float(diff[deep].mean()), float(flip[deep].mean())
        dist = np.arange(1, h + 1)                     # d = 1 is the last unchanged slice (z = h - 1)
        nd = diff[h - dist] / max(ref_d, 1e-30)
        nf = flip[h - dist] / max(ref_f, 1e-30)

        def reach(prof, q):
            below = np.nonzero(prof < q)[0]
            return int(dist[below[0]]) if below.size else None

        out[str(S)] = {
            "n_pairs": int(n), "swap_plane_z": int(h),
            "deep_mean_abs_diff": ref_d, "deep_flip_fraction": ref_f,
            "distance": dist.tolist(),
            "mean_abs_diff_rel": nd.tolist(), "flip_fraction_rel": nf.tolist(),
            "reach_10": reach(nd, 0.10), "reach_05": reach(nd, 0.05),
            "flip_reach_10": reach(nf, 0.10), "flip_reach_05": reach(nf, 0.05),
            "far_rel_diff": float(nd[-4:].mean()),   # farthest 4 slices (z = 0..3): the face of the unchanged half
            "mean_abs_diff_by_z": diff.tolist(), "flip_fraction_by_z": flip.tolist(),
        }
    return out


# ---------------------------------------------------------------------
def main(argv=None):
    a = parse_args(argv)
    device = torch.device(a.device)
    log = lambda m: print(m, file=sys.stderr, flush=True)
    flow, info = load_flow_from_checkpoint(a.ckpt, device=device)
    sigma_dc = a.sigma_dc if a.sigma_dc is not None else float(info.get("ckpt_sigma_dc") or 0.0)
    label = a.label or info["backbone"]
    for S in a.sizes:
        if S % 8:
            sys.exit(f"--sizes {S}: sides must be divisible by 8")
    log(f"{label}: {info['parameters'] / 1e6:.2f} M params, sigma_dc {sigma_dc}, "
        f"whole-volume layers {describe_global_ops(flow)}")
    result = {"label": label, "backbone": info, "global_ops": describe_global_ops(flow),
              "sampler": {"method": "midpoint", "steps": a.steps, "calls": 2 * a.steps},
              "prior": {"sigma_dc": sigma_dc, "mean_dc": a.mean_dc}, "seed": a.seed,
              "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
              "torch": torch.__version__}
    maps = {}
    if "gradient" in a.modes:
        result["gradient"], maps = gradient_erf(flow, a.sizes, a.positions, a.n_grad, a.steps, sigma_dc,
                                                a.mean_dc, a.seed, device, a.grad_checkpoint, log)
    if "swap" in a.modes:
        result["swap"] = swap_test(flow, a.sizes, a.n_swap, a.swap_batch, a.steps, sigma_dc, a.mean_dc,
                                   a.seed, device, a.amp, log)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    if maps:
        np.savez_compressed(a.out.with_name(a.out.stem + "_maps.npz"), **maps)
    # short report
    for S, res in result.get("gradient", {}).items():
        for where, rows in res.items():
            for r in rows:
                log(f"  ERF {S}^3 {where:6s} t={r['t']:.3f}: r50 {r['r50']:5.1f}  r90 {r['r90']:5.1f}  "
                    f"beyond32 {r['mass_beyond_32']:.3f}  far floor {r['far_floor']:.2e}")
    for S, r in result.get("swap", {}).items():
        log(f"  swap {S}^3: reach 10% {r['reach_10']}  5% {r['reach_05']}  far {r['far_rel_diff']:.3f}")
    log(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
