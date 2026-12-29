#!/usr/bin/env python
# =====================================================================
# dflow_tiling.py  --  tiling with D-Flow inpainting at every join, and the tiling checks.
#
# Builds the same 64 x 64 x 256 columns as generate_baseline.py's tiling track (7 tiles of 64^3,
# each new tile keeps the last 32 slices of the column as its given slices and adds 32 new ones),
# with the D-Flow recipe of dflow_inpaint.py at every join instead of the warm or fixed sampler:
#   coarse-to-fine (euler:1:40, midpoint:2:15), c from the given slices' porosity and kept fixed,
#   noise mean held at its start in the given and in the generated part, final sample midpoint-4,
#   given slices pasted back.
# Pairing with the existing columns: tile 0 of column i is copied from bl_tiled_z256_warm (else
# generated with the same seed and c as generate_baseline.py), and tile k starts from the same noise
# as tile k of the warm and fixed columns (seed + 300000 + 1000 k + i). So the D-Flow, warm and fixed
# columns differ only in how each join was made.
#
# Output in $CSF_OUT/carbonate/<model-tag>/baseline/:
#   bl_tiled_z256_dflow<tag>/   volumes.npy [N, 256, 64, 64], meta/tiling.json, meta/run.json (cost),
#                               meta/c_tiles.npy (c of every tile), meta/index.csv
#   ../dflow_tiling_report<tag>/ summary.md, summary.json, profiles.csv, porosity_profile.png,
#                               join_continuation.png, lag_correlation.png
# The checks compare, on the same columns, D-Flow, warm and fixed tiling, one-pass 256 columns
# (bl_onepass_z256, no joins: the model's own statistics) and, with --gt128, real 128^3 cubes:
#   seam jump / bulk     porosity change across a join (4 slices each side) / the same at other planes
#   continuation         correlation between the last given slice of a join and the slice d past it,
#                        / the same at the same planes in the one-pass columns
#   lag-32 correlation   correlation between slices 32 apart beyond the first tile: the repeating
#                        pattern ("cycling") shows up as an excess over the one-pass columns
#   32-periodicity       power of the porosity profile at a 32-slice period / neighbouring periods
#   drift                porosity of each 32-slice block along the column (does it run away?)
#   block sd             spread of 32-slice block porosity within a column (real 128^3 for scale)
#   interface            pore-solid interface density / one-pass
# The toolkit report: configs/framework/BL_tiling_dflow.yaml (same measures as BL_tiling_warm.yaml).
#
# Defaults since 7 Dec (results/2026-12-06_dflow_tiling.md): --drop-face 8 regenerates the last 8 carried slices
# (the far face of the previous tile) instead of keeping them, so each tile is given 24 slices and the joins sit
# at 56, 88, ..., 216; --column-c uses the first tile's c for every tile of a column. Together they remove the
# porosity drift and the 32-slice porosity wave of the first run (--drop-face 0 --no-column-c).
# --sampler warm runs the same tiling with the cheap warm sampler (control). --check-only reruns the checks on a
# set on disk. Every tiled set in the report is measured at its own joins (meta/tiling.json).
#
# Usage (repo root, next to dflow_inpaint.py), model A at E100, about an hour for 50 columns:
#   python dflow_tiling.py --ckpt outputs_bb/unet_base/cfm/p3D/export_e100/ckpt.pth \
#       --model-tag unet_base_e100_mid4 --gx-module gx_backbone_all --gt128 "$CSF_GT128"
#   add --smoke first: 2 columns, 3 tiles, short stages, folders *_smoke.
# =====================================================================
from __future__ import annotations

import argparse
import csv
import importlib
import json
import math
import os
import time
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from dflow_inpaint import grad_taper, gauss_blur3d, lr_factor, make_rollout, nfe, parse_methods, speckle_rate


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Tiling with D-Flow inpainting at every join.",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    g = p.add_argument_group("model, data, output")
    g.add_argument("--ckpt", help="required unless --check-only")
    g.add_argument("--model-tag", required=True)
    g.add_argument("--out-root", default=os.environ.get("CSF_OUT", "csf_out"))
    g.add_argument("--material", default="carbonate")
    g.add_argument("--gt128", default=os.environ.get("CSF_GT128"), help="real 128^3 cubes, reference only")
    g.add_argument("--n-gt128", type=int, default=50)
    g.add_argument("--gx-module", default="generate_experiments")
    g.add_argument("--train-module", default=os.environ.get("SAMPLER_TRAIN_MODULE", "train"))
    g.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    g.add_argument("--no-amp", action="store_true")
    g.add_argument("--save-dtype", choices=["float32", "float16"], default="float32")
    g.add_argument("--previews", type=int, default=2)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--gt-lo", type=float, default=0.0)
    g.add_argument("--gt-hi", type=float, default=1.0)
    g.add_argument("--gt-pore-value", type=float, default=0.0)
    g.add_argument("--tag", default="", help="appended to the set and report names")
    g.add_argument("--smoke", action="store_true", help="2 columns, 3 tiles, short stages, folders *_smoke")
    g.add_argument("--check-only", action="store_true",
                   help="no generation: rerun the checks on bl_tiled_z256_dflow<tag> already on disk")

    g = p.add_argument_group("tiling (as generate_baseline.py)")
    g.add_argument("--known", type=int, default=32, help="slices carried from the column into each new tile")
    g.add_argument("--drop-face", type=int, default=8,
                   help="of the carried slices, regenerate the last M (the far face of the previous tile) instead "
                        "of keeping them: the tile is given K - M slices and the join moves M slices up")
    g.add_argument("--gp-c", action="store_true",
                   help="c of every tile (tile 0 included) from one Gaussian porosity field per column with the "
                        "covariance of the real 128^3 cubes (--gt128): no feedback, real-like variation along the "
                        "column; tile 0 is then generated, not copied. Overrides --column-c")
    g.add_argument("--column-c-source", choices=["output", "input"], default="output",
                   help="--column-c: c from tile 0's output porosity (as so far) or the c tile 0 was generated with")
    g.add_argument("--gp-max-lag", type=int, default=64, help="--gp-c: covariance tapered to 0 at this lag")
    g.add_argument("--warm-start", action="store_true",
                   help="start each tile's noise in the given part from the previous tile's optimised noise there")
    g.add_argument("--column-c", action=argparse.BooleanOptionalAction, default=True,
                   help="every tile uses the c of its column's first tile, instead of c from its carried slices")
    g.add_argument("--sampler", choices=["dflow", "warm"], default="dflow",
                   help="warm: the warm sampler of generate_baseline.py (no optimisation, 8 calls) with the same "
                        "--drop-face and --column-c, as a cheap control; set bl_tiled_z256_warmdt<tag>")
    g.add_argument("--lead", type=float, default=0.25, help="warm sampler: data weight of the given slices at t = 0")
    g.add_argument("--n-columns", type=int, default=50)
    g.add_argument("--n-tiles", type=int, default=7)
    g.add_argument("--tile0-from", default="bl_tiled_z{L}_warm",
                   help="set to copy tile 0 from (exact pairing); generated if it does not exist")
    g.add_argument("--compare-sets", nargs="*", default=["bl_tiled_z{L}_warm", "bl_tiled_z{L}_fixed"])
    g.add_argument("--onepass", default="bl_onepass_z{L}")
    g.add_argument("--sigma-dc", type=float)
    g.add_argument("--mean-dc", type=float, default=0.0)
    g.add_argument("--dc-slope", type=float, default=1.0)
    g.add_argument("--c-gain", type=float, default=1.0)
    g.add_argument("--final-method", default="midpoint", choices=["euler", "midpoint"])
    g.add_argument("--final-steps", type=int, default=4)

    g = p.add_argument_group("D-Flow at each join (the 6 Dec recipe)")
    g.add_argument("--stages", default="euler:1:40,midpoint:2:15")
    g.add_argument("--lr", type=float, default=0.03)
    g.add_argument("--w-norm", type=float, default=1.0)
    g.add_argument("--hold-mean", choices=["none", "volume", "halves"], default="halves")
    g.add_argument("--norm-scope", choices=["volume", "halves", "project_halves"], default="volume")
    g.add_argument("--gen-grad-margin", type=int, default=-1)
    g.add_argument("--gen-grad-blur", type=float, default=0.0)
    g.add_argument("--cosine-lr", action="store_true")
    g.add_argument("--seam-boost", type=float, default=0.0)
    g.add_argument("--clamp-mse", action="store_true")
    g.add_argument("--batch", type=int, default=4, help="columns optimised together (halves on OOM)")
    g.add_argument("--ckpt-calls", action=argparse.BooleanOptionalAction, default=True)
    return p.parse_args(argv)


# ---------------------------------------------------------------------
# measures on columns [N, L, S, S] (pore = value < 0, model space; real cubes mapped the same way)
# ---------------------------------------------------------------------
def slice_corr(pore, z0, z1):
    """Pearson correlation between binary slices z0 and z1 of every column, NaN where a slice is uniform."""
    a = pore[:, z0].reshape(len(pore), -1).astype(np.float32)
    b = pore[:, z1].reshape(len(pore), -1).astype(np.float32)
    a, b = a - a.mean(1, keepdims=True), b - b.mean(1, keepdims=True)
    den = np.sqrt((a * a).sum(1) * (b * b).sum(1))
    return np.where(den > 0, (a * b).sum(1) / np.maximum(den, 1e-12), np.nan)


def interface_density(pore):
    return float(np.mean([(np.diff(pore, axis=ax) != 0).mean() for ax in (1, 2, 3)]))


def column_measures(pore, seams, step, first_tile, dmax=8, w=4):
    """pore: [N, L, S, S] bool. Returns scalars and profiles."""
    N, L = pore.shape[:2]
    phi = pore.mean((2, 3))                                       # [N, L]
    planes = [p for p in range(w, L - w + 1)]
    jump = {p: float(np.abs(phi[:, p - w:p].mean(1) - phi[:, p:p + w].mean(1)).mean()) for p in planes}
    seam_set = [p for p in seams if p in jump]
    bulk = [jump[p] for p in planes if all(abs(p - s) > w for s in seams)]
    cont = {d: float(np.nanmean([np.nanmean(slice_corr(pore, s - 1, s - 1 + d)) for s in seams if s - 1 + d < L]))
            for d in range(1, dmax + 1)}
    lags = {}
    for lag in range(1, 41):
        zs = range(first_tile, L - lag, 2)
        lags[lag] = float(np.nanmean([np.nanmean(slice_corr(pore, z, z + lag)) for z in zs])) if len(zs) else np.nan
    # 32-periodicity of the porosity profile: power at period `step` / median power of the neighbouring bins
    x = phi - phi.mean(1, keepdims=True)
    t = np.arange(L)
    x = x - np.outer(np.polyfit(t, x.T, 1)[0], t - t.mean())
    P = (np.abs(np.fft.rfft(x, axis=1)) ** 2).mean(0)
    k = int(round(L / step))
    nb = [j for j in range(max(1, k - 4), min(len(P), k + 5)) if j != k]
    period = float(P[k] / np.median(P[nb])) if k < len(P) and nb else np.nan
    nblk = L // step
    blocks = phi[:, :nblk * step].reshape(N, nblk, step).mean(2)  # [N, blocks]
    # slice-to-slice correlation along z, and its weakest point near each join (wherever the sampler put the
    # real join: the fixed sampler rewrites the last carried slices, so its join is not at the nominal plane)
    adj = np.array([np.nanmean(slice_corr(pore, z, z + 1)) for z in range(L - 1)])
    near = lambda z: any(s - 10 <= z < s + 4 for s in seams)
    bulk_adj = float(np.nanmedian([adj[z] for z in range(first_tile, L - 1) if not near(z)]))
    weakest = [float(np.nanmin(adj[max(0, s - 10):min(L - 1, s + 4)])) for s in seams]
    # porosity by position within the period, beyond the first tile; position 0 = the join plane
    zs = np.arange(first_tile - step // 2, L) if seams else np.arange(0)
    zs = zs[zs >= 0]
    pos = (zs - seams[0]) % step if seams else zs
    prof = phi.mean(0)
    pattern = [float(prof[zs[pos == q]].mean() - prof[zs].mean()) for q in range(step)]
    return {"porosity": float(phi.mean()),
            "adjacent_corr_profile": adj.tolist(), "adjacent_corr_bulk": bulk_adj,
            "weakest_link_over_bulk": float(np.mean(weakest) / bulk_adj) if bulk_adj else np.nan,
            "period_pattern": pattern,
            "seam_jump_over_bulk": float(np.mean([jump[p] for p in seam_set]) / np.mean(bulk)) if seam_set else np.nan,
            "continuation": cont, "lag_corr": lags, "period_power_ratio": period,
            "block_porosity": blocks.mean(0).tolist(),
            "drift_per_block": float(np.mean([np.polyfit(np.arange(nblk), b, 1)[0] for b in blocks])),
            "block_sd_within_column": float(blocks.std(1, ddof=1).mean()),
            "interface": interface_density(pore), "profile": phi.mean(0).tolist(),
            "speckle": speckle_rate(pore),
            "speckle_after_joins": float(np.mean([speckle_rate(pore[:, s - 1:s + 9]) for s in seams if s + 9 <= L]))
            if seams else np.nan,
            "speckle_away_from_joins": float(np.mean([speckle_rate(pore[:, s + 11:s + step - 9]) for s in seams
                                                       if s + step - 9 <= L])) if seams else np.nan}


def gp_tile_c(GX, a, nc, L, S, step, log):
    """c of every tile from one stationary Gaussian field per column with the covariance of the real 128^3 cubes
    (model space: pore -1, solid +1). The covariance comes from GX.estimate_covariance (tapered to 0 at --gp-max-lag)
    and is embedded on a torus long enough for a non-periodic L x S x S column. c_k = mean_dc + (mean of the field
    over tile k) / dc_slope / c_gain, as warm's c from the given slices' mean."""
    import scipy.fft as sfft
    if not a.gt128:
        raise SystemExit("--gp-c needs the real 128^3 cubes (--gt128 / CSF_GT128)")
    gt, _ = GX.load_cubes(a.gt128, 128, a.n_gt128, a)
    gt = np.asarray(gt, np.float32)
    ml = int(a.gp_max_lag)
    _, ac, stats = GX.estimate_covariance(gt - float(gt.mean()), ml)
    M = ac.shape[0]
    Mz, Mxy = int(2 ** math.ceil(math.log2(L + ml + 1))), int(2 ** math.ceil(math.log2(S + ml + 1)))
    ac2 = np.zeros((Mz, Mxy, Mxy))
    lags = np.arange(-ml, ml + 1)
    iz, iy, ix = np.meshgrid(lags, lags, lags, indexing="ij")
    ac2[iz % Mz, iy % Mxy, ix % Mxy] = ac[iz % M, iy % M, ix % M]
    lam = np.maximum(sfft.rfftn(ac2, workers=-1).real, 0.0)
    rng = np.random.default_rng(a.seed + 800_000)
    c = np.zeros((nc, a.n_tiles), np.float32)
    for i in range(nc):
        X = sfft.irfftn(np.sqrt(lam) * sfft.rfftn(rng.standard_normal((Mz, Mxy, Mxy)), workers=-1),
                        s=(Mz, Mxy, Mxy), workers=-1)[:L, :S, :S]
        for k in range(a.n_tiles):
            c[i, k] = a.mean_dc + float(X[k * step:k * step + S].mean()) / a.dc_slope / a.c_gain
    log(f"  --gp-c: real covariance {stats}; torus {Mz}x{Mxy}x{Mxy}; c over columns sd {c[:, 0].std():.4f}, "
        f"tile-to-tile sd of the change {np.diff(c, axis=1).std():.4f}, sd along a column {c.std(1).mean():.4f}")
    return c, stats


def real_measures(gt, step, dmax=8):
    """Real 128^3 cubes [N, 128, 128, 128]: slice correlations at d and the 32-slice block spread."""
    pore = gt < 0
    Z = pore.shape[1]
    cont = {d: float(np.nanmean([np.nanmean(slice_corr(pore, z, z + d)) for z in range(0, Z - d, 4)]))
            for d in range(1, dmax + 1)}
    lags = {lag: float(np.nanmean([np.nanmean(slice_corr(pore, z, z + lag)) for z in range(0, Z - lag, 4)]))
            for lag in range(1, 41)}
    nblk = Z // step
    # block spread on 64 x 64 columns cut from the cubes, the same cross-section as the generated columns
    w = 64
    sub = np.concatenate([pore[:, :, y:y + w, x:x + w] for y in range(0, pore.shape[2] - w + 1, w)
                          for x in range(0, pore.shape[3] - w + 1, w)])
    blocks = sub.mean((2, 3))[:, :nblk * step].reshape(len(sub), nblk, step).mean(2)
    return {"porosity": float(pore.mean()), "continuation": cont, "lag_corr": lags, "speckle": speckle_rate(pore),
            "block_sd_within_column": float(blocks.std(1, ddof=1).mean()), "interface": interface_density(pore)}


# ---------------------------------------------------------------------
def main(argv=None):
    a = parse_args(argv)
    if a.smoke:
        a.n_columns, a.n_tiles, a.stages, a.tag = 2, 3, "euler:1:4,midpoint:2:2", a.tag + "_smoke"
    GX = importlib.import_module(a.gx_module)
    device = torch.device(a.device)
    cuda = device.type == "cuda"
    log = lambda m: print(m, flush=True)
    root = Path(a.out_root) / a.material / a.model_tag / "baseline"
    kind = "dflow" if a.sampler == "dflow" else "warmdt"
    rep = Path(a.out_root) / a.material / a.model_tag / f"{kind}_tiling_report{a.tag}"
    if a.check_only:
        found = sorted(f for f in root.glob(f"bl_tiled_z*_{kind}{a.tag}") if (f / "meta" / "tiling.json").exists())
        if not found:
            raise SystemExit(f"--check-only: no bl_tiled_z*_{kind}{a.tag} with meta/tiling.json in {root}")
        tm = json.loads((found[0] / "meta" / "tiling.json").read_text())
        cols = np.load(found[0] / "volumes.npy", mmap_mode="r")
        cost = json.loads((found[0] / "meta" / "run.json").read_text()).get("cost") or {}
        log(f"checks only, on {found[0]}")
        rep.mkdir(parents=True, exist_ok=True)
        run_checks(np.asarray(cols), tm["tile_size"], tm["step"], tm["length"], tm["seam_positions"], cost,
                   root, rep, a, GX, log, kind)
        return
    if not a.ckpt:
        raise SystemExit("--ckpt is required (unless --check-only)")
    T = importlib.import_module(a.train_module)
    raw, input_shape, info = GX.load_model(T, a.ckpt, device)
    raw.requires_grad_(False)
    if a.sigma_dc is None:
        if info.get("ckpt_sigma_dc") is None:
            raise SystemExit("the checkpoint stores no sigma_dc: pass --sigma-dc")
        a.sigma_dc = float(info["ckpt_sigma_dc"])
    flow = GX.CountingFlow(raw)
    S, K = int(input_shape[-1]), int(a.known)
    step = S - K
    Kg = K - int(a.drop_face)                                   # slices actually given to each new tile
    if not 0 < Kg <= K:
        raise SystemExit(f"--drop-face must be in [0, {K})")
    L = S + (a.n_tiles - 1) * step
    nc = a.n_columns
    seams = [k * step + Kg for k in range(1, a.n_tiles)]
    shape_t = (1, S, S, S)
    amp = ((lambda: torch.autocast(device_type="cuda", dtype=torch.bfloat16)) if (not a.no_amp and cuda) else nullcontext)
    rollout = make_rollout(flow, amp, a.ckpt_calls)
    stages = parse_methods([f"x={a.stages}"])[0][1]
    rep.mkdir(parents=True, exist_ok=True)
    fill = lambda s: s.format(L=L)
    known_t = torch.zeros((1, 1, S, S, S), device=device)
    known_t[:, :, :Kg] = 1.0
    loss_w = known_t.clone()
    if a.seam_boost > 0:
        dz = torch.arange(Kg - 1, -1, -1, device=device, dtype=torch.float32)
        loss_w[:, :, :Kg] = (1.0 + a.seam_boost * torch.exp(-dz / 4.0)).view(1, 1, Kg, 1, 1)
    gmask = grad_taper(S, Kg, a.gen_grad_margin, device) if a.gen_grad_margin >= 0 else None
    seed_t = a.seed + 300_000
    log(f"model {info} | {nc} columns {S}x{S}x{L}, {a.n_tiles} tiles, {K} slices carried"
        f"{f', the last {a.drop_face} regenerated' if a.drop_face else ''}, joins at {seams}"
        f"{' | c of the first tile for every tile' if a.column_c else ''}")
    if a.sampler == "dflow":
        log(f"D-Flow at each join: {' -> '.join(f'{m}-{st} ({nfe(m, st)} calls) x{it}' for m, st, it in stages)}, "
            f"c fixed, noise mean held ({a.hold_mean}), final {a.final_method}-{a.final_steps}")
    else:
        log(f"warm sampler at each join: lead {a.lead}, {a.final_method}-{a.final_steps}, given slices pasted back")

    # tile 0: copied from the warm columns (exact pairing) or generated with generate_baseline's seeds
    cols = np.zeros((nc, L, S, S), np.float32)
    c_tiles = np.zeros((nc, a.n_tiles), np.float32)
    src0 = root / fill(a.tile0_from) / "volumes.npy"
    if a.gp_c:
        c_tiles, gp_stats = gp_tile_c(GX, a, nc, L, S, step, log)
        with torch.no_grad():
            sargs = SimpleNamespace(sampler_ode_method=a.final_method, sampler_ode_steps=a.final_steps)
            for i in range(nc):
                e, _ = GX.noise(shape_t, seed_t + i, device)
                cols[i, :S] = GX.rollout(T, flow, sargs, e + float(c_tiles[i, 0]), a, device)[0, 0].cpu().numpy()
        tile0 = "generated with the c of the Gaussian porosity field (--gp-c)"
    elif src0.exists() and len(np.load(src0, mmap_mode="r")) >= nc:
        cols[:, :S] = np.asarray(np.load(src0, mmap_mode="r")[:nc, :S], np.float32)
        p0 = root / fill(a.tile0_from) / "meta" / "c_first_tile.npy"
        if p0.exists():
            c_tiles[:, 0] = np.load(p0)[:nc]
        tile0 = f"copied from {src0.parent.name}"
    else:
        with torch.no_grad():
            for i in range(nc):
                e, g = GX.noise(shape_t, seed_t + i, device)
                c_tiles[i, 0] = GX.scalar_c(g, a, device)
                sargs = SimpleNamespace(sampler_ode_method=a.final_method, sampler_ode_steps=a.final_steps)
                cols[i, :S] = GX.rollout(T, flow, sargs, e + float(c_tiles[i, 0]), a, device)[0, 0].cpu().numpy()
        tile0 = "generated (seed + 300000 + i, as generate_baseline.py)"
    ref = float(cols[:, :S].mean())                          # population mean of the free tiles, as generate_baseline
    eps_prev = np.stack([GX.noise(shape_t, seed_t + i, device)[0][0, 0].cpu().numpy() for i in range(nc)]) \
        if a.warm_start else None                               # tile 0's noise; later the optimised noise of tile k-1
    log(f"tile 0 {tile0}; reference mean {ref:.4f}")

    # warm-up, then the joins
    e1 = GX.noise(shape_t, 0, device)[0].requires_grad_(True)
    rollout(e1, "euler", 1).square().mean().backward()
    del e1
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    flow.calls = flow.voxels = 0
    t_start = time.perf_counter()
    fit_rows = []
    bs = max(1, a.batch)

    def join(i0, i1, k):
        """D-Flow for tile k of columns i0..i1-1; returns the tiles [B, S, S, S], c, given-slice agreement."""
        s0 = k * step
        x1k = torch.zeros((i1 - i0, 1, S, S, S), device=device)
        x1k[:, 0, :Kg] = torch.from_numpy(cols[i0:i1, s0:s0 + Kg]).to(device)
        eps = torch.cat([GX.noise(shape_t, seed_t + 1000 * k + i, device)[0] for i in range(i0, i1)])
        if eps_prev is not None and a.sampler == "dflow":         # the noise that made the carried slices
            eps[:, 0, :Kg] = torch.from_numpy(eps_prev[i0:i1, step:step + Kg]).to(device)
        kmean = (x1k * known_t).sum((1, 2, 3, 4)) / known_t.sum()
        if a.column_c and not a.gp_c:                             # the column's own c, set once by tile 0
            kmean = torch.from_numpy(cols[i0:i1, :S].reshape(i1 - i0, -1).mean(1)).to(device)
        c = (a.mean_dc + (kmean - ref) / a.dc_slope / a.c_gain).view(-1, 1, 1, 1, 1)      # as warm; kept fixed
        if a.gp_c or (a.column_c and a.column_c_source == "input"):
            c = torch.from_numpy(c_tiles[i0:i1, k if a.gp_c else 0]).to(device).view(-1, 1, 1, 1, 1)
        if a.sampler == "warm":
            return warm(x1k, eps + c, c)
        parts = [slice(0, S)] if a.hold_mean == "volume" else [slice(0, Kg), slice(Kg, S)]
        halves = [slice(0, Kg), slice(Kg, S)]
        mu0 = [eps[:, :, z].mean((1, 2, 3, 4), keepdim=True) for z in parts]
        sd0 = [eps[:, :, z].std((1, 2, 3, 4), keepdim=True).clamp_min(1e-6) for z in halves]
        eps = eps.clone().requires_grad_(True)
        opt = torch.optim.Adam([eps], lr=a.lr)
        calls, it, total = 0, 0, sum(n for _, _, n in stages)
        for m, st, iters in stages:
            for _ in range(iters):
                opt.zero_grad(set_to_none=True)
                x1h = rollout(eps + c, m, st)
                pred = x1h.clamp(-1.0, 1.0) if a.clamp_mse else x1h
                data = ((pred - x1k) ** 2 * loss_w).sum((1, 2, 3, 4)) / loss_w.sum()
                if a.norm_scope == "halves":
                    reg = a.w_norm * sum((eps[:, :, z].pow(2).mean((1, 2, 3, 4)) - 1) ** 2 for z in halves) / 2
                elif a.norm_scope == "project_halves":
                    reg = 0.0 * data
                else:
                    reg = a.w_norm * (eps.pow(2).mean((1, 2, 3, 4)) - 1) ** 2
                (data + reg).sum().backward()
                if gmask is not None:
                    eps.grad.mul_(gmask)
                if a.gen_grad_blur > 0:
                    eps.grad[:, :, Kg:] = gauss_blur3d(eps.grad[:, :, Kg:], a.gen_grad_blur)
                if a.cosine_lr:
                    opt.param_groups[0]["lr"] = a.lr * lr_factor(it, total)
                opt.step()
                it += 1
                with torch.no_grad():
                    if a.hold_mean != "none":
                        for z, m0 in zip(parts, mu0):
                            eps[:, :, z] -= eps[:, :, z].mean((1, 2, 3, 4), keepdim=True) - m0
                    if a.norm_scope == "project_halves":
                        for z, s0 in zip(halves, sd0):
                            mz = eps[:, :, z].mean((1, 2, 3, 4), keepdim=True)
                            eps[:, :, z] = mz + (eps[:, :, z] - mz) * (s0 / eps[:, :, z].std((1, 2, 3, 4), keepdim=True).clamp_min(1e-6))
                calls += nfe(m, st)
        if eps_prev is not None:
            eps_prev[i0:i1] = eps.detach()[:, 0].float().cpu().numpy()
        with torch.no_grad():
            pre = rollout(eps + c, a.final_method, a.final_steps)
            agree = (((pre < 0) == (x1k < 0)).float() * known_t).sum((1, 2, 3, 4)) / known_t.sum()
            out = known_t * x1k + (1 - known_t) * pre
        calls += nfe(a.final_method, a.final_steps)
        return out[:, 0].float().cpu().numpy(), c.view(-1).cpu().numpy(), agree.cpu().numpy(), calls

    @torch.no_grad()
    def warm(x1k, x0, c):
        """generate_baseline.py's 'warm' sampler: the given region follows base -> x1k with data weight
        lead + (1 - lead) t, overwritten after every network call; given slices pasted back at the end."""
        B, lam, dt = x1k.shape[0], float(a.lead), 1.0 / a.final_steps

        def blend(x, t):
            tau = lam + (1.0 - lam) * t
            return known_t * ((1.0 - tau) * x0 + tau * x1k) + (1.0 - known_t) * x

        def call(t, x):
            with amp():
                return flow(t=torch.full((B,), t, device=device), x=x, y=None).float()

        x = blend(x0, 0.0)
        for k in range(a.final_steps):
            t = k * dt
            v = call(t, x)
            if a.final_method == "midpoint":
                x = x + dt * call(t + 0.5 * dt, blend(x + 0.5 * dt * v, t + 0.5 * dt))
            else:
                x = x + dt * v
            x = blend(x, t + dt)
        agree = (((x < 0) == (x1k < 0)).float() * known_t).sum((1, 2, 3, 4)) / known_t.sum()
        out = known_t * x1k + (1 - known_t) * x
        return (out[:, 0].float().cpu().numpy(), c.view(-1).cpu().numpy(), agree.cpu().numpy(),
                nfe(a.final_method, a.final_steps))

    calls_per_tile = 0
    for k in range(1, a.n_tiles):
        s0 = k * step
        t_k = time.perf_counter()
        i = 0
        while i < nc:
            i1 = min(nc, i + bs)
            try:
                tiles, cs, ag, calls_per_tile = join(i, i1, k)
            except RuntimeError as e:
                if "out of memory" not in str(e).lower() or bs == 1:
                    raise
                if cuda:
                    torch.cuda.empty_cache()
                bs = max(1, bs // 2)
                log(f"  [OOM] batch -> {bs}")
                continue
            cols[i:i1, s0:s0 + S] = tiles
            c_tiles[i:i1, k] = cs
            fit_rows += [{"column": j, "tile": k, "c": float(cs[j - i]), "given_slices_agreement": float(ag[j - i])}
                         for j in range(i, i1)]
            i = i1
            if cuda:
                torch.cuda.empty_cache()
        agk = np.mean([r["given_slices_agreement"] for r in fit_rows if r["tile"] == k])
        log(f"  tile {k} (z {s0}-{s0 + S - 1}, join at {s0 + Kg}): {time.perf_counter() - t_k:.0f}s, "
            f"given slices reproduced {agk:.3f}")
    if cuda:
        torch.cuda.synchronize(device)
    secs = time.perf_counter() - t_start
    cost = {"seconds_total": round(secs, 1), "seconds_per_column": round(secs / nc, 1),
            "seconds_per_join": round(secs / nc / max(1, a.n_tiles - 1), 2),
            "sampler_calls_per_join": calls_per_tile,
            "network_evals_per_join_incl_recompute": round(flow.voxels / S ** 3 / nc / max(1, a.n_tiles - 1), 1),
            "peak_memory_gb": round(torch.cuda.max_memory_allocated(device) / 2 ** 30, 2) if cuda else None,
            "batch": bs, "note": "joins only; tile 0 " + tile0}
    log(f"  cost {cost}")

    # save, in the format of generate_baseline.py's tiling sets
    tile_meta = {"tile_size": S, "known": Kg, "carried": K, "regenerated_carried": int(a.drop_face), "step": step,
                 "n_tiles": a.n_tiles, "length": L, "axis": 0, "seam_positions": seams, "blend_band": 0,
                 "column_c": bool(a.column_c)}
    folder = root / f"bl_tiled_z{L}_{kind}{a.tag}"
    common = {"created": datetime.now().isoformat(timespec="seconds"), "ckpt": str(Path(a.ckpt).resolve()),
              "ckpt_sha256": GX.sha256(a.ckpt), "git_commit": GX.git_commit(), "model": info,
              "sampler": {"method": a.final_method, "steps": a.final_steps, "nfe": nfe(a.final_method, a.final_steps)},
              "prior": {"sigma_dc": a.sigma_dc, "mean_dc": a.mean_dc}, "amp_bf16": not a.no_amp,
              "torch": torch.__version__, "args": vars(a), "script": "dflow_tiling.py",
              "gpu": torch.cuda.get_device_name(device) if cuda else None}
    GX.save_set(folder, list(cols), {**common, "track": "tiling", "variant": kind, "n": nc, "tiling": tile_meta,
                                     "reference_mean": ref, "tile0": tile0, "cost": cost,
                                     "sampler_at_joins": a.sampler, "lead": a.lead if a.sampler == "warm" else None,
                                     "dflow": {"stages": stages, "lr": a.lr, "w_norm": a.w_norm,
                                               "hold_mean": a.hold_mean, "fit_c": False,
                                               "drop_face": a.drop_face, "column_c": a.column_c,
                                               "column_c_source": a.column_c_source, "gp_c": a.gp_c,
                                               "warm_start": a.warm_start, "norm_scope": a.norm_scope,
                                               "gen_grad_margin": a.gen_grad_margin, "gen_grad_blur": a.gen_grad_blur,
                                               "cosine_lr": a.cosine_lr, "seam_boost": a.seam_boost,
                                               "clamp_mse": a.clamp_mse}},
                a, {"c_first_tile": c_tiles[:, 0], "c_tiles": c_tiles},
                index_rows=[{"i": i, "eps_seed_tile0": seed_t + i} for i in range(nc)])
    (folder / "meta" / "tiling.json").write_text(json.dumps(tile_meta, indent=2))
    with open(folder / "meta" / "join_fit.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(fit_rows[0]))
        w.writeheader()
        w.writerows(fit_rows)
    log(f"  saved {folder}")

    run_checks(cols, S, step, L, seams, cost, root, rep, a, GX, log, kind)


def run_checks(cols, S, step, L, seams, cost, root, rep, a, GX, log, kind="dflow"):
    nc = len(cols)
    fill = lambda t: t.format(L=L)
    first_tile = S
    res = {kind: column_measures(cols < 0, seams, step, first_tile)}
    res[kind]["cost"] = cost
    res[kind]["seams"] = seams
    for name in [fill(s) for s in a.compare_sets] + [fill(a.onepass)]:
        p = root / name / "volumes.npy"
        if not p.exists():
            log(f"  {name} not found, skipped")
            continue
        v = np.load(p, mmap_mode="r")
        n = min(nc, len(v))
        if v.shape[1] != L:
            log(f"  {name}: length {v.shape[1]}, not {L}; skipped")
            continue
        key = name.replace(f"bl_tiled_z{L}_", "").replace(f"bl_onepass_z{L}", "onepass")
        if key in res:                                           # e.g. the first D-Flow run next to this one
            key += "_first"
        tj = root / name / "meta" / "tiling.json"            # each tiled set at its own joins; one-pass at ours
        own = json.loads(tj.read_text()).get("seam_positions", seams) if tj.exists() and key != "onepass" else seams
        res[key] = column_measures(np.asarray(v[:n]) < 0, own, step, first_tile)
        res[key]["seams"] = own
        rj = root / name / "meta" / "run.json"
        res[key]["cost"] = json.loads(rj.read_text()).get("cost") if rj.exists() else None
    if not a.gt128:
        log("  no real 128^3 cubes (--gt128 / CSF_GT128 empty): the real column of the report stays empty")
    else:
        try:
            gt, _ = GX.load_cubes(a.gt128, 128, a.n_gt128, a)
            res["real128"] = real_measures(np.asarray(gt, np.float32), step)
        except SystemExit as e:
            log(f"  real 128^3 cubes not used: {e}")
    write_report(rep, res, seams, step, L, a, log, kind)
    log(f"\nreport: {rep}")


def write_report(rep, res, seams, step, L, a, log, kind="dflow"):
    (rep / "summary.json").write_text(json.dumps(res, indent=2, default=float))
    names = [n for n in res if n != "real128"]
    with open(rep / "profiles.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["z"] + names)
        for z in range(L):
            w.writerow([z] + [f"{res[n]['profile'][z]:.5f}" for n in names])
    op, rl = res.get("onepass"), res.get("real128")
    f = lambda v, s="{:.2f}": "n/a" if v is None or (isinstance(v, float) and math.isnan(v)) else s.format(v)
    rel = lambda v, r: None if r in (None, 0) or v is None or (isinstance(r, float) and math.isnan(r)) else v / r
    cols = names + (["real 128^3"] if rl else [])
    Lm = [f"# Tiling with D-Flow at every join", "",
          f"Model `{a.model_tag}`, {res[kind]['cost'].get('seconds_per_column')} s per column. "
          f"Columns {L} slices long, {len(seams) + 1} tiles of 64; this run's joins at {', '.join(map(str, seams))}. "
          "Every tiled set is measured at its own joins (from its meta/tiling.json); one-pass columns at this run's. "
          "All tiled sets share tile 0 and the starting noise of every tile; one-pass columns are "
          "generated in one go (no joins) and show the model's own statistics.", "",
          "| measure | better | " + " | ".join(cols) + " |", "|---|---" + "|---" * len(cols) + "|"]

    def row(label, better, vals, real=None):
        Lm.append(f"| {label} | {better} | " + " | ".join(vals) + (f" | {real}" if rl else "") + " |")

    row("porosity", "close to real", [f(res[n]["porosity"], "{:.3f}") for n in names], f(rl and rl["porosity"], "{:.3f}"))
    row("seam jump / bulk jump", "1 = invisible joins", [f(res[n]["seam_jump_over_bulk"]) for n in names], "")
    for d in (1, 2, 4):
        row(f"continuation {d} slice{'s' if d > 1 else ''} past a join / one-pass", "closer to 1",
            [f(rel(res[n]["continuation"][d], op and op["continuation"][d])) for n in names],
            f(rel(rl["continuation"][d], op and op["continuation"][d])) if rl else None)
    row("weakest slice-to-slice link near each join / bulk, ÷ one-pass", "1 = no join visible",
        [f(rel(res[n]["weakest_link_over_bulk"], op and op["weakest_link_over_bulk"])) for n in names], "")
    pat = lambda n: res[n]["period_pattern"]
    lo = lambda n: int(np.argmin(pat(n)))
    sgn = lambda q: q - step if q > step // 2 else q
    row(f"porosity pattern in each {step}-slice period: lowest point (slices from the join) and depth", "flat",
        [f"{sgn(lo(n)):+d}: {pat(n)[lo(n)]:+.3f}" for n in names], "")
    row(f"correlation of slices {step} apart", "close to one-pass",
        [f(res[n]["lag_corr"][step], "{:.3f}") for n in names], f(rl and rl["lag_corr"][step], "{:.3f}"))
    row(f"porosity profile, power at the {step}-slice period / neighbours", "close to one-pass",
        [f(res[n]["period_power_ratio"]) for n in names], "")
    row("porosity drift per 32-slice block along the column", "close to 0",
        [f(res[n]["drift_per_block"], "{:+.4f}") for n in names], "")
    row("spread of 32-slice block porosity within a column", "close to real",
        [f(res[n]["block_sd_within_column"], "{:.4f}") for n in names], f(rl and rl["block_sd_within_column"], "{:.4f}"))
    row("isolated solid voxels per 1000 pore voxels: whole column / first 8 slices after joins / away from joins",
        "close to real", [f"{1000 * res[n]['speckle']:.2f} / {1000 * res[n]['speckle_after_joins']:.2f} / "
                          f"{1000 * res[n]['speckle_away_from_joins']:.2f}" for n in names],
        f"{1000 * rl['speckle']:.2f}" if rl else None)
    row("interface density / one-pass", "close to 1",
        [f(rel(res[n]["interface"], op and op["interface"])) for n in names],
        f(rel(rl["interface"], op and op["interface"])) if rl else None)
    cost = [(res[n].get("cost") or {}) for n in names]
    row("seconds per column", "", [str(c.get("seconds_per_column", c.get("seconds_per_volume", "n/a"))) for c in cost], "")
    Lm += ["", "Continuation: correlation between the last carried slice of each join and the slice d past it, "
           "averaged over joins and columns, divided by the same at the same planes of the one-pass columns. "
           f"Correlation of slices {step} apart: slices beyond the first tile, averaged; a repeating pattern "
           "(cycling) raises it above one-pass. Real 128^3: the same measures on the real cubes (no joins).", "",
           "Weakest link: lowest slice-to-slice correlation from 10 slices before to 4 after each join, over the "
           "median elsewhere, divided by the same in the one-pass columns; it finds a join wherever the sampler "
           "put it (the fixed sampler rewrites the last carried slices, so its join is not at the nominal plane).",
           "",
           "Files: `profiles.csv`, `summary.json`, `porosity_profile.png`, `period_pattern.png`, "
           "`adjacent_correlation.png`, `join_continuation.png`, `lag_correlation.png`."]
    (rep / "summary.md").write_text("\n".join(Lm))
    log("\n" + "\n".join(Lm))
    try:
        plots(rep, res, seams, step, L)
    except Exception as e:
        log(f"  plots skipped: {e}")


def plots(rep, res, seams, step, L):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, grid, paper = "#1B2430", "#DDD8CD", "#F7F5F0"
    colour = {"dflow": "#2563B5", "warm": "#C0632B", "fixed": "#8A5BB0", "onepass": "#6B7785", "real128": ink,
              "warmdt": "#D99A2B", "dflow_first": "#7FA6D9"}
    label = {"dflow": "D-Flow tiling", "warm": "warm tiling", "fixed": "fixed tiling", "onepass": "one pass (no joins)",
             "real128": "real 128³", "warmdt": "warm, face dropped", "dflow_first": "D-Flow, first run"}
    plt.rcParams.update({"figure.facecolor": paper, "axes.facecolor": paper, "savefig.facecolor": paper,
                         "axes.grid": True, "grid.color": grid, "axes.spines.top": False,
                         "axes.spines.right": False, "font.size": 12})
    names = [n for n in res if n != "real128"]
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for s in seams:
        ax.axvline(s, color=ink, lw=0.6, ls=":")
    for n in names:
        ax.plot(res[n]["profile"], color=colour.get(n, "#999"), lw=1.8 if n == "dflow" else 1.2, label=label.get(n, n))
    ax.set_xlabel("z (slices along the column); dotted = joins")
    ax.set_ylabel("porosity (mean over columns)")
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(rep / "porosity_profile.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for n in names + (["real128"] if "real128" in res else []):
        c = res[n]["continuation"]
        d = sorted(int(k) for k in c)
        ax.plot(d, [c[k] for k in d], marker="o", ms=4, lw=2, color=colour.get(n, "#999"), label=label.get(n, n),
                ls="--" if n in ("onepass", "real128") else "-")
    ax.set_xlabel("slices past the join")
    ax.set_ylabel("correlation with the last carried slice")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(rep / "join_continuation.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for n in names + (["real128"] if "real128" in res else []):
        c = res[n]["lag_corr"]
        d = sorted(int(k) for k in c)
        ax.plot(d, [c[k] for k in d], lw=2, color=colour.get(n, "#999"), label=label.get(n, n),
                ls="--" if n in ("onepass", "real128") else "-")
    ax.axvline(step, color=ink, lw=0.6, ls=":")
    ax.set_xlabel("distance between slices (beyond the first tile)")
    ax.set_ylabel("slice correlation")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(rep / "lag_correlation.png", dpi=150)
    plt.close(fig)
    # porosity pattern within the period, and slice-to-slice correlation along the column
    fig, ax = plt.subplots(figsize=(8, 4.5))
    q = np.arange(step)
    q = np.where(q > step // 2, q - step, q)
    o = np.argsort(q)
    for n in names:
        ax.plot(q[o], np.asarray(res[n]["period_pattern"])[o], lw=2, marker="o", ms=3, color=colour.get(n, "#999"),
                label=label.get(n, n), ls="--" if n == "onepass" else "-")
    ax.axvline(0, color=ink, lw=0.6, ls=":")
    ax.axhline(0, color=ink, lw=0.6)
    ax.set_xlabel("slices from the join (negative = carried side)")
    ax.set_ylabel("porosity minus column mean")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(rep / "period_pattern.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for s_ in seams:
        ax.axvline(s_, color=ink, lw=0.6, ls=":")
    for n in names:
        ax.plot(np.arange(L - 1) + 0.5, res[n]["adjacent_corr_profile"], lw=1.6 if n == "dflow" else 1.1,
                color=colour.get(n, "#999"), label=label.get(n, n))
    ax.set_xlabel("z (between slice z and z + 1); dotted = joins")
    ax.set_ylabel("slice-to-slice correlation")
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(rep / "adjacent_correlation.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
