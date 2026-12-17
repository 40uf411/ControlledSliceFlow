#!/usr/bin/env python3
"""Part D: Micro-benchmark (in-training) and Full Benchmark (post-training) for conditional models.

Tasks:
  T1z : single real XY slice at z = 32 (priority)
  T1x : single real YZ slice at x = 32
  T2  : real slab z = 0..31 (same as D-Flow)
  T3  : L region (z < 24 or x < 24)
  T4  : corner (z < 24 or x < 24 or y < 24)
  U   : no condition; fixed c grid of 20 values in [-0.28, +0.28]

Measures:
  - Given voxels reproduced (share with right binary phase, BEFORE paste-back);
  - Continuation at d = 1, 2, 4 divided by the source cube's correlation;
  - Interface density of generated part (raw and / source), isolated voxels per 1000;
  - Porosity link (T2): slope of generated-part porosity on given-part porosity;
  - No leak: agreement of generated part with hidden truth vs agreement between two seeds;
  - U: S_V (13-dir Cauchy-Crofton), chi_V (x1e3, 26-conn solid / 6-conn pore), porosity spread vs
       real 64^3 ($CSF_GT64), and gain = slope(porosity on c) / -0.5.

Full benchmark saves each task as a baseline set ``bl_cond_<task>_<run-tag>``
(volumes.npy, meta/{source.npy, index.csv, seam.json, run.json}) plus summary.json / summary.md.

Usage (workstation, after training):
  python tools/bench_cond.py --ckpt outputs/cond_ft_v1/cfm/p3D/ckpt_ema.pth \
      --run-tag cond_ft_v1 --model-tag unet_base_cond_ft_v1 \
      --sources "$CSF_OUT/carbonate/unet_base_e100_mid4/baseline/bl_inpaint_real_dflow_c2f4_fixc_holdhalves/meta/source.npy" \
      --gt64 "$CSF_GT64" --out-root "$CSF_OUT" --unet-fast
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from flow_matching.models.backbones import load_flow_from_checkpoint
from generation.sample_cond import (
    TASKS,
    WARM_SEEDS_PER_SRC,
    add_speed_args,
    apply_speed_args,
    load_source_cubes,
    make_task_mask,
    resolve_noise_fn,
    sample_cond_midpoint,
    save_baseline_set,
)

# =====================================================================
# Standalone 3D Minkowski S_V & chi_V (exact match to microstructure_toolkit)
# =====================================================================
_DIRS13 = np.array([
    (1, 0, 0), (0, 1, 0), (0, 0, 1),
    (1, 1, 0), (1, -1, 0), (1, 0, 1), (1, 0, -1), (0, 1, 1), (0, 1, -1),
    (1, 1, 1), (1, 1, -1), (1, -1, 1), (1, -1, -1),
])
_W13 = np.array([0.091556] * 3 + [0.073961] * 6 + [0.070391] * 4)
_W13 = _W13 / _W13.sum()
_CUBE = [(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)]


def _build_lut3d_conn6() -> np.ndarray:
    lut = np.zeros(256, dtype=np.float64)
    for cfg in range(256):
        on = {_CUBE[b] for b in range(8) if (cfg >> b) & 1}
        v = len(on) / 8.0
        e = sum(
            1 for p in _CUBE for ax in range(3)
            if p[ax] == 0 and p in on and tuple(p[k] + (k == ax) for k in range(3)) in on
        ) / 4.0
        f = 0
        for ax in range(3):
            for side in (0, 1):
                face = [p for p in _CUBE if p[ax] == side]
                f += all(p in on for p in face)
        c = 1.0 if len(on) == 8 else 0.0
        lut[cfg] = v - e + f / 2.0 - c
    return lut


_LUT_CHI6 = _build_lut3d_conn6()


def minkowski_sv_chiv(pore_bool: np.ndarray) -> tuple[float, float]:
    """Return (S_V, chi_V) for a 3D binary pore volume (6-conn pore = 26-conn solid)."""
    X = pore_bool.astype(np.bool_)
    sv = 0.0
    for d, w in zip(_DIRS13, _W13):
        a, b = [], []
        for n, s in zip(X.shape, d):
            if s >= 0:
                a.append(slice(0, n - s)); b.append(slice(s, n))
            else:
                a.append(slice(-s, n)); b.append(slice(0, n + s))
        pl = float((X[tuple(a)] != X[tuple(b)]).mean()) / float(np.linalg.norm(d))
        sv += 2.0 * float(w) * pl

    # 2x2x2 configuration histogram -> exact chi_V density
    code = np.zeros((X.shape[0] - 1, X.shape[1] - 1, X.shape[2] - 1), dtype=np.uint8)
    for bit, (di, dj, dk) in enumerate(_CUBE):
        sl = (
            slice(di, X.shape[0] - 1 + di),
            slice(dj, X.shape[1] - 1 + dj),
            slice(dk, X.shape[2] - 1 + dk),
        )
        code |= (X[sl].astype(np.uint8) << bit)
    hist = np.bincount(code.ravel(), minlength=256)
    chiv = float(np.dot(hist, _LUT_CHI6) / max(1, code.size))
    return sv, chiv


# =====================================================================
# Task evaluation metrics
# =====================================================================
def _pearson_2d(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    am = af - af.mean()
    bm = bf - bf.mean()
    den = float(np.linalg.norm(am) * np.linalg.norm(bm))
    if den < 1e-12:
        return 0.0
    return float(np.dot(am, bm) / den)


def continuation_for_volume(pore_vol: np.ndarray, task: str, dists: tuple[int, ...] = (1, 2, 4)) -> dict[int, float]:
    """Compute mean Pearson correlation at distances d from the given face(s) for one binary cube."""
    S = pore_vol.shape[0]
    half = S // 2
    c = int(round(S * 24 / 64))
    out: dict[int, float] = {}
    for d in dists:
        vals: list[float] = []
        if task == "T1z":
            if half + d < S:
                vals.append(_pearson_2d(pore_vol[half, :, :], pore_vol[half + d, :, :]))
            if half - d >= 0:
                vals.append(_pearson_2d(pore_vol[half, :, :], pore_vol[half - d, :, :]))
        elif task == "T1x":
            if half + d < S:
                vals.append(_pearson_2d(pore_vol[:, :, half], pore_vol[:, :, half + d]))
            if half - d >= 0:
                vals.append(_pearson_2d(pore_vol[:, :, half], pore_vol[:, :, half - d]))
        elif task == "T2":
            if half - 1 + d < S:
                vals.append(_pearson_2d(pore_vol[half - 1, :, :], pore_vol[half - 1 + d, :, :]))
        elif task == "T3":
            # z-face (z=c-1 -> c-1+d, unknown x>=c) and x-face (x=c-1 -> c-1+d, unknown z>=c)
            if c - 1 + d < S:
                vals.append(_pearson_2d(pore_vol[c - 1, :, c:], pore_vol[c - 1 + d, :, c:]))
                vals.append(_pearson_2d(pore_vol[c:, :, c - 1], pore_vol[c:, :, c - 1 + d]))
        elif task == "T4":
            # All 3 faces (z=c-1, y=c-1, x=c-1) restricted to the unknown octant [c:, c:, c:]
            if c - 1 + d < S:
                vals.append(_pearson_2d(pore_vol[c - 1, c:, c:], pore_vol[c - 1 + d, c:, c:]))
                vals.append(_pearson_2d(pore_vol[c:, c - 1, c:], pore_vol[c:, c - 1 + d, c:]))
                vals.append(_pearson_2d(pore_vol[c:, c:, c - 1], pore_vol[c:, c:, c - 1 + d]))
        out[d] = float(np.mean(vals)) if vals else 0.0
    return out


def interface_and_isolated_masked(pore_vol: np.ndarray, unk_mask: np.ndarray) -> tuple[float, float]:
    """Interface density and 6-neighbour isolated voxels (per 1000) strictly inside unk_mask (bool)."""
    v = pore_vol.astype(np.bool_)
    u = unk_mask.astype(np.bool_)
    # Interface density over adjacent pairs where BOTH endpoints lie in unk_mask
    pairs_diff, pairs_tot = 0, 0
    for ax in range(3):
        sl0 = [slice(None)] * 3; sl1 = [slice(None)] * 3
        sl0[ax] = slice(0, -1); sl1[ax] = slice(1, None)
        both_u = u[tuple(sl0)] & u[tuple(sl1)]
        pairs_tot += int(both_u.sum())
        pairs_diff += int(((v[tuple(sl0)] != v[tuple(sl1)]) & both_u).sum())
    iface = float(pairs_diff / max(1, pairs_tot))

    # 6-neighbour isolated voxels (strictly interior 1:-1 in all 3 axes, restricted to unk_mask)
    c = v[1:-1, 1:-1, 1:-1]
    u_int = u[1:-1, 1:-1, 1:-1]
    iso = (
        (c != v[:-2, 1:-1, 1:-1]) & (c != v[2:, 1:-1, 1:-1])
        & (c != v[1:-1, :-2, 1:-1]) & (c != v[1:-1, 2:, 1:-1])
        & (c != v[1:-1, 1:-1, :-2]) & (c != v[1:-1, 1:-1, 2:])
    )
    iso_rate = 1000.0 * float((iso & u_int).sum() / max(1, int(u_int.sum())))
    return iface, iso_rate


def evaluate_cond_task(
    task: str,
    post_vols: np.ndarray,       # [N, S, S, S] float32
    pre_vols: np.ndarray,        # [N, S, S, S] float32 (before paste-back)
    sources: np.ndarray,         # [N_src, S, S, S] float32
    src_indices: list[int],
    seed_indices: list[int],
    mask_np: np.ndarray,         # [S, S, S] float32
) -> dict:
    """Compute all Part D metrics for one conditioned task (T1z, T1x, T2, T3, T4)."""
    m_bool = mask_np > 0.5
    u_bool = ~m_bool
    src_pore_all = sources < 0.0

    # Real continuation reference over the used source cubes
    used_srcs = sorted(set(src_indices))
    real_cont = {d: float(np.mean([continuation_for_volume(src_pore_all[si], task)[d] for si in used_srcs])) for d in (1, 2, 4)}

    per_vol = []
    phi_given_list, phi_gen_list = [], []
    by_src: dict[int, list[np.ndarray]] = {}

    for i, (si, s_idx) in enumerate(zip(src_indices, seed_indices)):
        gp = post_vols[i] < 0.0
        pp = pre_vols[i] < 0.0
        sp = src_pore_all[si]
        repr_acc = float((pp[m_bool] == sp[m_bool]).mean())
        cont = continuation_for_volume(gp, task)
        if_g, iso_g = interface_and_isolated_masked(gp, u_bool)
        if_s, iso_s = interface_and_isolated_masked(sp, u_bool)
        hidden_agree = float((gp[u_bool] == sp[u_bool]).mean())
        phi_g = float(gp[u_bool].mean())
        phi_k = float(sp[m_bool].mean())
        phi_given_list.append(phi_k)
        phi_gen_list.append(phi_g)
        by_src.setdefault(si, []).append(gp)
        per_vol.append({
            "i": i, "gt_index": si, "seed_index": s_idx,
            "reproduced": repr_acc,
            "cont_d1": cont[1], "cont_d2": cont[2], "cont_d4": cont[4],
            "interface_gen": if_g, "interface_ratio": if_g / max(if_s, 1e-8),
            "isolated_per_1000": iso_g, "isolated_real_per_1000": iso_s,
            "hidden_truth_agree": hidden_agree,
            "phi_given": phi_k, "phi_gen": phi_g,
        })

    # Seed-to-seed agreement on the unknown region (no-leak check when >=2 seeds)
    s2s = []
    for si, glist in by_src.items():
        if len(glist) >= 2:
            s2s.append(float((glist[0][u_bool] == glist[1][u_bool]).mean()))

    summary = {
        "task": task,
        "n": len(per_vol),
        "reproduced": float(np.mean([r["reproduced"] for r in per_vol])),
        "cont_d1_raw": float(np.mean([r["cont_d1"] for r in per_vol])),
        "cont_d2_raw": float(np.mean([r["cont_d2"] for r in per_vol])),
        "cont_d4_raw": float(np.mean([r["cont_d4"] for r in per_vol])),
        "cont_d1": float(np.mean([r["cont_d1"] for r in per_vol]) / max(real_cont[1], 1e-8)),
        "cont_d2": float(np.mean([r["cont_d2"] for r in per_vol]) / max(real_cont[2], 1e-8)),
        "cont_d4": float(np.mean([r["cont_d4"] for r in per_vol]) / max(real_cont[4], 1e-8)),
        "cont_real_d1_d2_d4": [real_cont[1], real_cont[2], real_cont[4]],
        "interface_gen": float(np.mean([r["interface_gen"] for r in per_vol])),
        "interface_ratio": float(np.mean([r["interface_ratio"] for r in per_vol])),
        "isolated_per_1000": float(np.mean([r["isolated_per_1000"] for r in per_vol])),
        "isolated_real_per_1000": float(np.mean([r["isolated_real_per_1000"] for r in per_vol])),
        "hidden_truth_agree": float(np.mean([r["hidden_truth_agree"] for r in per_vol])),
        "seed_to_seed_agree": float(np.mean(s2s)) if s2s else None,
        "phi_gen_mean": float(np.mean(phi_gen_list)),
    }
    if task == "T2" and np.std(phi_given_list) > 1e-6:
        summary["porosity_slope"] = float(np.polyfit(phi_given_list, phi_gen_list, 1)[0])
        real_k = [float(src_pore_all[si][m_bool].mean()) for si in used_srcs]
        real_u = [float(src_pore_all[si][u_bool].mean()) for si in used_srcs]
        summary["porosity_slope_real"] = float(np.polyfit(real_k, real_u, 1)[0]) if np.std(real_k) > 1e-6 else 0.0
    else:
        summary["porosity_slope"] = 0.0
    return {"summary": summary, "per_volume": per_vol}


def evaluate_uncond_task(vols: np.ndarray, c_grid: np.ndarray, gt64_dir: str | Path | None = None) -> dict:
    """Evaluate task U: S_V, chi_V (x1e3), porosity spread vs GT64, and gain = slope(phi on c) / -0.5."""
    phis, svs, chis = [], [], []
    for i in range(len(vols)):
        p = vols[i] < 0.0
        phis.append(float(p.mean()))
        sv, chiv = minkowski_sv_chiv(p)
        svs.append(sv)
        chis.append(chiv * 1e3)
    phis_a = np.asarray(phis, dtype=np.float64)
    slope = float(np.polyfit(c_grid.astype(np.float64), phis_a, 1)[0]) if np.std(c_grid) > 1e-6 else 0.0
    gain = slope / -0.5

    real_sv, real_chi, real_phi_std = 0.2828, -0.694, 0.050
    if gt64_dir and Path(gt64_dir).is_dir():
        gt_files = sorted(Path(gt64_dir).glob("*.npy"))
        if gt_files:
            r_phis, r_svs, r_chis = [], [], []
            for f in gt_files:
                rp = (np.squeeze(np.load(f)) == 0)
                r_phis.append(float(rp.mean()))
                sv, chiv = minkowski_sv_chiv(rp)
                r_svs.append(sv); r_chis.append(chiv * 1e3)
            real_sv = float(np.mean(r_svs))
            real_chi = float(np.mean(r_chis))
            real_phi_std = float(np.std(r_phis))

    return {
        "summary": {
            "task": "U",
            "n": int(len(vols)),
            "porosity_mean": float(phis_a.mean()),
            "porosity_std": float(phis_a.std()),
            "real_porosity_std": real_phi_std,
            "S_V": float(np.mean(svs)),
            "real_S_V": real_sv,
            "S_V_ratio": float(np.mean(svs) / max(real_sv, 1e-8)),
            "chi_V_x1e3": float(np.mean(chis)),
            "real_chi_V_x1e3": real_chi,
            "gain": float(gain),
        },
        "per_volume": [
            {"i": i, "c": float(c_grid[i]), "porosity": phis[i], "S_V": svs[i], "chi_V_x1e3": chis[i]}
            for i in range(len(vols))
        ],
    }


# =====================================================================
# Micro-benchmark (called by train.py every 2 epochs & at end)
# =====================================================================
U_MICRO_N = 20


@torch.no_grad()
def run_uncond_micro(
    model: torch.nn.Module,
    gt64_dir: str | Path | None,
    device: torch.device,
    *,
    use_amp: bool = True,
    batch: int = 4,
    steps: int = 4,
    seed: int = 0,
    gx_module: str | None = "generate_experiments",
    size: int = 64,
) -> dict:
    """Task U on a FIXED set of 20 noise/c draws (seed + 100_000 + i, c on a fixed grid).

    The draws are identical on every call, so two calls (e.g. step 0 and epoch N) are a
    paired comparison: their S_V difference reflects the model, not sampling noise.
    """
    was_training = model.training
    model.eval()
    noise_fn, _ = resolve_noise_fn(gx_module)
    S = int(size)
    c_grid = np.linspace(-0.28, 0.28, U_MICRO_N, dtype=np.float32)
    u_list = []
    for i0 in range(0, len(c_grid), batch):
        i1 = min(len(c_grid), i0 + batch)
        eps = torch.cat([noise_fn((1, S, S, S), seed + 100_000 + i, device) for i in range(i0, i1)], dim=0)
        ct = torch.from_numpy(c_grid[i0:i1]).to(device).view(-1, 1, 1, 1, 1)
        post, _ = sample_cond_midpoint(model, eps + ct, steps=steps, device=device, use_amp=use_amp, paste_back=False)
        u_list.append(post[:, 0].cpu().numpy())
    if was_training:
        model.train()
    return evaluate_uncond_task(np.concatenate(u_list, 0), c_grid, gt64_dir=gt64_dir)["summary"]


@torch.no_grad()
def run_micro_benchmark(
    model: torch.nn.Module,
    source_path: str | Path,
    gt64_dir: str | Path | None,
    device: torch.device,
    *,
    use_amp: bool = True,
    epoch: int = 0,
    step: int = 0,
    n_src: int = 16,
    batch: int = 4,
    steps: int = 4,
    seed: int = 0,
    gx_module: str | None = "generate_experiments",
    out_csv: Path | None = None,
) -> dict[str, float]:
    """Sources 0..15, seed 0, tasks T1z and T2, plus U (20 fixed c values); appends one row to bench.csv."""
    was_training = model.training
    model.eval()
    noise_fn, _ = resolve_noise_fn(gx_module)
    sources = load_source_cubes(source_path, n_max=n_src)
    S = int(sources.shape[-1])
    t0 = time.perf_counter()

    res_by_task = {}
    for task in ("T1z", "T2"):
        mask_np, _ = make_task_mask(task, S)
        mask_1 = torch.from_numpy(mask_np).to(device).view(1, 1, S, S, S)
        post_list, pre_list = [], []
        for i0 in range(0, len(sources), batch):
            i1 = min(len(sources), i0 + batch)
            eps = torch.cat([noise_fn((1, S, S, S), seed + 200_000 + si * WARM_SEEDS_PER_SRC, device) for si in range(i0, i1)], dim=0)
            xk = torch.from_numpy(sources[i0:i1, None]).to(device) * mask_1
            mk = mask_1.expand(i1 - i0, -1, -1, -1, -1)
            cp = torch.ones(i1 - i0, device=device)
            post, pre = sample_cond_midpoint(model, eps, xk, mk, cp, steps=steps, device=device, use_amp=use_amp, paste_back=True)
            post_list.append(post[:, 0].cpu().numpy())
            pre_list.append(pre[:, 0].cpu().numpy())
        res_by_task[task] = evaluate_cond_task(
            task, np.concatenate(post_list, 0), np.concatenate(pre_list, 0),
            sources, list(range(len(sources))), [0] * len(sources), mask_np,
        )["summary"]

    # Task U: 20 fixed c values in [-0.28, +0.28] (same draws every call: paired across epochs)
    u_sum = run_uncond_micro(model, gt64_dir, device, use_amp=use_amp, batch=batch, steps=steps,
                             seed=seed, gx_module=gx_module, size=S)

    row = {
        "epoch": int(epoch),
        "step": int(step),
        "seconds": round(time.perf_counter() - t0, 2),
        "T1z_reproduced": res_by_task["T1z"]["reproduced"],
        "T1z_cont_d1": res_by_task["T1z"]["cont_d1"],
        "T1z_cont_d2": res_by_task["T1z"]["cont_d2"],
        "T1z_cont_d4": res_by_task["T1z"]["cont_d4"],
        "T1z_iface_ratio": res_by_task["T1z"]["interface_ratio"],
        "T1z_iso_1k": res_by_task["T1z"]["isolated_per_1000"],
        "T2_reproduced": res_by_task["T2"]["reproduced"],
        "T2_cont_d1": res_by_task["T2"]["cont_d1"],
        "T2_cont_d2": res_by_task["T2"]["cont_d2"],
        "T2_cont_d4": res_by_task["T2"]["cont_d4"],
        "T2_iface_ratio": res_by_task["T2"]["interface_ratio"],
        "T2_iso_1k": res_by_task["T2"]["isolated_per_1000"],
        "T2_porosity_slope": res_by_task["T2"]["porosity_slope"],
        "U_SV": u_sum["S_V"],
        "real_SV": u_sum["real_S_V"],
        "U_chiV_x1e3": u_sum["chi_V_x1e3"],
        "U_phi_std": u_sum["porosity_std"],
        "U_gain": u_sum["gain"],
    }
    if out_csv is not None:
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        write_hdr = not out_csv.exists()
        with open(out_csv, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(row.keys()))
            if write_hdr:
                w.writeheader()
            w.writerow(row)
    if was_training:
        model.train()
    return row


# =====================================================================
# Full benchmark CLI (sources 0..29, seeds 0 & 1, all 6 tasks)
# =====================================================================
def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Full benchmark for conditional model (all 6 tasks, saves baseline sets).")
    p.add_argument("--ckpt", default=None, help="Path to conditional checkpoint (ckpt_ema.pth or ckpt_epoch_*.pth)")
    p.add_argument("--synthetic", action="store_true", help="Random conditional weights (CPU CI test)")
    p.add_argument("--run-tag", required=True, help="Tag appended to output set names: bl_cond_<task>_<run-tag>")
    p.add_argument("--model-tag", default=None, help="Baseline folder under $CSF_OUT/<material>/<model-tag> (default: cond_<run-tag>)")
    p.add_argument("--sources", required=True, help="Path to real 30-cube source.npy (or GT64 dir)")
    p.add_argument("--gt64", default=os.environ.get("CSF_GT64"), help="Path to CSF_GT64 real 64^3 cubes")
    p.add_argument("--out-root", default=os.environ.get("CSF_OUT", "csf_out"))
    p.add_argument("--material", default="carbonate")
    p.add_argument("--tasks", nargs="+", default=list(TASKS), choices=list(TASKS))
    p.add_argument("--n-src", type=int, default=30)
    p.add_argument("--seeds-per-src", type=int, default=2)
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gx-module", default="generate_experiments")
    add_speed_args(p)
    p.add_argument("--save-dtype", choices=["float32", "float16"], default="float32")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--no-amp", action="store_true")
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    device = torch.device(a.device)
    use_amp = not a.no_amp
    sources = load_source_cubes(a.sources, n_max=a.n_src)
    S = int(sources.shape[-1])

    if a.synthetic or not a.ckpt:
        from flow_matching.models.backbones import build_flow
        torch.manual_seed(a.seed)
        model = build_flow((1, S, S, S), "unet_base", num_channels=48, num_res_blocks=2, use_checkpoint=False, use_cond=True).to(device).eval()
        info = {"weights": "synthetic", "use_cond": True}
    else:
        model, info = load_flow_from_checkpoint(a.ckpt, device=device, prefer_ema=True)
    model, speed_info = apply_speed_args(model, a)
    print(f"Speed flags (run-time, not from checkpoint): {speed_info}")

    noise_fn, noise_desc = resolve_noise_fn(a.gx_module)
    model_tag = a.model_tag or f"cond_{a.run_tag}"
    bl_root = Path(a.out_root) / a.material / model_tag / "baseline"
    rep_dir = Path(a.out_root) / a.material / model_tag / f"cond_bench_{a.run_tag}"
    rep_dir.mkdir(parents=True, exist_ok=True)
    cuda = device.type == "cuda"

    all_results = {"created": datetime.now().isoformat(timespec="seconds"), "ckpt": a.ckpt or "synthetic",
                   "run_tag": a.run_tag, "noise_source": noise_desc, "tasks": {}}
    md_lines = [
        f"# Conditional Benchmark: `{a.run_tag}`", "",
        f"Checkpoint: `{a.ckpt or 'synthetic'}` | Sampler: midpoint-{a.steps} ({a.steps*2} calls) | Noise: `{noise_desc}`", "",
        "| Task | N | Repr. | Cont d=1 | Cont d=2 | Cont d=4 | Iface / real | Iso / 1k | Slope (T2) | Hidden vs Seed agree | s/vol |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for task in a.tasks:
        if cuda:
            torch.cuda.reset_peak_memory_stats(device)
        t0 = time.perf_counter()
        mask_np, seam_meta = make_task_mask(task, S)
        set_name = f"bl_cond_{task}_{a.run_tag}"

        if task == "U":
            c_grid = np.linspace(-0.28, 0.28, 20, dtype=np.float32)
            vols, idx_rows = [], []
            for i0 in range(0, len(c_grid), a.batch):
                i1 = min(len(c_grid), i0 + a.batch)
                eps = torch.cat([noise_fn((1, S, S, S), a.seed + 100_000 + i, device) for i in range(i0, i1)], dim=0)
                ct = torch.from_numpy(c_grid[i0:i1]).to(device).view(-1, 1, 1, 1, 1)
                post, _ = sample_cond_midpoint(model, eps + ct, steps=a.steps, device=device, use_amp=use_amp, paste_back=False)
                for k, i in enumerate(range(i0, i1)):
                    vols.append(post[k, 0].cpu().numpy())
                    idx_rows.append({"i": i, "c": float(c_grid[i])})
            vols_arr = np.stack(vols, 0)
            dt = time.perf_counter() - t0
            cost = {"total_seconds": round(dt, 2), "seconds_per_volume": round(dt / len(vols_arr), 3),
                    "peak_memory_gb": round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2) if cuda else None}
            save_baseline_set(bl_root / set_name, vols_arr, None, idx_rows, seam_meta,
                              {"task": task, "ckpt": a.ckpt or "synthetic", "cost": cost, "noise": noise_desc},
                              c_vals=c_grid, save_dtype=a.save_dtype)
            ev = evaluate_uncond_task(vols_arr, c_grid, gt64_dir=a.gt64)
            ev["cost"] = cost
            all_results["tasks"][task] = ev
            u = ev["summary"]
            print(f"  [U] S_V={u['S_V']:.4f} (real {u['real_S_V']:.4f}, {u['S_V_ratio']:.3f}x) | "
                  f"chi_V={u['chi_V_x1e3']:+.2f} (real {u['real_chi_V_x1e3']:+.2f}) | "
                  f"phi_std={u['porosity_std']:.4f} (real {u['real_porosity_std']:.4f}) | gain={u['gain']:.3f} | {cost['seconds_per_volume']}s/vol")
        else:
            mask_1 = torch.from_numpy(mask_np).to(device).view(1, 1, S, S, S)
            jobs = [(si, s, si * WARM_SEEDS_PER_SRC + s) for si in range(len(sources)) for s in range(a.seeds_per_src)]
            post_list, pre_list, idx_rows = [], [], []
            for i0 in range(0, len(jobs), a.batch):
                batch = jobs[i0:i0 + a.batch]
                eps = torch.cat([noise_fn((1, S, S, S), a.seed + 200_000 + wi, device) for _, _, wi in batch], dim=0)
                xk = torch.from_numpy(np.stack([sources[si] for si, _, _ in batch])[:, None]).to(device) * mask_1
                mk = mask_1.expand(len(batch), -1, -1, -1, -1)
                cp = torch.ones(len(batch), device=device)
                post, pre = sample_cond_midpoint(model, eps, xk, mk, cp, steps=a.steps, device=device, use_amp=use_amp, paste_back=True)
                for k, (si, s, wi) in enumerate(batch):
                    post_list.append(post[k, 0].cpu().numpy())
                    pre_list.append(pre[k, 0].cpu().numpy())
                    idx_rows.append({"i": i0 + k, "gt_index": si, "seed_index": s, "warm_index": wi})
            post_arr = np.stack(post_list, 0)
            pre_arr = np.stack(pre_list, 0)
            dt = time.perf_counter() - t0
            cost = {"total_seconds": round(dt, 2), "seconds_per_volume": round(dt / len(post_arr), 3),
                    "peak_memory_gb": round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2) if cuda else None}
            save_baseline_set(bl_root / set_name, post_arr, sources, idx_rows, seam_meta,
                              {"task": task, "ckpt": a.ckpt or "synthetic", "cost": cost, "noise": noise_desc},
                              c_vals=np.zeros(len(post_arr), np.float32), save_dtype=a.save_dtype)
            ev = evaluate_cond_task(task, post_arr, pre_arr, sources, [j[0] for j in jobs], [j[1] for j in jobs], mask_np)
            ev["cost"] = cost
            all_results["tasks"][task] = ev
            sm = ev["summary"]
            s2s = f"{sm['seed_to_seed_agree']:.3f}" if sm["seed_to_seed_agree"] is not None else "n/a"
            slp = f"{sm['porosity_slope']:+.2f}" if task == "T2" else "—"
            md_lines.append(
                f"| {task} | {sm['n']} | {sm['reproduced']:.3f} | {sm['cont_d1']:.3f} | {sm['cont_d2']:.3f} | "
                f"{sm['cont_d4']:.3f} | {sm['interface_ratio']:.2f} | {sm['isolated_per_1000']:.2f} | "
                f"{slp} | {sm['hidden_truth_agree']:.3f} / {s2s} | {cost['seconds_per_volume']:.2f} |"
            )
            print(f"  [{task:3s}] repr={sm['reproduced']:.3f} cont={sm['cont_d1']:.2f}/{sm['cont_d2']:.2f}/{sm['cont_d4']:.2f} "
                  f"iface={sm['interface_ratio']:.2f}x iso={sm['isolated_per_1000']:.2f} "
                  f"hidden/s2s={sm['hidden_truth_agree']:.3f}/{s2s} | {cost['seconds_per_volume']:.2f}s/vol")

    if "U" in all_results["tasks"]:
        u = all_results["tasks"]["U"]["summary"]
        md_lines += [
            "", "## Unconditional (`U`)", "",
            f"- `S_V`: **{u['S_V']:.4f}** (real `{u['real_S_V']:.4f}`, ratio `{u['S_V_ratio']:.3f}`)",
            f"- `chi_V (x1e3)`: **{u['chi_V_x1e3']:+.2f}** (real `{u['real_chi_V_x1e3']:+.2f}`)",
            f"- Porosity std: **{u['porosity_std']:.4f}** (real `{u['real_porosity_std']:.4f}`)",
            f"- Gain of c: **{u['gain']:.3f}**",
        ]

    (rep_dir / "summary.json").write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    (rep_dir / "summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"\nSaved benchmark report to {rep_dir}")


if __name__ == "__main__":
    main()
