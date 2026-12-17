#!/usr/bin/env python3
"""Part D: Conditional midpoint-4 sampler (encode_cond once per rollout) and benchmark task masks.

Starting noise matches generate_baseline.py / dflow_inpaint.py:
  - For source index si and seed index s (0..4): seed_id = seed + 200_000 + (si * 5 + s).
  - If --gx-module (e.g. generate_experiments or backbone_study.gx_backbone) is available on
    PYTHONPATH, uses GX.noise((1, S, S, S), seed_id, device). Otherwise uses a built-in copy of
    the same function (torch.Generator on the target device, seeded with seed_id), so starting
    noise is identical to bl_inpaint_real_* / D-Flow on the same device either way.
  - Warm index wi = si * 5 + s matches generate_baseline.py's inpaint track (volume i of a warm
    set = source i // 5, seed base + 200_000) when that set was made with 5 seeds per source.

Binary convention:
  - Generated / model space: pore = (val < 0), solid = (val >= 0).
  - Real 0/1 crops (CSF_GT64): pore = 0 -> -1.0, solid = 1 -> +1.0.
  - Given voxels are pasted back at the end; pre-paste predictions are also returned so
    "reproduced" is measured strictly BEFORE paste-back.
"""
from __future__ import annotations

import argparse
import csv
import importlib
import json
import os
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

from flow_matching.models.backbones import load_flow_from_checkpoint
from flow_matching.models.unet import configure_unet_fast

WARM_SEEDS_PER_SRC = 5
TASKS = ("T1z", "T1x", "T2", "T3", "T4", "U")


def make_task_mask(task: str, S: int = 64) -> tuple[np.ndarray, dict]:
    """Return binary mask [S, S, S] float32 (1 = given, 0 = unknown) and seam metadata."""
    m = np.zeros((S, S, S), dtype=np.float32)
    half = S // 2
    corner = int(round(S * 24 / 64))  # 24 at S=64
    if task == "T1z":
        m[half, :, :] = 1.0
        meta = {"task": "T1z", "kind": "plane", "axis": 0, "slice": half, "description": f"XY slice z={half}"}
    elif task == "T1x":
        m[:, :, half] = 1.0
        meta = {"task": "T1x", "kind": "plane", "axis": 2, "slice": half, "description": f"YZ slice x={half}"}
    elif task == "T2":
        m[:half, :, :] = 1.0
        meta = {"task": "T2", "kind": "slab", "axis": 0, "known_end": half, "seam": half, "description": f"z=0..{half-1}"}
    elif task == "T3":
        m[:corner, :, :] = 1.0
        m[:, :, :corner] = 1.0
        meta = {"task": "T3", "kind": "lshape", "axes": [0, 2], "width": corner, "description": f"z<{corner} or x<{corner}"}
    elif task == "T4":
        m[:corner, :, :] = 1.0
        m[:, :, :corner] = 1.0
        m[:, :corner, :] = 1.0
        meta = {"task": "T4", "kind": "corner", "axes": [0, 1, 2], "width": corner,
                "description": f"z<{corner} or x<{corner} or y<{corner}"}
    elif task == "U":
        meta = {"task": "U", "kind": "uncond", "description": "no condition; fixed c grid [-0.28, +0.28]"}
    else:
        raise ValueError(f"Unknown task {task!r}; choose from {TASKS}")
    return m, meta


def load_source_cubes(source_path: str | Path, n_max: int | None = None) -> np.ndarray:
    """Load real 64^3 source cubes in model space [-1.0, +1.0] (pore = -1.0, solid = +1.0).

    Accepts either a single .npy array (e.g. meta/source.npy from bl_inpaint_real_dflow_*)
    or a directory of per-cube .npy files (e.g. CSF_GT64).
    """
    p = Path(source_path)
    if p.is_dir():
        files = sorted(p.glob("*.npy"))
        if n_max is not None:
            files = files[:n_max]
        arr = np.stack([np.squeeze(np.load(f)) for f in files], axis=0).astype(np.float32)
    else:
        arr = np.asarray(np.load(p), dtype=np.float32)
        if arr.ndim == 5:
            arr = arr[:, 0]
        if n_max is not None:
            arr = arr[:n_max]
    # Auto-detect 0/1 real cubes vs model-space -1/+1 cubes
    if float(arr.min()) >= 0.0 and float(arr.max()) <= 1.0 + 1e-4:
        arr = np.where(arr == 0.0, -1.0, 1.0).astype(np.float32)
    else:
        arr = np.where(arr < 0.0, -1.0, 1.0).astype(np.float32)
    return arr


def resolve_noise_fn(gx_module: str | None = "generate_experiments"):
    """Return (noise_fn, description). Uses GX.noise if gx_module is importable, else CPU Generator."""
    if gx_module:
        try:
            GX = importlib.import_module(gx_module)
            if hasattr(GX, "noise"):
                def _gx_noise(shape, seed_id: int, device: torch.device) -> torch.Tensor:
                    out = GX.noise(shape, seed_id, device)
                    return out[0] if isinstance(out, tuple) else out
                return _gx_noise, f"{gx_module}.noise"
        except Exception:
            pass

    def _fallback_noise(shape, seed_id: int, device: torch.device) -> torch.Tensor:
        # Verbatim copy of generate_experiments.noise (flow-matching/generation/generate_experiments.py):
        # a generator ON THE TARGET DEVICE, so the draws are identical to generate_baseline.py /
        # dflow_inpaint.py on the same device even when that module is not importable.
        g = torch.Generator(device=device).manual_seed(int(seed_id))
        return torch.randn((1, *shape), generator=g, device=device)

    return _fallback_noise, "builtin copy of generate_experiments.noise (device generator)"


@torch.no_grad()
def sample_cond_midpoint(
    model: torch.nn.Module,
    x0: torch.Tensor,                     # [B, 1, D, H, W]
    x_known: torch.Tensor | None = None,  # [B, 1, D, H, W]
    cond_mask: torch.Tensor | None = None,# [B, 1, D, H, W]
    cond_present: torch.Tensor | None = None,
    *,
    steps: int = 4,
    device: torch.device | None = None,
    use_amp: bool = True,
    paste_back: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Midpoint ODE rollout (default 4 steps = 8 network calls) with encode_cond called ONCE.

    Returns ``(post_paste, pre_paste)`` in float32 [B, 1, D, H, W].
    """
    if device is None:
        device = x0.device
    amp = (torch.autocast(device_type="cuda", dtype=torch.bfloat16)
           if (use_amp and device.type == "cuda") else nullcontext())
    raw = getattr(model, "_orig_mod", model)
    use_cond = bool(getattr(raw, "use_cond", False))
    cond_feats = None
    if use_cond and x_known is not None and cond_mask is not None:
        with amp:
            cond_feats = raw.encode_cond(x_known, cond_mask, cond_present=cond_present)

    x = x0.float().clone()
    dt = 1.0 / float(steps)
    B = x.size(0)
    for k in range(int(steps)):
        t = torch.full((B,), k * dt, device=device, dtype=torch.float32)
        with amp:
            v1 = (model(t=t, x=x, y=None, cond_feats=cond_feats).float()
                  if cond_feats is not None else model(t=t, x=x, y=None).float())
        xm = x + 0.5 * dt * v1
        tm = torch.full((B,), (k + 0.5) * dt, device=device, dtype=torch.float32)
        with amp:
            v2 = (model(t=tm, x=xm, y=None, cond_feats=cond_feats).float()
                  if cond_feats is not None else model(t=tm, x=xm, y=None).float())
        x = x + dt * v2

    pre_paste = x
    if paste_back and x_known is not None and cond_mask is not None:
        m = cond_mask.float()
        if cond_present is not None:
            m = m * cond_present.view(B, 1, 1, 1, 1).float()
        post_paste = m * x_known.float() + (1.0 - m) * pre_paste
    else:
        post_paste = pre_paste
    return post_paste, pre_paste


def save_baseline_set(
    out_dir: Path,
    vols: np.ndarray,                 # [N, D, H, W] float32
    sources: np.ndarray | None,       # [N_src, D, H, W] float32 or None
    index_rows: list[dict] | None,
    seam_meta: dict,
    run_meta: dict,
    c_vals: np.ndarray | None = None,
    save_dtype: str = "float32",
) -> None:
    """Save a generated set in generate_baseline.py / dflow_inpaint.py format."""
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_dir = out_dir / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)

    dt = np.float16 if save_dtype == "float16" else np.float32
    np.save(out_dir / "volumes.npy", vols[:, None, :, :, :].astype(dt))
    if sources is not None:
        np.save(meta_dir / "source.npy", sources.astype(np.float16))
    if c_vals is not None:
        np.save(meta_dir / "c.npy", np.asarray(c_vals, dtype=np.float32))
    if index_rows:
        with open(meta_dir / "index.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(index_rows[0].keys()))
            w.writeheader()
            w.writerows(index_rows)
    (meta_dir / "seam.json").write_text(json.dumps(seam_meta, indent=2), encoding="utf-8")
    (meta_dir / "run.json").write_text(json.dumps(run_meta, indent=2), encoding="utf-8")


def add_speed_args(p: argparse.ArgumentParser) -> None:
    """Run-time U-Net speed flags for inference (never read from the checkpoint)."""
    p.add_argument("--unet-fast", action="store_true",
                   help="bf16 GroupNorm, SDPA, inplace SiLU, 8^3 windowed attention (see --unet-window-attn)")
    p.add_argument("--unet-window-attn", type=int, default=-1,
                   help="-1 default (8 under --unet-fast, else global); 0 = global attention; >0 window size")
    p.add_argument("--unet-cast-after-out", action="store_true",
                   help="Inference-only: run the final GroupNorm/SiLU/conv in the autocast dtype (bf16), "
                        "saving the fp32 copy of the last feature map at 256^3")


def apply_speed_args(model: torch.nn.Module, a) -> tuple[torch.nn.Module, dict]:
    return configure_unet_fast(
        model, unet_fast=bool(a.unet_fast), window_attn=int(a.unet_window_attn),
        cast_after_out=bool(a.unet_cast_after_out),
    )


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Sample one conditional task with midpoint-4.")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--task", required=True, choices=list(TASKS))
    p.add_argument("--sources", required=True, help="Path to source.npy (or GT64 folder)")
    p.add_argument("--out-dir", required=True, help="Output set folder (e.g. .../bl_cond_T2_run)")
    p.add_argument("--n-src", type=int, default=30)
    p.add_argument("--seeds-per-src", type=int, default=2)
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--gx-module", default="generate_experiments")
    add_speed_args(p)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--save-dtype", choices=["float32", "float16"], default="float32")
    return p.parse_args(argv)


def main(argv=None):
    a = parse_args(argv)
    device = torch.device(a.device)
    use_amp = not a.no_amp
    model, info = load_flow_from_checkpoint(a.ckpt, device=device, prefer_ema=True)
    model, speed_info = apply_speed_args(model, a)
    noise_fn, noise_desc = resolve_noise_fn(a.gx_module)
    sources = load_source_cubes(a.sources, n_max=a.n_src)
    S = int(sources.shape[-1])
    mask_np, seam_meta = make_task_mask(a.task, S)
    mask_1 = torch.from_numpy(mask_np).to(device).view(1, 1, S, S, S)

    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()

    if a.task == "U":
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
        vols_arr = np.stack(vols, axis=0)
        src_save, c_save = None, c_grid
    else:
        jobs = [(si, s, si * WARM_SEEDS_PER_SRC + s) for si in range(len(sources)) for s in range(a.seeds_per_src)]
        vols, idx_rows = [], []
        for i0 in range(0, len(jobs), a.batch):
            batch = jobs[i0:i0 + a.batch]
            eps = torch.cat([noise_fn((1, S, S, S), a.seed + 200_000 + wi, device) for _, _, wi in batch], dim=0)
            xk = torch.from_numpy(np.stack([sources[si] for si, _, _ in batch])[:, None]).to(device) * mask_1
            mk = mask_1.expand(len(batch), -1, -1, -1, -1)
            cp = torch.ones(len(batch), device=device)
            post, _ = sample_cond_midpoint(model, eps, xk, mk, cp, steps=a.steps, device=device, use_amp=use_amp, paste_back=True)
            for k, (si, s, wi) in enumerate(batch):
                vols.append(post[k, 0].cpu().numpy())
                idx_rows.append({"i": i0 + k, "gt_index": si, "seed_index": s, "warm_index": wi})
        vols_arr = np.stack(vols, axis=0)
        src_save, c_save = sources, np.zeros(len(jobs), dtype=np.float32)

    dt = time.perf_counter() - t0
    cost = {
        "total_seconds": round(dt, 2),
        "seconds_per_volume": round(dt / max(1, len(vols_arr)), 3),
        "peak_memory_gb": round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2) if cuda else None,
    }
    run_meta = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "ckpt": str(Path(a.ckpt).resolve()),
        "model": info,
        "task": a.task,
        "sampler": {"method": "midpoint", "steps": a.steps, "nfe": a.steps * 2},
        "speed_flags": speed_info,
        "noise_source": noise_desc,
        "cost": cost,
    }
    save_baseline_set(Path(a.out_dir), vols_arr, src_save, idx_rows, seam_meta, run_meta, c_vals=c_save, save_dtype=a.save_dtype)
    print(f"Saved {a.out_dir} ({len(vols_arr)} vols, {cost['seconds_per_volume']} s/vol, peak={cost['peak_memory_gb']} GB)")


if __name__ == "__main__":
    main()
