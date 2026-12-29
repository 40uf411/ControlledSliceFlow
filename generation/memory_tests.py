#!/usr/bin/env python
# =====================================================================
# memory_tests.py  --  memory optimisations for one-pass sampling of large volumes, and their parity.
#
# Configurations (--configs):
#   base     the model as it is
#   sdpa     memory-efficient attention: CSF_USE_SDPA=1 set before the model code is imported (the switch
#            already in unet.py)
#   sdpa_gn  sdpa + GroupNorm run in bf16: every GroupNorm32 is given a forward that switches autocast off for
#            that call and runs group_norm on the bf16 tensor with bf16 weight and bias. (GroupNorm32 casts to
#            fp32 itself, and under autocast group_norm runs in fp32 anyway, so a plain call would still make
#            fp32 copies of the full-size activations.) Statistics are still accumulated in fp32 inside the kernel.
#
# Each configuration runs in its own process (the attention switch is read when the model code is imported):
# for every --sizes S it samples --n-per-size volumes of S^3 at batch 1, midpoint-4, with the same noise and c as
# generate_baseline.py's bl_uncond<S> volume i (seed + 100000 + i), records peak GPU memory (allocated and
# reserved) and time, or the error (out of memory, index limit), and keeps the outputs for the parity check.
# The parent then compares each configuration with base wherever both ran (voxels whose sign differs, largest
# absolute difference), and sdpa_gn with sdpa at sizes base cannot run.
#
# With --sample N it then samples N volumes at --sample-size with --sample-config and saves them as a set
# (bl_uncond<size>_<config>, generate_baseline format) for the toolkit; with --cr also the calibrated synthetic
# C(r) version (bl_cr_synth_s8_cal<size>_<config>), using the gains measured in bl_cr_oracle_s8/meta/gains.json
# and the covariance of the real 128^3 cubes, as generate_baseline.py does at 128^3.
#
# Usage (repo root, next to generate_baseline.py), model A at E100:
#   python memory_tests.py --ckpt outputs_bb/unet_base/cfm/p3D/export_e100/ckpt.pth \
#       --model-tag unet_base_e100_mid4 --gx-module gx_backbone_all
#   python memory_tests.py ... --skip-tests --sample 6 --sample-size 256 --sample-config sdpa_gn --cr --gt128 "$CSF_GT128"
# Output: $CSF_OUT/carbonate/<model-tag>/mem_tests/{summary.md, summary.json, <config>_<size>.npy}
# =====================================================================
from __future__ import annotations

import argparse
import importlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np

CONFIGS = {"base": {"sdpa": False, "gn": False}, "sdpa": {"sdpa": True, "gn": False},
           "sdpa_gn": {"sdpa": True, "gn": True}}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Memory optimisations for one-pass sampling, with parity checks.",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--model-tag", required=True)
    p.add_argument("--out-root", default=os.environ.get("CSF_OUT", "csf_out"))
    p.add_argument("--material", default="carbonate")
    p.add_argument("--gx-module", default="generate_experiments")
    p.add_argument("--train-module", default=os.environ.get("SAMPLER_TRAIN_MODULE", "train"))
    p.add_argument("--device", default="cuda")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--save-dtype", choices=["float32", "float16"], default="float32")
    p.add_argument("--previews", type=int, default=2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--sigma-dc", type=float, help="default: the checkpoint's training value")
    p.add_argument("--mean-dc", type=float, default=0.0)
    p.add_argument("--dc-slope", type=float, default=1.0)
    p.add_argument("--method", default="midpoint")
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    p.add_argument("--sizes", nargs="+", type=int, default=[64, 128, 256])
    p.add_argument("--n-per-size", type=int, default=2, help="volumes per size in the tests (1 above 128)")
    p.add_argument("--skip-tests", action="store_true")
    p.add_argument("--sample", type=int, default=0, help="volumes to sample and save as a set after the tests")
    p.add_argument("--sample-size", type=int, default=256)
    p.add_argument("--sample-config", default="sdpa_gn", choices=list(CONFIGS))
    p.add_argument("--cr", action="store_true", help="also the calibrated synthetic C(r) set at --sample-size")
    p.add_argument("--gt128", default=os.environ.get("CSF_GT128"))
    p.add_argument("--n-gt128", type=int, default=50)
    p.add_argument("--cr-blur", type=float, default=8.0)
    p.add_argument("--cov-max-lag", type=int, default=64)
    p.add_argument("--gt-lo", type=float, default=0.0)
    p.add_argument("--gt-hi", type=float, default=1.0)
    p.add_argument("--gt-pore-value", type=float, default=0.0)
    p.add_argument("--child", help=argparse.SUPPRESS)
    p.add_argument("--child-job", help=argparse.SUPPRESS)
    return p.parse_args(argv)


# ---------------------------------------------------------------------
# inside one configuration's process
# ---------------------------------------------------------------------
def patch_groupnorm(model):
    """bf16 GroupNorm for every GroupNorm32 (autocast off for the call); returns how many were patched"""
    import torch
    import torch.nn.functional as F
    n = 0
    for m in model.modules():
        if type(m).__name__ == "GroupNorm32":
            def fwd(x, m=m):
                with torch.autocast(device_type=x.device.type, enabled=False):
                    w = m.weight.to(x.dtype) if m.weight is not None else None
                    b = m.bias.to(x.dtype) if m.bias is not None else None
                    return F.group_norm(x, m.num_groups, w, b, m.eps)
            m.forward = fwd
            n += 1
    return n


def load(a, cfg):
    if CONFIGS[cfg]["sdpa"]:
        os.environ["CSF_USE_SDPA"] = "1"
    else:
        os.environ.pop("CSF_USE_SDPA", None)
    import torch
    GX = importlib.import_module(a.gx_module)
    T = importlib.import_module(a.train_module)
    device = torch.device(a.device)
    raw, input_shape, info = GX.load_model(T, a.ckpt, device)
    raw.requires_grad_(False)
    n_gn = patch_groupnorm(raw) if CONFIGS[cfg]["gn"] else 0
    if a.sigma_dc is None:
        a.sigma_dc = float(info.get("ckpt_sigma_dc") or 0.14)
    return torch, GX, T, device, raw, info, n_gn


def too_big(e):
    m = str(e).lower()
    return "out of memory" in m or "int32" in m or "32-bit index" in m


def child_tests(a, cfg):
    torch, GX, T, device, flow, info, n_gn = load(a, cfg)
    sargs = SimpleNamespace(sampler_ode_method=a.method, sampler_ode_steps=a.steps)
    tdir = Path(a.out_root) / a.material / a.model_tag / "mem_tests"
    tdir.mkdir(parents=True, exist_ok=True)
    cuda = device.type == "cuda"
    rows = []
    for S in a.sizes:
        n = a.n_per_size if S <= 128 else 1
        outs, row = [], {"config": cfg, "size": S, "n": n, "groupnorm_patched": n_gn}
        try:
            secs = []
            for i in range(n):
                e, g = GX.noise((1, S, S, S), a.seed + 100_000 + i, device)
                c = GX.scalar_c(g, a, device)
                if cuda:
                    torch.cuda.empty_cache()
                    torch.cuda.reset_peak_memory_stats(device)
                    torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                x = GX.rollout(T, flow, sargs, e + c, a, device)
                if cuda:
                    torch.cuda.synchronize(device)
                secs.append(time.perf_counter() - t0)
                outs.append(x[0, 0].half().cpu().numpy())
                del x, e
            row.update(status="ok", seconds_per_volume=round(float(np.mean(secs[1:] or secs)), 2),
                       peak_allocated_gb=round(torch.cuda.max_memory_allocated(device) / 2 ** 30, 2) if cuda else None,
                       peak_reserved_gb=round(torch.cuda.max_memory_reserved(device) / 2 ** 30, 2) if cuda else None)
            np.save(tdir / f"{cfg}_{S}.npy", np.stack(outs))
        except RuntimeError as e:
            if not too_big(e):
                raise
            row.update(status="too big: " + str(e).splitlines()[0][:160])
            if cuda:
                row["peak_allocated_gb"] = round(torch.cuda.max_memory_allocated(device) / 2 ** 30, 2)
                torch.cuda.empty_cache()
        print(json.dumps(row), flush=True)
        rows.append(row)
    (tdir / f"rows_{cfg}.json").write_text(json.dumps(rows, indent=2))


def child_sample(a, cfg):
    torch, GX, T, device, flow, info, n_gn = load(a, cfg)
    from scipy.ndimage import gaussian_filter
    sargs = SimpleNamespace(sampler_ode_method=a.method, sampler_ode_steps=a.steps)
    S, n = a.sample_size, a.sample
    root = Path(a.out_root) / a.material / a.model_tag / "baseline"
    cuda = device.type == "cuda"
    common = {"created": datetime.now().isoformat(timespec="seconds"), "ckpt": str(Path(a.ckpt).resolve()),
              "model": info, "sampler": {"method": a.method, "steps": a.steps}, "config": cfg,
              "groupnorm_patched": n_gn, "sdpa": CONFIGS[cfg]["sdpa"], "script": "memory_tests.py",
              "prior": {"sigma_dc": a.sigma_dc, "mean_dc": a.mean_dc}}

    def run(tag, fields=None, meta=None, extras=None):
        vols, cs, secs = [], [], []
        if cuda:
            torch.cuda.reset_peak_memory_stats(device)
        for i in range(n):
            e, g = GX.noise((1, S, S, S), a.seed + 100_000 + i, device)
            if fields is None:
                c = GX.scalar_c(g, a, device)
                cs.append(c)
                x0 = e + c
            else:
                x0 = e + torch.from_numpy(np.ascontiguousarray(fields[i])).to(device).view(1, 1, S, S, S)
            if cuda:
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            vols.append(GX.rollout(T, flow, sargs, x0, a, device)[0, 0].float().cpu().numpy())
            if cuda:
                torch.cuda.synchronize(device)
            secs.append(time.perf_counter() - t0)
            print(f"  {tag}: {i + 1}/{n}  {secs[-1]:.1f}s", flush=True)
        cost = {"seconds_per_volume": round(float(np.mean(secs)), 2),
                "peak_memory_gb": round(torch.cuda.max_memory_allocated(device) / 2 ** 30, 2) if cuda else None}
        ex = dict(extras or {})
        if cs:
            ex["c"] = np.asarray(cs, np.float32)
        GX.save_set(root / tag, vols, {**common, **(meta or {}), "n": n, "size": S, "cost": cost,
                                       "noise": f"same eps as bl_uncond{S} volume i (seed + 100000 + i)"}, a, ex)
        print(f"  saved {root / tag}  {cost}", flush=True)

    run(f"bl_uncond{S}_{cfg}", meta={"track": "large"})
    if a.cr:
        gp = root / "bl_cr_oracle_s8" / "meta" / "gains.json"
        if not gp.exists():
            raise SystemExit(f"--cr needs {gp} (generate_baseline.py's large track)")
        gains = json.loads(gp.read_text())
        gt, _ = GX.load_cubes(a.gt128, 128, a.n_gt128, a)
        ref = float(np.mean(gt))
        lam, _, cov = GX.estimate_covariance(np.asarray(gt, np.float32) - ref, a.cov_max_lag)
        if lam.shape[0] < S:
            raise SystemExit(f"covariance torus {lam.shape[0]} is smaller than {S}")
        X = np.stack([gaussian_filter(GX.synth_cube(lam, S, a.seed + 700_000 + i), a.cr_blur, mode="reflect")
                      for i in range(n)])
        pair = (gains["gain_add"], gains["gain_remove"])
        fed = np.stack([GX.calibrated_field(ref + x, ref, pair, a) for x in X]).astype(np.float32)
        tgt = np.stack([GX.target_field(ref + x, ref, a) for x in X]).astype(np.float16)
        note = ("torus = covariance grid (2 x 128); at 256^3 the field is periodic over the volume" if lam.shape[0] == S
                else "")
        run(f"bl_cr_synth_s{a.cr_blur:g}_cal{S}_{cfg}", fields=fed,
            meta={"track": "large", "kind": "synth_cal", "gains": gains, "covariance": cov, "note": note},
            extras={"c_field": fed.astype(np.float16), "target_field": tgt})


# ---------------------------------------------------------------------
def main(argv=None):
    a = parse_args(argv)
    if a.child:
        (child_sample if a.child_job == "sample" else child_tests)(a, a.child)
        return
    tdir = Path(a.out_root) / a.material / a.model_tag / "mem_tests"
    tdir.mkdir(parents=True, exist_ok=True)
    base_cmd = [sys.executable, os.path.abspath(__file__)] + [x for x in (argv or sys.argv[1:])]
    rows = []
    if not a.skip_tests:
        for cfg in a.configs:
            print(f"\n[{cfg}]", flush=True)
            r = subprocess.run(base_cmd + ["--child", cfg, "--child-job", "tests"])
            f = tdir / f"rows_{cfg}.json"
            if r.returncode != 0 or not f.exists():
                rows.append({"config": cfg, "status": f"process failed (exit {r.returncode})"})
                continue
            rows += json.loads(f.read_text())
        # parity
        par = []
        for cfg in a.configs:
            for S in a.sizes:
                ref_cfg = "base" if (tdir / f"base_{S}.npy").exists() else ("sdpa" if cfg == "sdpa_gn" else None)
                if cfg == ref_cfg or ref_cfg is None or not (tdir / f"{cfg}_{S}.npy").exists() \
                        or not (tdir / f"{ref_cfg}_{S}.npy").exists():
                    continue
                x = np.load(tdir / f"{cfg}_{S}.npy").astype(np.float32)
                y = np.load(tdir / f"{ref_cfg}_{S}.npy").astype(np.float32)
                par.append({"config": cfg, "against": ref_cfg, "size": S,
                            "voxels_with_other_sign": float(((x < 0) != (y < 0)).mean()),
                            "max_abs_diff": float(np.abs(x - y).max()),
                            "porosity": float((x < 0).mean()), "porosity_ref": float((y < 0).mean())})
        L = ["# Memory tests", "", f"Model `{a.model_tag}`, {a.method}-{a.steps}, batch 1, bf16 autocast "
             f"{'off' if a.no_amp else 'on'}. Peak memory per volume (allocated / reserved by PyTorch).", "",
             "| configuration | size | status | seconds per volume | peak allocated (GB) | peak reserved (GB) |",
             "|---|---|---|---|---|---|"]
        for r in rows:
            L.append(f"| {r['config']} | {r.get('size', '')} | {r['status']} | {r.get('seconds_per_volume', '')} | "
                     f"{r.get('peak_allocated_gb', '')} | {r.get('peak_reserved_gb', '')} |")
        L += ["", "## Parity (same noise and c)", "",
              "| configuration | against | size | voxels with the other sign | largest abs. difference | porosity / reference |",
              "|---|---|---|---|---|---|"]
        for p in par:
            L.append(f"| {p['config']} | {p['against']} | {p['size']} | {p['voxels_with_other_sign']:.2e} | "
                     f"{p['max_abs_diff']:.3f} | {p['porosity']:.4f} / {p['porosity_ref']:.4f} |")
        L += ["", "bf16 sampling is not bit-exact between attention kernels; a fraction of voxels with the other sign of "
              "the order of 1e-3 or below, and the same porosity, means the change does not alter the model."]
        (tdir / "summary.json").write_text(json.dumps({"rows": rows, "parity": par}, indent=2))
        (tdir / "summary.md").write_text("\n".join(L))
        print("\n" + "\n".join(L), flush=True)
    if a.sample:
        print(f"\n[sample] {a.sample} x {a.sample_size}^3 with {a.sample_config}", flush=True)
        r = subprocess.run(base_cmd + ["--child", a.sample_config, "--child-job", "sample"])
        if r.returncode:
            print(f"  sampling failed (exit {r.returncode})")


if __name__ == "__main__":
    main()
