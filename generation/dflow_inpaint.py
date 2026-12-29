#!/usr/bin/env python
# =====================================================================
# dflow_inpaint.py  --  D-Flow inpainting: optimise the starting noise so that the
# generated volume matches the known slices, then measure the inpainting result.
#
# One run does everything:
#   1. load the model and the real 64^3 cubes (same loaders as generate_baseline.py);
#   2. for every method (--methods), optimise x0 = eps + c per volume by gradient descent
#      through the sampler, so that the generated first K slices match the given ones;
#      sample the final volume with the real sampler (midpoint-4, 8 calls) from the
#      optimised x0, paste the K given slices back, save the set exactly like the other
#      inpainting sets (bl_inpaint_real_dflow_<name>, with meta/source.npy and index.csv),
#      so analyze_injection.py and the BLI stage read it unchanged;
#   3. record time, network calls and peak GPU memory per method, and a trace of how
#      close the known slices get, measured with the real sampler, against time;
#   4. evaluate the inpainting checks for every method, next to the existing
#      bl_inpaint_real_warm set (same sources, same starting noise) and the real cubes:
#      fit of the known slices, continuation across the join (d = 1..16), porosity and
#      interface of the generated half, porosity slope known -> generated half;
#   5. write summary.md, summary.json, CSV traces and plots; optionally also run the full
#      analyze_injection.py on the new sets (--analyzer).
#
# Defaults since 6 Dec 2026 (results/2026-12-03_dflow_first_run.md): coarse-to-fine without the 8-call
# steps, c kept at the value from the given porosity (--no-fit-c), noise mean held at its starting value in
# the given and in the generated part (--hold-mean halves). Optimising c, or letting the noise mean move,
# breaks the link between the porosity of the given and the generated half. The first runs used
# --fit-c --hold-mean none --w-mean 1 and the methods init, plain, c2f with two midpoint:4 steps.
#
# Methods (--methods NAME=STAGES ...), each stage METHOD:STEPS:ITERATIONS, run in order:
#   init   = (no stage)                         starting noise only, no optimisation
#   plain  = midpoint:4:50                      every iteration through the real 8-call sampler
#   c2f    = euler:1:40,midpoint:2:15
#            coarse to fine: 1 call, then 4 calls (default; adding midpoint:4:2 changes nothing)
# The starting point is the same for every method: the eps of bl_inpaint_real_warm volume
# (src * 5 + seed) and c from the known slices' porosity (as in 'warm').
#
# Usage (repo root, next to generate_baseline.py and gx_backbone_all.py), model A at E100:
#   python dflow_inpaint.py --ckpt outputs_bb/unet_base/cfm/p3D/export_e100/ckpt.pth \
#       --model-tag unet_base_e100_mid4 --gx-module gx_backbone_all --analyzer analyze_injection.py
#   (--gt64 and --out-root default to $CSF_GT64 and $CSF_OUT)
#   add --smoke first: 2 cubes, a few iterations, checks the whole chain in a minute or two.
# Output:
#   $CSF_OUT/carbonate/<model-tag>/baseline/bl_inpaint_real_dflow_<method>/   one set per method
#   $CSF_OUT/carbonate/<model-tag>/dflow_report/   summary.md, summary.json, trace.csv, plots,
#                                                  analyze_injection/ (with --analyzer)
# =====================================================================
from __future__ import annotations

import argparse
import csv
import importlib
import json
import math
import os
import subprocess
import sys
import time
from contextlib import nullcontext
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

DEFAULT_METHODS = ["init=", "c2f=euler:1:40,midpoint:2:15"]       # the 6 Dec recipe (see the header)
WARM_SEEDS_PER_SRC = 5          # generate_baseline.py default: volume i of a warm set = source i // 5


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="D-Flow inpainting experiment.",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    g = p.add_argument_group("model, data, output")
    g.add_argument("--ckpt", required=True)
    g.add_argument("--model-tag", required=True, help="output folder, e.g. unet_base_e100_mid4")
    g.add_argument("--gt64", default=os.environ.get("CSF_GT64"), help="real 64^3 cubes (0/1)")
    g.add_argument("--out-root", default=os.environ.get("CSF_OUT", "csf_out"))
    g.add_argument("--material", default="carbonate")
    g.add_argument("--gx-module", default="generate_experiments",
                   help="helpers module (gx_backbone_all for the backbone-study checkpoints)")
    g.add_argument("--train-module", default=os.environ.get("SAMPLER_TRAIN_MODULE", "train"))
    g.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    g.add_argument("--no-amp", action="store_true", help="fp32 instead of bf16 autocast")
    g.add_argument("--save-dtype", choices=["float32", "float16"], default="float32")
    g.add_argument("--previews", type=int, default=2)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--gt-lo", type=float, default=0.0)
    g.add_argument("--gt-hi", type=float, default=1.0)
    g.add_argument("--gt-pore-value", type=float, default=0.0)

    g = p.add_argument_group("inpainting setup (same as the bl_inpaint_real_* sets)")
    g.add_argument("--known", type=int, default=32, help="K known z-slices")
    g.add_argument("--n-src", type=int, default=30, help="real source cubes")
    g.add_argument("--seeds-per-src", type=int, default=2, help="volumes per source cube (<= 5)")
    g.add_argument("--sigma-dc", type=float, help="default: the checkpoint's training value")
    g.add_argument("--mean-dc", type=float, default=0.0)
    g.add_argument("--dc-slope", type=float, default=1.0)
    g.add_argument("--c-gain", type=float, default=1.0)
    g.add_argument("--final-method", default="midpoint", choices=["euler", "midpoint"])
    g.add_argument("--final-steps", type=int, default=4, help="the real sampler: midpoint-4 = 8 calls")

    g = p.add_argument_group("optimisation")
    g.add_argument("--methods", nargs="+", default=DEFAULT_METHODS,
                   help="NAME=METHOD:STEPS:ITERS[,METHOD:STEPS:ITERS...]; NAME= alone: no optimisation")
    g.add_argument("--optimizer", choices=["adam", "lbfgs"], default="adam")
    g.add_argument("--lr", type=float, default=0.03, help="Adam step size on eps (unit-variance noise)")
    g.add_argument("--lr-c", type=float, default=0.01, help="Adam step size on the scalar c")
    g.add_argument("--fit-c", action=argparse.BooleanOptionalAction, default=False,
                   help="optimise c as well (off: c stays at the value from the given porosity)")
    g.add_argument("--hold-mean", choices=["none", "volume", "halves"], default="halves",
                   help="after every step, put the noise mean back to its starting value: over the whole volume, "
                        "or separately in the given and the generated part (then porosity cannot be moved between "
                        "the halves through the noise mean)")
    g.add_argument("--w-norm", type=float, default=1.0,
                   help="weight on (mean(eps^2) - 1)^2: keeps eps a typical Gaussian sample")
    g.add_argument("--norm-scope", choices=["volume", "halves", "project_halves"], default="volume",
                   help="variance penalty over the whole volume (first runs), per half, or no penalty but each "
                        "half's noise sd put back to its start after every step")
    g.add_argument("--gen-grad-margin", type=int, default=-1,
                   help=">= 0: the noise gradient in the generated part tapers (cosine) to 0 over this many slices "
                        "past the join, 0 = the generated part's noise is never changed; -1 = off")
    g.add_argument("--gen-grad-blur", type=float, default=0.0,
                   help="> 0: Gaussian blur (voxels) of the noise gradient in the generated part: only smooth changes")
    g.add_argument("--cosine-lr", action="store_true", help="step size decays from lr to 0.15 lr over all iterations")
    g.add_argument("--seam-boost", type=float, default=0.0,
                   help="> 0: given slices weighted 1 + boost * exp(-(K-1-z)/4) in the loss (the slices at the join most)")
    g.add_argument("--clamp-mse", action="store_true",
                   help="clamp the prediction to [-1, 1] before the loss: confident values beyond +-1 cost nothing")
    g.add_argument("--w-mean", type=float, default=0.0,
                   help="weight on mean(eps)^2: the mean shift belongs to c, not to the noise")
    g.add_argument("--w-c", type=float, default=1e-3, help="weight on ((c - c_init) / sigma_dc)^2")
    g.add_argument("--batch", type=int, default=4, help="volumes optimised together (halves on OOM)")
    g.add_argument("--ckpt-calls", action=argparse.BooleanOptionalAction, default=True,
                   help="recompute each network call in backward: memory of one call instead of all")
    g.add_argument("--eval-every", type=int, default=5,
                   help="measure the fit with the real sampler every N iterations (and at every stage end)")
    g.add_argument("--save-noise", action="store_true", help="also save the optimised eps (float16)")

    g = p.add_argument_group("evaluation")
    g.add_argument("--compare-sets", nargs="*", default=["bl_inpaint_real_warm", "bl_inpaint_real_warm_field_lead50"],
                   help="existing sets in the same baseline folder to put next to D-Flow (matched volumes)")
    g.add_argument("--analyzer", default=None,
                   help="path to analyze_injection.py: also run the full checks on the new sets")
    g.add_argument("--dmax", type=int, default=16)
    g.add_argument("--tag", default="",
                   help="appended to the set and report names, e.g. _nomean, so a rerun with other settings "
                        "does not overwrite the first one")
    g.add_argument("--smoke", action="store_true",
                   help="2 cubes x 1 seed, short stages, folders *_smoke: tests the whole chain")
    return p.parse_args(argv)


# ---------------------------------------------------------------------
# sampler, differentiable
# ---------------------------------------------------------------------
def parse_methods(specs):
    out = []
    for s in specs:
        name, _, rest = s.partition("=")
        stages = []
        for part in filter(None, rest.split(",")):
            m, st, it = part.split(":")
            if m not in ("euler", "midpoint"):
                raise SystemExit(f"--methods {s!r}: method must be euler or midpoint")
            stages.append((m, int(st), int(it)))
        out.append((name.strip(), stages))
    return out


def nfe(method, steps):
    return steps * (2 if method == "midpoint" else 1)


def gauss_blur3d(x, sigma):
    """separable Gaussian blur of [B, 1, D, H, W], edges replicated"""
    import torch.nn.functional as F
    r = max(1, int(math.ceil(3 * sigma)))
    t = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-0.5 * (t / sigma) ** 2)
    k = k / k.sum()
    for dim in range(3):
        shape = [1, 1, 1, 1, 1]
        shape[2 + dim] = len(k)
        pad = [0, 0, 0, 0, 0, 0]
        pad[2 * (2 - dim)] = pad[2 * (2 - dim) + 1] = r
        x = F.conv3d(F.pad(x, pad, mode="replicate"), k.view(shape))
    return x


def grad_taper(S, K, margin, device):
    """[1, 1, S, 1, 1]: 1 on the given slices, cosine down to 0 over `margin` slices past K, 0 beyond"""
    m = torch.zeros((1, 1, S, 1, 1), device=device)
    m[:, :, :K] = 1.0
    if margin > 0:
        dz = torch.arange(min(margin, S - K), device=device, dtype=torch.float32)
        m[:, :, K:K + len(dz), 0, 0] = 0.5 * (1 + torch.cos(math.pi * (dz + 0.5) / margin))
    return m


def lr_factor(it, total):
    """cosine decay from 1 to 0.15 over the iterations"""
    return 0.15 + 0.85 * 0.5 * (1 + math.cos(math.pi * min(it, total) / max(total, 1)))


def speckle_rate(pore):
    """solid voxels whose 6 neighbours are all pore, per pore voxel ([N, D, H, W] bool, interior voxels only)"""
    c = ~pore[:, 1:-1, 1:-1, 1:-1]
    for sl in ((slice(None), slice(0, -2), slice(1, -1), slice(1, -1)), (slice(None), slice(2, None), slice(1, -1), slice(1, -1)),
               (slice(None), slice(1, -1), slice(0, -2), slice(1, -1)), (slice(None), slice(1, -1), slice(2, None), slice(1, -1)),
               (slice(None), slice(1, -1), slice(1, -1), slice(0, -2)), (slice(None), slice(1, -1), slice(1, -1), slice(2, None))):
        c = c & pore[sl]
    return float(c.sum() / max(1, pore[:, 1:-1, 1:-1, 1:-1].sum()))


def make_rollout(flow, amp, use_ckpt):
    """x0 -> x1 with Euler or midpoint, the same updates as T.rollout_ode_midpoint."""

    def call(t, x):
        tt = torch.full((x.shape[0],), float(t), device=x.device)
        if use_ckpt and torch.is_grad_enabled():
            def f(xx):
                with amp():
                    return flow(t=tt, x=xx, y=None).float()
            return checkpoint(f, x, use_reentrant=False)
        with amp():
            return flow(t=tt, x=x, y=None).float()

    def rollout(x, method, steps):
        dt = 1.0 / steps
        for k in range(steps):
            t = k * dt
            v = call(t, x)
            if method == "midpoint":
                vm = call(t + 0.5 * dt, x + 0.5 * dt * v)
                x = x + dt * vm
            else:
                x = x + dt * v
        return x

    return rollout


# ---------------------------------------------------------------------
# measures (same definitions as analyze_injection.py)
# ---------------------------------------------------------------------
def slice_continuation(pore, z0, dmax):
    pore = np.asarray(pore, np.float32)
    base = pore[:, z0].reshape(len(pore), -1)
    out = []
    for d in range(1, dmax + 1):
        if z0 + d >= pore.shape[1]:
            out.append(np.nan)
            continue
        other = pore[:, z0 + d].reshape(len(pore), -1)
        a, b = base - base.mean(1, keepdims=True), other - other.mean(1, keepdims=True)
        den = np.sqrt((a * a).sum(1) * (b * b).sum(1))
        r = np.where(den > 0, (a * b).sum(1) / np.maximum(den, 1e-12), np.nan)
        out.append(float(np.nanmean(r)))
    return np.array(out)


def interface(pore):
    return np.mean([(np.diff(pore, axis=ax) != 0).mean((1, 2, 3)) for ax in (1, 2, 3)], axis=0)


def fit_slope(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    if len(x) < 3 or x.std() == 0:
        return float("nan")
    return float(np.polyfit(x, y, 1)[0])


def evaluate(vols, src_cubes, K, dmax, prepaste=None):
    """vols, src_cubes: [N, S, S, S] model space, src_cubes[i] = the source of vols[i]."""
    gp, sp = vols < 0, src_cubes < 0
    z0 = K - 1
    cg, cr = slice_continuation(gp, z0, dmax), slice_continuation(sp, z0, dmax)
    out = {
        "n": int(len(vols)),
        "continuation_generated": cg.tolist(), "continuation_real": cr.tolist(),
        "continuation_ratio_d1_d2_d4": [float(cg[i] / cr[i]) for i in (0, 1, 3)],
        "porosity_generated_half": float(gp[:, K:].mean()), "porosity_real_second_half": float(sp[:, K:].mean()),
        "interface_ratio": float(interface(gp[:, K:]).mean() / interface(sp[:, K:]).mean()),
        "speckle_generated_half": speckle_rate(gp[:, K:]), "speckle_real_second_half": speckle_rate(sp[:, K:]),
        "porosity_slope_known_to_generated": fit_slope(gp[:, :K].mean((1, 2, 3)), gp[:, K:].mean((1, 2, 3))),
        "porosity_slope_real": fit_slope(sp[:, :K].mean((1, 2, 3)), sp[:, K:].mean((1, 2, 3))),
        "known_slices_returned": float((np.abs(vols[:, :K] - src_cubes[:, :K]).max(axis=(0, 2, 3)) < 2e-3).mean()),
    }
    if prepaste is not None:   # fit of the known slices before they were pasted back
        pp = prepaste
        out["known_fit_mse"] = float(((pp[:, :K] - src_cubes[:, :K]) ** 2).mean())
        out["known_fit_voxel_agreement"] = float(((pp[:, :K] < 0) == sp[:, :K]).mean())
        out["known_fit_last_slice_agreement"] = float(((pp[:, K - 1] < 0) == sp[:, K - 1]).mean())
        out["known_fit_porosity_error"] = float(np.abs((pp[:, :K] < 0).mean((1, 2, 3))
                                                       - sp[:, :K].mean((1, 2, 3))).mean())
    return out


# ---------------------------------------------------------------------
def main(argv=None):
    a = parse_args(argv)
    if a.smoke:
        a.n_src, a.seeds_per_src, a.eval_every = 2, 1, 2
        a.methods = ["init=", "c2f=euler:1:4,midpoint:2:2"]
    if not 1 <= a.seeds_per_src <= WARM_SEEDS_PER_SRC:
        raise SystemExit(f"--seeds-per-src must be 1..{WARM_SEEDS_PER_SRC} (pairs with the warm sets)")
    if not a.gt64:
        raise SystemExit("--gt64 (or CSF_GT64) is required")
    methods = parse_methods(a.methods)
    GX = importlib.import_module(a.gx_module)
    T = importlib.import_module(a.train_module)
    device = torch.device(a.device)
    log = lambda m: print(m, flush=True)

    raw, input_shape, info = GX.load_model(T, a.ckpt, device)
    raw.requires_grad_(False)
    raw.eval()
    if a.sigma_dc is None:
        if info.get("ckpt_sigma_dc") is None:
            raise SystemExit("the checkpoint stores no sigma_dc: pass --sigma-dc")
        a.sigma_dc = float(info["ckpt_sigma_dc"])
    flow = GX.CountingFlow(raw)
    S, K = int(input_shape[-1]), int(a.known)
    shape_t = (1, S, S, S)
    amp = ((lambda: torch.autocast(device_type="cuda", dtype=torch.bfloat16))
           if (not a.no_amp and device.type == "cuda") else nullcontext)
    rollout = make_rollout(flow, amp, a.ckpt_calls)
    root = Path(a.out_root) / a.material / a.model_tag / "baseline"
    sfx = a.tag + ("_smoke" if a.smoke else "")      # a smoke test never overwrites a real run
    rep = Path(a.out_root) / a.material / a.model_tag / f"dflow_report{sfx}"
    rep.mkdir(parents=True, exist_ok=True)
    cuda = device.type == "cuda"

    # sanity: our rollout = the repository's sampler
    with torch.no_grad():
        e0, _ = GX.noise(shape_t, 12345, device)
        ref = GX.rollout(T, flow, SimpleNamespace(sampler_ode_method=a.final_method, sampler_ode_steps=a.final_steps),
                         e0, a, device)
        ours = rollout(e0, a.final_method, a.final_steps)
        dev = float((ref - ours).abs().max())
        flips = float(((ref < 0) != (ours < 0)).float().mean())
    log(f"model {info} | sigma_dc {a.sigma_dc} | sampler check: max |diff| {dev:.2e}, voxel flips {flips:.2e}")
    if flips > 1e-3:
        log("  WARNING: this rollout differs from the repository sampler; results are still valid for D-Flow "
            "but not exactly comparable with the warm set")

    # data: same sources and starting noise as bl_inpaint_real_*
    gt, names = GX.load_cubes(a.gt64, S, a.n_src, a)
    gt = np.asarray(gt, np.float32).reshape(-1, S, S, S)
    ref_mean = float(gt.mean())
    eps_base = a.seed + 200_000
    jobs = [(si, s, si * WARM_SEEDS_PER_SRC + s) for si in range(len(gt)) for s in range(a.seeds_per_src)]
    known_t = torch.zeros((1, 1, S, S, S), device=device)
    known_t[:, :, :K] = 1.0
    loss_w = known_t.clone()
    if a.seam_boost > 0:
        dz = torch.arange(K - 1, -1, -1, device=device, dtype=torch.float32)
        loss_w[:, :, :K] = (1.0 + a.seam_boost * torch.exp(-dz / 4.0)).view(1, 1, K, 1, 1)
    gmask = grad_taper(S, K, a.gen_grad_margin, device) if a.gen_grad_margin >= 0 else None
    total_iters = {name: sum(it for _, _, it in st) for name, st in methods}
    log(f"{len(gt)} sources x {a.seeds_per_src} seeds = {len(jobs)} volumes, K = {K}/{S}; methods "
        + "; ".join(f"{n}: {' -> '.join(f'{m}-{st} ({nfe(m, st)} calls) x{it}' for m, st, it in sg) or 'no optimisation'}"
                    for n, sg in methods))

    common = {"created": datetime.now().isoformat(timespec="seconds"), "ckpt": str(Path(a.ckpt).resolve()),
              "ckpt_sha256": GX.sha256(a.ckpt), "git_commit": GX.git_commit(), "model": info,
              "sampler": {"method": a.final_method, "steps": a.final_steps, "nfe": nfe(a.final_method, a.final_steps)},
              "prior": {"sigma_dc": a.sigma_dc, "mean_dc": a.mean_dc}, "amp_bf16": not a.no_amp,
              "torch": torch.__version__, "args": vars(a), "script": "dflow_inpaint.py",
              "gpu": torch.cuda.get_device_name(device) if cuda else None}
    results, traces, costs = {}, [], {}

    def known_fit(x1, x1k):
        """per volume: MSE and voxel agreement on the known slices"""
        d = ((x1 - x1k) ** 2 * known_t).sum((1, 2, 3, 4)) / known_t.sum()
        agree = (((x1 < 0) == (x1k < 0)).float() * known_t).sum((1, 2, 3, 4)) / known_t.sum()
        return d, agree

    # warm-up (kernel selection, optimiser imports), so the first method is not charged for it
    e1 = GX.noise(shape_t, 0, device)[0].requires_grad_(True)
    opt_w = torch.optim.Adam([e1], lr=0.0)
    rollout(e1, "euler", 1).square().mean().backward()
    opt_w.step()
    del e1, opt_w
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()

    for name, stages in methods:
        tag = f"bl_inpaint_real_dflow_{name}{sfx}"
        log(f"\n[{name}] {tag}")
        if cuda:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        flow.calls = flow.voxels = 0
        t_start = time.perf_counter()
        chk = {"seconds": 0.0, "voxels": 0}         # fit checks with the real sampler: excluded from the cost
        logical_calls = 0
        out_vols, pre_vols, cvals, eps_saved = [None] * len(jobs), [None] * len(jobs), [None] * len(jobs), []
        diag = [None] * len(jobs)     # c_init, eps mean / std in the given and the generated part
        bs = max(1, a.batch)
        i = 0
        while i < len(jobs):
            batch = jobs[i:i + bs]
            try:
                x1 = torch.from_numpy(np.stack([gt[si] for si, _, _ in batch])[:, None]).to(device)
                x1k = x1 * known_t
                eps = torch.cat([GX.noise(shape_t, eps_base + wi, device)[0] for _, _, wi in batch])
                kmean = (x1k * known_t).sum((1, 2, 3, 4)) / known_t.sum()
                c_init = a.mean_dc + (kmean - ref_mean) / a.dc_slope / a.c_gain      # as in 'warm'
                eps = eps.clone().requires_grad_(True)
                parts = [slice(0, S)] if a.hold_mean == "volume" else [slice(0, K), slice(K, S)]
                mu0 = [eps.detach()[:, :, z].mean((1, 2, 3, 4), keepdim=True) for z in parts]
                halves = [slice(0, K), slice(K, S)]
                sd0 = [eps.detach()[:, :, z].std((1, 2, 3, 4), keepdim=True).clamp_min(1e-6) for z in halves]

                def hold():
                    with torch.no_grad():
                        if a.hold_mean != "none":
                            for z, m0 in zip(parts, mu0):
                                eps[:, :, z] -= eps[:, :, z].mean((1, 2, 3, 4), keepdim=True) - m0
                        if a.norm_scope == "project_halves":
                            for z, s0 in zip(halves, sd0):
                                m = eps[:, :, z].mean((1, 2, 3, 4), keepdim=True)
                                eps[:, :, z] = m + (eps[:, :, z] - m) * (s0 / eps[:, :, z].std((1, 2, 3, 4), keepdim=True).clamp_min(1e-6))
                c = c_init.clone().requires_grad_(bool(a.fit_c))
                def new_opt():
                    if a.optimizer == "adam":
                        return torch.optim.Adam([{"params": [eps], "lr": a.lr}]
                                                + ([{"params": [c], "lr": a.lr_c}] if a.fit_c else []))
                    return torch.optim.LBFGS([eps] + ([c] if a.fit_c else []), lr=1.0, max_iter=1,
                                             history_size=10, line_search_fn="strong_wolfe")

                opt = new_opt()     # Adam keeps its state across stages; L-BFGS restarts at each stage

                def objective(x1_hat):
                    pred = x1_hat.clamp(-1.0, 1.0) if a.clamp_mse else x1_hat
                    data = ((pred - x1k) ** 2 * loss_w).sum((1, 2, 3, 4)) / loss_w.sum()
                    if a.norm_scope == "halves":
                        reg = a.w_norm * sum((eps[:, :, z].pow(2).mean((1, 2, 3, 4)) - 1) ** 2 for z in halves) / 2
                    elif a.norm_scope == "project_halves":
                        reg = torch.zeros_like(data)
                    else:
                        reg = a.w_norm * (eps.pow(2).mean((1, 2, 3, 4)) - 1) ** 2
                    reg = reg + a.w_mean * eps.mean((1, 2, 3, 4)) ** 2
                    reg = reg + a.w_c * ((c - c_init) / a.sigma_dc) ** 2
                    return data, reg

                b_chk = {"seconds": 0.0}

                def true_fit():
                    """fit of the known slices with the real sampler; its time and calls are not counted"""
                    if cuda:
                        torch.cuda.synchronize(device)
                    t0, n0 = time.perf_counter(), flow.voxels
                    with torch.no_grad():
                        r = known_fit(rollout(eps + c.view(-1, 1, 1, 1, 1), a.final_method, a.final_steps), x1k)
                    if cuda:
                        torch.cuda.synchronize(device)
                    dt = time.perf_counter() - t0
                    chk["seconds"] += dt
                    chk["voxels"] += flow.voxels - n0
                    b_chk["seconds"] += dt
                    return r

                t_b = time.perf_counter()
                elapsed = lambda: time.perf_counter() - t_b - b_chk["seconds"]
                d0, ag0 = true_fit()
                traces.append({"method": name, "batch_start": i, "stage": "start", "iter": 0, "seconds": 0.0,
                               "sampler_calls": 0, "surrogate_mse": None,
                               "true_mse": float(d0.mean()), "true_agreement": float(ag0.mean())})
                it_global, calls_b = 0, 0
                for si_, (m, st, iters) in enumerate(stages):
                    if a.optimizer == "lbfgs" and si_ > 0:
                        opt = new_opt()
                    for it in range(iters):
                        it_global += 1

                        def closure():
                            opt.zero_grad(set_to_none=True)
                            data, reg = objective(rollout(eps + c.view(-1, 1, 1, 1, 1), m, st))
                            loss = (data + reg).sum()
                            loss.backward()
                            if eps.grad is not None:
                                if gmask is not None:
                                    eps.grad.mul_(gmask)
                                if a.gen_grad_blur > 0:
                                    eps.grad[:, :, K:] = gauss_blur3d(eps.grad[:, :, K:], a.gen_grad_blur)
                            closure.data = data.detach()
                            closure.n += 1
                            return loss

                        closure.n = 0
                        if a.cosine_lr and a.optimizer == "adam":
                            f_ = lr_factor(it_global - 1, total_iters[name])
                            for grp, base in zip(opt.param_groups, [a.lr, a.lr_c]):
                                grp["lr"] = base * f_
                        opt.step(closure)
                        hold()
                        calls_b += nfe(m, st) * closure.n      # L-BFGS line search may evaluate more than once
                        last = it == iters - 1
                        row = {"method": name, "batch_start": i, "stage": f"{m}-{st}", "iter": it_global,
                               "seconds": None, "sampler_calls": calls_b, "surrogate_mse": float(closure.data.mean()),
                               "true_mse": None, "true_agreement": None}
                        if last or (a.eval_every and it_global % a.eval_every == 0):
                            if cuda:
                                torch.cuda.synchronize(device)
                            el = elapsed()
                            d, ag = true_fit()
                            row.update(seconds=round(el, 3), true_mse=float(d.mean()), true_agreement=float(ag.mean()))
                            if last:
                                log(f"  vols {i}-{i + len(batch) - 1} {m}-{st} x{iters}: last-step loss "
                                    f"{row['surrogate_mse']:.4f} | real sampler: mse {row['true_mse']:.4f}, "
                                    f"agreement {row['true_agreement']:.4f} | {el:.1f}s")
                        traces.append(row)
                # final sample with the real sampler, then paste the given slices back
                with torch.no_grad():
                    pre = rollout(eps + c.view(-1, 1, 1, 1, 1), a.final_method, a.final_steps)
                    fin = known_t * x1k + (1 - known_t) * pre
                calls_b += nfe(a.final_method, a.final_steps)
                for j, (si, s, wi) in enumerate(batch):
                    out_vols[i + j] = fin[j].float().cpu().numpy()
                    pre_vols[i + j] = pre[j, 0].float().cpu().numpy()
                    cvals[i + j] = float(c[j].detach())
                    e = eps[j, 0].detach()
                    diag[i + j] = (float(c_init[j]), float(e[:K].mean()), float(e[K:].mean()),
                                   float(e[:K].std()), float(e[K:].std()))
                if a.save_noise:
                    eps_saved.append(eps.detach().half().cpu().numpy())
                logical_calls += calls_b * len(batch)
                i += len(batch)
                del eps, c, x1, x1k, opt
                if cuda:
                    torch.cuda.empty_cache()
                log(f"  {i}/{len(jobs)}  ({elapsed():.1f}s for this batch)")
            except RuntimeError as e:
                if "out of memory" not in str(e).lower() or bs == 1:
                    raise
                traces[:] = [r for r in traces if not (r["method"] == name and r["batch_start"] == i)]
                if cuda:
                    torch.cuda.empty_cache()
                bs = max(1, bs // 2)
                log(f"  [OOM] batch -> {bs}")
        if cuda:
            torch.cuda.synchronize(device)
        secs = time.perf_counter() - t_start - chk["seconds"]
        cost = {"seconds_total": round(secs, 1), "seconds_per_volume": round(secs / len(jobs), 2),
                "sampler_calls_per_volume": round(logical_calls / len(jobs), 1),
                "network_evals_per_volume_incl_recompute": round((flow.voxels - chk["voxels"]) / S ** 3 / len(jobs), 1),
                "peak_memory_gb": round(torch.cuda.max_memory_allocated(device) / 2 ** 30, 2) if cuda else None,
                "batch": bs, "checkpointed_calls": bool(a.ckpt_calls), "amp_bf16": not a.no_amp,
                "excluded_fit_checks_seconds": round(chk["seconds"], 1),
                "note": "optimisation + final sample; the fit checks of the trace are excluded. Network calls are "
                        "per volume; with --ckpt-calls every call of the backward pass is computed twice"}
        costs[name] = cost
        log(f"  cost {cost}")

        # save as an inpainting set
        folder = root / tag
        rows = [{"i": k, "gt_index": si, "gt_file": names[si], "seed_index": s, "warm_index": wi}
                for k, (si, s, wi) in enumerate(jobs)]
        seam = {"axis": 0, "axis_name": "z (first array axis)", "seam_index": K, "size": S, "known_fraction": K / S,
                "blend_band": 0, "blend_side": "none; known slices pasted back", "pasted_back": True,
                "variant": f"dflow_{name}", "stages": stages, "known_lead": 0.0}
        D = np.asarray(diag, np.float32)
        extras = {"source": gt.astype(np.float16), "c": np.asarray(cvals, np.float32), "c_init": D[:, 0],
                  "eps_stats": D[:, 1:],     # per volume: mean given part, mean generated part, std given, std generated
                  "prepaste_known": np.stack(pre_vols)[:, :K].astype(np.float16)}
        if a.save_noise:
            extras["eps_optimised"] = np.concatenate(eps_saved)
        GX.save_set(folder, out_vols, {**common, "track": "inpaint", "source_kind": "real", "variant": f"dflow_{name}",
                                       "twin": False, "n": len(jobs), "n_src": len(gt),
                                       "seeds_per_src": a.seeds_per_src, "source": str(Path(a.gt64).resolve()),
                                       "reference_mean": ref_mean, "eps_seed_base": eps_base,
                                       "eps_index": "warm_index in index.csv: same eps as that volume of the warm set",
                                       "hidden_part_given_to_sampler": False, "seam": seam, "cost": cost,
                                       "dflow": {"stages": stages, "optimizer": a.optimizer, "lr": a.lr, "lr_c": a.lr_c,
                                                 "fit_c": a.fit_c, "hold_mean": a.hold_mean, "w_norm": a.w_norm, "w_mean": a.w_mean,
                                                 "norm_scope": a.norm_scope, "gen_grad_margin": a.gen_grad_margin,
                                                 "gen_grad_blur": a.gen_grad_blur, "cosine_lr": a.cosine_lr,
                                                 "seam_boost": a.seam_boost, "clamp_mse": a.clamp_mse,
                                                 "w_c": a.w_c}},
                    a, extras, index_rows=rows, seam_z=K)
        (folder / "meta" / "seam.json").write_text(json.dumps(seam, indent=2))
        log(f"  saved {folder}")
        vols = np.stack([v.reshape(S, S, S) for v in out_vols])
        srcs = np.stack([gt[si] for si, _, _ in jobs])
        results[name] = evaluate(vols, srcs, K, a.dmax, prepaste=np.stack(pre_vols))
        results[name]["cost"] = cost
        phi_known = (srcs[:, :K] < 0).mean((1, 2, 3))
        corr = lambda x, y: float(np.corrcoef(x, y)[0, 1]) if np.std(x) > 1e-9 and np.std(y) > 1e-9 else float("nan")
        cv = np.asarray(cvals, np.float32)
        results[name]["diagnostics"] = {
            "c_shift_over_sigma_dc_mean": float(((cv - D[:, 0]) / a.sigma_dc).mean()),
            "c_shift_over_sigma_dc_sd": float(((cv - D[:, 0]) / a.sigma_dc).std()),
            "corr_c_final_with_c_init": corr(cv, D[:, 0]),
            "eps_mean_given_part": float(D[:, 1].mean()), "eps_mean_generated_part": float(D[:, 2].mean()),
            "eps_std_given_part": float(D[:, 3].mean()), "eps_std_generated_part": float(D[:, 4].mean()),
            "corr_eps_mean_generated_with_known_porosity": corr(D[:, 2], phi_known),
            "corr_eps_mean_given_with_known_porosity": corr(D[:, 1], phi_known),
            "corr_c_final_with_known_porosity": corr(cv, phi_known)}

    # existing sets for comparison: same source cube and same eps, read from their run.json
    srcs = np.stack([gt[si] for si, _, _ in jobs])
    for cs in a.compare_sets:
        p = root / cs / "volumes.npy"
        if not p.exists():
            log(f"  compare set not found, skipped: {p}")
            continue
        run = json.loads((root / cs / "meta" / "run.json").read_text())
        sps = int(run.get("seeds_per_src", WARM_SEEDS_PER_SRC))
        if s_ := [s for _, s, _ in jobs if s >= sps]:
            log(f"  {cs}: has {sps} seeds per source, need {max(s_) + 1}; skipped")
            continue
        idx = [si * sps + s for si, s, _ in jobs]
        v = np.load(p, mmap_mode="r")
        if max(idx) >= len(v):
            log(f"  {cs}: has {len(v)} volumes, need index {max(idx)}; skipped")
            continue
        sp = root / cs / "meta" / "source.npy"
        if sp.exists():
            src_old = np.load(sp, mmap_mode="r")
            same = len(src_old) >= len(gt) and np.abs(np.asarray(src_old[:len(gt)], np.float32) - gt).max() < 1e-2
            if not same:
                log(f"  {cs}: its source cubes differ from --gt64; skipped")
                continue
        eps_same = int(run.get("eps_seed_base", -1)) == eps_base and (sps == WARM_SEEDS_PER_SRC or "eps_index" in run)
        vols = np.stack([np.asarray(v[k], np.float32).reshape(S, S, S) for k in idx])
        key = cs.replace("bl_inpaint_real_", "")
        pk = root / cs / "meta" / "prepaste_known.npy"
        pre = np.load(pk).astype(np.float32)[idx] if pk.exists() else None
        results[key] = evaluate(vols, srcs, K, a.dmax, prepaste=pre)
        results[key]["same_starting_noise"] = bool(eps_same)
        results[key]["cost"] = run.get("cost")
        log(f"  compared with {cs} ({len(idx)} matched volumes{', same starting noise' if eps_same else ''})")

    write_report(rep, results, traces, costs, a, K, log)

    if a.analyzer:
        sets = [str(root / f"bl_inpaint_real_dflow_{n}{sfx}") for n, _ in methods] + \
               [str(root / cs) for cs in a.compare_sets if (root / cs).exists()]
        cmd = [sys.executable, a.analyzer, *sets, "--out", str(rep / "analyze_injection")]
        log("\nfull checks: " + " ".join(cmd))
        r = subprocess.run(cmd)
        log(f"  analyze_injection exit code {r.returncode}")
    log(f"\nreport: {rep}")


def write_report(rep, results, traces, costs, a, K, log):
    (rep / "summary.json").write_text(json.dumps(results, indent=2, default=str))
    with open(rep / "trace.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(traces[0].keys()))
        w.writeheader()
        w.writerows(traces)
    names = list(results)
    first = results[names[0]]
    L = ["# D-Flow inpainting", "",
         f"Model `{a.model_tag}`, first {K} z-slices given, {first['n']} volumes per method (real 64^3 sources). "
         f"Every method starts from the same noise as `bl_inpaint_real_warm` and is sampled at the end with "
         f"{a.final_method}-{a.final_steps}; the given slices are pasted back after sampling.", "",
         "## Cost (per volume)", "",
         "| method | seconds | sampler calls | network evaluations | peak GPU memory (GB) |", "|---|---|---|---|---|"]
    for n in names:
        c = results[n].get("cost") or {}
        L.append(f"| {n} | {c.get('seconds_per_volume', 'n/a')} | {c.get('sampler_calls_per_volume', '8 (+ guidance)')} | "
                 f"{c.get('network_evals_per_volume_incl_recompute', c.get('evals_tile_per_volume', 'n/a'))} | "
                 f"{c.get('peak_memory_gb', 'n/a')} |")
    L += ["", "Sampler calls = network calls the optimisation asks for (forward). Network evaluations also count "
          "the recomputation in the backward pass (--ckpt-calls). The existing sets were timed in their own run, "
          "at a larger batch, so compare their seconds loosely.", "",
          "## How close and how well it continues", "",
          "| measure | better | " + " | ".join(names) + " | real |", "|---|---" + "|---" * (len(names) + 1) + "|"]

    def row(label, better, vals, real="", fmt="{:.3f}"):
        cells = ["n/a" if v is None or (isinstance(v, float) and math.isnan(v)) else fmt.format(v) for v in vals]
        L.append(f"| {label} | {better} | " + " | ".join(cells) + f" | {real} |")

    g = lambda k: [results[n].get(k) for n in names]
    row("given slices reproduced by the sampler (voxel agreement, before paste-back)", "higher, 1 = exact",
        g("known_fit_voxel_agreement"), "1")
    row("same, last given slice only", "higher", g("known_fit_last_slice_agreement"), "1")
    row("porosity error of the given slices", "lower", g("known_fit_porosity_error"), "0", "{:.4f}")
    for j, d in enumerate((1, 2, 4)):
        row(f"continuation at {d} slice{'s' if d > 1 else ''} past the join, / real", "closer to 1",
            [results[n]["continuation_ratio_d1_d2_d4"][j] for n in names], "1", "{:.2f}")
    row("porosity of the generated half", "close to real", g("porosity_generated_half"),
        f"{first['porosity_real_second_half']:.3f}")
    row("pore-solid interface of the generated half, / real", "closer to 1", g("interface_ratio"), "1", "{:.2f}")
    row("isolated solid voxels per 1000 pore voxels, generated half", "close to real",
        [None if v is None else 1000 * v for v in g("speckle_generated_half")],
        f"{1000 * first['speckle_real_second_half']:.2f}")
    row("porosity follows the given slices (slope)", "close to real", g("porosity_slope_known_to_generated"),
        f"{first['porosity_slope_real']:+.2f}", "{:+.2f}")
    dn = [n for n in names if "diagnostics" in results[n]]
    if dn:
        L += ["", "## What the optimisation did to c and to the noise (D-Flow sets of this run)", "",
              "| measure | " + " | ".join(dn) + " |", "|---" * (len(dn) + 1) + "|"]
        for lab, k, f in (("c moved, in units of sigma_dc (mean)", "c_shift_over_sigma_dc_mean", "{:+.2f}"),
                          ("c moved, spread over volumes", "c_shift_over_sigma_dc_sd", "{:.2f}"),
                          ("final c vs given porosity (corr.; -1 = c fully set by it, lower c = more pore)", "corr_c_final_with_known_porosity", "{:+.2f}"),
                          ("noise mean, given part", "eps_mean_given_part", "{:+.3f}"),
                          ("noise mean, generated part", "eps_mean_generated_part", "{:+.3f}"),
                          ("noise sd, given part (1 = untouched)", "eps_std_given_part", "{:.3f}"),
                          ("noise sd, generated part (1 = untouched)", "eps_std_generated_part", "{:.3f}"),
                          ("noise mean of the given part vs given porosity (corr.)",
                           "corr_eps_mean_given_with_known_porosity", "{:+.2f}"),
                          ("noise mean of the generated part vs given porosity (corr.)",
                           "corr_eps_mean_generated_with_known_porosity", "{:+.2f}")):
            vals = [results[n]["diagnostics"].get(k) for n in dn]
            L.append(f"| {lab} | " + " | ".join("n/a" if v is None or math.isnan(v) else f.format(v) for v in vals) + " |")
        L += ["", "Lower noise and lower c mean more pore. A positive correlation of a part's noise mean with the "
              "given porosity means that part was pushed towards solid where the given half is porous."]
    L += ["", "Continuation: correlation between the last given slice and the slice d further, averaged over volumes "
          "(same definition as analyze_injection.py), divided by the same number in the real cubes. "
          "Slope: generated-half porosity against given-half porosity across volumes.", "",
          "Files: `trace.csv` (fit against time and sampler calls; `true_*` measured with the real sampler), "
          "`summary.json`, `fit_vs_time.png`, `fit_vs_calls.png`, `continuation.png`, `cost.png`."]
    (rep / "summary.md").write_text("\n".join(L))
    log("\n" + "\n".join(L))
    try:
        plots(rep, results, traces, costs, first["continuation_real"])
    except Exception as e:  # plots must never stop the run
        log(f"  plots skipped: {e}")


def plots(rep, results, traces, costs, real):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, grid, paper = "#1B2430", "#DDD8CD", "#F7F5F0"
    cols = ["#2563B5", "#C0632B", "#8A5BB0", "#9AA5B1", "#1F6F78"]
    plt.rcParams.update({"figure.facecolor": paper, "axes.facecolor": paper, "savefig.facecolor": paper,
                         "axes.grid": True, "grid.color": grid, "axes.spines.top": False, "axes.spines.right": False,
                         "font.size": 12})
    # fit against time and against sampler calls: mean over batches of the real-sampler checks
    for xkey, xlab, fname in (("seconds", "seconds of optimisation (per batch)", "fit_vs_time.png"),
                              ("sampler_calls", "sampler calls per volume", "fit_vs_calls.png")):
        fig, ax = plt.subplots(figsize=(8, 4.5))
        for k, n in enumerate(costs):
            rows = [r for r in traces if r["method"] == n and r["true_agreement"] is not None]
            its = sorted({r["iter"] for r in rows})
            if len(its) < 2:
                continue
            x = [np.mean([r[xkey] for r in rows if r["iter"] == t]) for t in its]
            y = [np.mean([r["true_agreement"] for r in rows if r["iter"] == t]) for t in its]
            ax.plot(x, y, marker="o", ms=4, lw=2, color=cols[k % len(cols)], label=n)
        ax.set_xlabel(xlab)
        ax.set_ylabel("given slices reproduced\n(voxel agreement, real sampler)")
        if ax.get_legend_handles_labels()[0]:
            ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(rep / fname, dpi=150)
        plt.close(fig)
    # continuation
    fig, ax = plt.subplots(figsize=(8, 4.5))
    d = np.arange(1, len(real) + 1)
    ax.plot(d, real, color=ink, ls="--", lw=2, label="real cubes")
    d = d[:len(real)]
    for k, (n, r) in enumerate(results.items()):
        ax.plot(d, r["continuation_generated"], color=cols[k % len(cols)], lw=2, marker="o", ms=3, label=n)
    ax.axhline(0, color=ink, lw=0.6)
    ax.set_xlabel("slices past the join")
    ax.set_ylabel("corr. with the last known slice")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(rep / "continuation.png", dpi=150)
    plt.close(fig)
    # cost
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    names = list(costs)
    axes[0].bar(names, [costs[n]["seconds_per_volume"] for n in names], color=cols[:len(names)])
    axes[0].set_ylabel("seconds per volume")
    mem = [costs[n]["peak_memory_gb"] or 0 for n in names]
    axes[1].bar(names, mem, color=cols[:len(names)])
    axes[1].set_ylabel("peak GPU memory (GB)")
    fig.tight_layout()
    fig.savefig(rep / "cost.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
