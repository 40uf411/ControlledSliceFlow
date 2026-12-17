#!/usr/bin/env python3
"""Diagnose where the bf16 GroupNorm (--unet-gn-bf16) velocity error comes from.

The base path runs GroupNorm in fp32 (fp32 weight/bias) and rounds the output to the
activation dtype once. gn_bf16 runs the CUDA kernel on the bf16 input (stats still
accumulated in fp32) with weight/bias rounded to bf16. Candidate causes, separated here:

  out_round    fp32 GroupNorm, output cast to bf16            (= base path; unavoidable part)
  bf16         current gn_bf16                                 (bf16 kernel, bf16 weight/bias)
  param_round  fp32 kernel with bf16-rounded weight/bias       (isolates weight/bias rounding)
  kernel_only  bf16 kernel without affine, fp32 affine after   (isolates the bf16 kernel)
  mixed        bf16 input + fp32 weight/bias in one kernel     (a possible fix, if supported)

Sections:
  1. Per-GroupNorm local error on the base model's own activations, against an fp32
     reference, for every variant; `coh` is the share of the error that is a per-channel
     constant (coherent: it does not average out in the next conv).
  2. Whole-model velocity error per network call along the base trajectory, per variant:
     vs the base model (bf16 autocast) and vs fp32 (`acc` = err_vs_fp32 / base_err_vs_fp32;
     ~1.0 means the variant is as accurate as the base bf16 model).
  3. One-at-a-time ablation: bf16 on a single GroupNorm, final velocity error, ranked.
  4. Speed and peak memory per flag set (forward + backward, gradient checkpointing),
     to see what gn_bf16 buys on top of the other flags.

Usage (workstation):
  source cond_ft_env.sh
  python tools/diag_gn_bf16.py --ckpt "$CKPT_BASE" --out-json "$OUT_DIR/diag_gn_bf16.json"
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import check_unet_fast as cuf  # noqa: E402
from flow_matching.models.nn import GroupNorm32  # noqa: E402
from flow_matching.models.unet import configure_unet_fast  # noqa: E402

VARIANTS = ("out_round", "bf16", "param_round", "kernel_only", "mixed")
_ORIG_FORWARD = GroupNorm32.forward


def _affine_view(p: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return p.view(1, -1, *([1] * (x.dim() - 2)))


def gn_variant(m: GroupNorm32, x: torch.Tensor, mode: str) -> torch.Tensor:
    G, eps, w, b, d = m.num_groups, m.eps, m.weight, m.bias, x.dtype
    with torch.autocast(device_type=x.device.type, enabled=False):
        if mode in ("base", "out_round"):
            return F.group_norm(x.float(), G, w.float(), b.float(), eps).to(d)
        if mode == "bf16":
            return F.group_norm(x, G, w.to(d), b.to(d), eps)
        if mode == "param_round":
            return F.group_norm(x.float(), G, w.to(d).float(), b.to(d).float(), eps).to(d)
        if mode == "kernel_only":
            y = F.group_norm(x, G, None, None, eps).float()
            return (y * _affine_view(w.float(), x) + _affine_view(b.float(), x)).to(d)
        if mode == "mixed":
            return F.group_norm(x, G, w, b, eps).to(d)
    raise ValueError(mode)


def _patched_forward(self, x):
    mode = getattr(self, "_diag_mode", None)
    if mode is None:
        return _ORIG_FORWARD(self, x)
    return gn_variant(self, x, mode)


GroupNorm32.forward = _patched_forward


def gn_modules(model) -> list[tuple[str, GroupNorm32]]:
    return [(n, m) for n, m in model.named_modules() if isinstance(m, GroupNorm32)]


def set_mode(model, mode: str | None, only: str | None = None):
    for n, m in gn_modules(model):
        m._diag_mode = mode if (only is None or n == only) else ("base" if mode is not None else None)


def rel(a: torch.Tensor, ref: torch.Tensor) -> float:
    return float((a.float() - ref).norm() / ref.norm().clamp_min(1e-12))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Diagnose bf16 GroupNorm error sources.")
    p.add_argument("--ckpt", default=None)
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--size", type=int, default=64)
    p.add_argument("--steps", type=int, default=4, help="Midpoint steps (2*steps network calls)")
    p.add_argument("--sigma-dc", type=float, default=0.14)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--top", type=int, default=15, help="Rows to print in the ablation ranking")
    p.add_argument("--skip-time", action="store_true")
    p.add_argument("--time-batch", type=int, default=6)
    p.add_argument("--time-iters", type=int, default=5)
    p.add_argument("--out-json", default=None)
    return p.parse_args(argv)


@torch.no_grad()
def base_trajectory_points(model, x0, steps, device):
    """(t, x) at every midpoint network call, following the base model in bf16 autocast."""
    pts = []
    x = x0.float().clone()
    dt = 1.0 / steps
    B = x.shape[0]
    for k in range(steps):
        t = torch.full((B,), k * dt, device=device)
        pts.append((t, x.clone()))
        with cuf._amp_ctx(device, True):
            v1 = model(t=t, x=x, y=None).float()
        xm = x + 0.5 * dt * v1
        tm = torch.full((B,), (k + 0.5) * dt, device=device)
        pts.append((tm, xm.clone()))
        with cuf._amp_ctx(device, True):
            v2 = model(t=tm, x=xm, y=None).float()
        x = x + dt * v2
    return pts


@torch.no_grad()
def vel(model, t, x, device, amp=True):
    with cuf._amp_ctx(device, amp):
        return model(t=t, x=x.clone(), y=None).float()


def main(argv=None):
    args = parse_args(argv)
    if not args.synthetic and not args.ckpt:
        sys.exit("ERROR: --ckpt is empty (is $CKPT_BASE set? run: source cond_ft_env.sh). "
                 "Pass --synthetic to test with random weights.")
    device = torch.device(args.device)
    model, info = cuf.load_base(args, device, size=args.size)
    model = model.to(device).eval()
    S = args.size
    report = {"ckpt": args.ckpt or "synthetic", "size": S, "torch": torch.__version__}
    print(f"Device: {device} | torch {torch.__version__} | ckpt: {args.ckpt or 'synthetic'} | {S}^3")

    gns = gn_modules(model)
    print(f"GroupNorm32 modules: {len(gns)}")

    x0 = cuf.make_noise_and_c(S, args.seed + 100_000, args.sigma_dc, device)
    pts = base_trajectory_points(model, x0, args.steps, device)

    # mixed-dtype kernel support
    mixed_ok = True
    try:
        _ = gn_variant(gns[0][1], torch.randn(1, gns[0][1].num_channels, 4, 4, 4, device=device,
                                              dtype=torch.bfloat16), "mixed")
    except Exception as e:  # noqa: BLE001
        mixed_ok = False
        print(f"mixed (bf16 input + fp32 weight/bias) not supported here: {str(e).splitlines()[0][:150]}")
    variants = [v for v in VARIANTS if v != "mixed" or mixed_ok]

    # ---- 1. Local per-GroupNorm error ----
    print("\n=== 1. Local error per GroupNorm (base activations at the worst call, vs fp32 GroupNorm) ===")
    print("    rel = ||y - y_fp32|| / ||y_fp32||; coh = share of that error that is a per-channel constant")
    captured: dict[str, torch.Tensor] = {}
    hooks = [m.register_forward_pre_hook(lambda mod, inp, n=n: captured.__setitem__(n, inp[0].detach().clone()))
             for n, m in gns]
    t_last, x_last = pts[-1]
    set_mode(model, "base")
    vel(model, t_last, x_last, device)
    for h in hooks:
        h.remove()

    hdr = f"  {'#':>3} {'module':44s} {'in':5s} {'C':>4}"
    for v in variants:
        hdr += f" | {v:>11s} rel  coh"
    print(hdr)
    local_rows = []
    for i, (n, m) in enumerate(gns):
        x = captured.get(n)
        if x is None:
            continue
        with torch.autocast(device_type=device.type, enabled=False):
            ref = F.group_norm(x.float(), m.num_groups, m.weight.float(), m.bias.float(), m.eps)
        row = {"idx": i, "module": n, "in_dtype": str(x.dtype).replace("torch.", ""), "C": m.num_channels}
        line = f"  {i:3d} {n[-44:]:44s} {row['in_dtype'][:5]:5s} {m.num_channels:4d}"
        red = tuple(range(2, x.dim()))
        for v in variants:
            y = gn_variant(m, x, v).float()
            e = y - ref
            r = rel(y, ref)
            coh = float((e.mean(dim=red, keepdim=True).expand_as(e)).norm() / e.norm().clamp_min(1e-30))
            row[v] = {"rel": r, "coh": coh}
            line += f" | {r:11.2e} {coh:4.2f}"
        local_rows.append(row)
        print(line)
    del captured
    report["local"] = local_rows
    if local_rows:
        print("  median rel:  " + "  ".join(
            f"{v}={np.median([r[v]['rel'] for r in local_rows]):.2e}" for v in variants))
        print("  median coh:  " + "  ".join(
            f"{v}={np.median([r[v]['coh'] for r in local_rows]):.2f}" for v in variants))

    # ---- 2. Whole-model velocity error per variant ----
    print(f"\n=== 2. Whole-model velocity error per network call (base trajectory, {len(pts)} calls) ===")
    print("    vs_base = ||v - v_base_bf16|| / ||v_base_bf16||; acc = ||v - v_fp32|| / ||v_base_bf16 - v_fp32||")
    m_base = model
    m_var = copy.deepcopy(model).eval()
    set_mode(m_base, "base")
    set_mode(m_var, None)
    v_ref = [vel(m_base, t, x, device) for t, x in pts]
    v_32 = [vel(m_base, t, x, device, amp=False) for t, x in pts]
    floor = [rel(a, b) for a, b in zip(v_ref, v_32)]
    # sanity: patched base == original forward
    v_orig = [vel(m_var, t, x, device) for t, x in pts]
    print(f"  sanity: patched 'base' vs original GroupNorm32 forward: max {max(rel(a, b) for a, b in zip(v_orig, v_ref)):.1e} (expect 0)")
    print(f"  {'floor bf16 vs fp32':18s} | per call: " + " ".join(f"{e:.1e}" for e in floor))
    whole = {"floor": floor}
    for v in variants:
        set_mode(m_var, v)
        vs_base, acc = [], []
        for (t, x), vr, v32, fl in zip(pts, v_ref, v_32, floor):
            vv = vel(m_var, t, x, device)
            vs_base.append(rel(vv, vr))
            acc.append(float((vv - v32).norm() / (vr - v32).norm().clamp_min(1e-12)))
        whole[v] = {"vs_base": vs_base, "acc": acc}
        print(f"  {v:18s} | vs_base worst {max(vs_base):.2e} x floor {max(a / max(f, 1e-12) for a, f in zip(vs_base, floor)):.2f}"
              f" | acc worst {max(acc):.2f} mean {np.mean(acc):.2f} | per call vs_base: "
              + " ".join(f"{e:.1e}" for e in vs_base))
    # original bf16_norm flag path must equal variant 'bf16'
    set_mode(m_var, None)
    m_var, _ = configure_unet_fast(m_var, gn_bf16=True)
    v_flag = [vel(m_var, t, x, device) for t, x in pts]
    set_mode(m_var, "bf16")
    v_bf = [vel(m_var, t, x, device) for t, x in pts]
    print(f"  sanity: variant 'bf16' vs real --unet-gn-bf16 flag: max {max(rel(a, b) for a, b in zip(v_bf, v_flag)):.1e} (expect 0)")
    report["whole_model"] = whole
    del m_var

    # ---- 3. One-at-a-time ablation ----
    print(f"\n=== 3. Ablation: bf16 on ONE GroupNorm, velocity error at first and last call ===")
    probe = [pts[0], pts[-1]]
    v_probe = [v_ref[0], v_ref[-1]]
    abl = []
    for i, (n, m) in enumerate(gns):
        set_mode(m_base, "bf16", only=n)
        errs = [rel(vel(m_base, t, x, device), vr) for (t, x), vr in zip(probe, v_probe)]
        abl.append({"idx": i, "module": n, "first": errs[0], "last": errs[1]})
    set_mode(m_base, "base")
    abl.sort(key=lambda r: -r["last"])
    full_last = whole["bf16"]["vs_base"][-1]
    quad = float(np.sqrt(sum(r["last"] ** 2 for r in abl)))
    lin = float(sum(r["last"] for r in abl))
    print(f"  all GroupNorms bf16 (last call): {full_last:.2e} | quadrature sum of singles {quad:.2e} | linear sum {lin:.2e}")
    for r in abl[: args.top]:
        print(f"  {r['idx']:3d} {r['module'][-60:]:60s} | first {r['first']:.2e} | last {r['last']:.2e}"
              f" | share {r['last'] ** 2 / max(quad ** 2, 1e-30):5.1%}")
    report["ablation"] = abl

    # ---- 4. Speed / memory per flag set ----
    if not args.skip_time and device.type == "cuda":
        print(f"\n=== 4. Forward+backward cost per flag set ({S}^3, batch {args.time_batch}, "
              f"gradient checkpointing, bf16 autocast) ===")
        cfgs = [
            ("base", {}),
            ("gn_bf16", dict(gn_bf16=True)),
            ("sdpa", dict(sdpa=True)),
            ("fast_no_gn", dict(sdpa=True, inplace_silu=True, nonreentrant_ckpt=True, window_attn=8)),
            ("unet_fast", dict(unet_fast=True)),
        ]
        timing = {}
        set_mode(m_base, None)
        for label, kw in cfgs:
            m = copy.deepcopy(m_base).train().requires_grad_(True)
            for mod in m.modules():
                if hasattr(mod, "use_checkpoint"):
                    mod.use_checkpoint = True
            m, _ = configure_unet_fast(m, **kw)
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            xb = torch.randn(args.time_batch, 1, S, S, S, device=device)
            tb = torch.rand(args.time_batch, device=device)
            times = []
            for it in range(args.time_iters + 2):
                torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                with cuf._amp_ctx(device, True):
                    loss = m(t=tb, x=xb, y=None).float().square().mean()
                loss.backward()
                torch.cuda.synchronize(device)
                if it >= 2:
                    times.append(time.perf_counter() - t0)
                m.zero_grad(set_to_none=True)
            peak = torch.cuda.max_memory_allocated(device) / 1024 ** 3
            timing[label] = {"s_per_iter": float(np.mean(times)), "peak_gb": peak}
            del m, xb, tb, loss
        tb0 = timing["base"]["s_per_iter"]
        for label, r in timing.items():
            print(f"  {label:11s} | {r['s_per_iter']:.3f} s/iter | x{tb0 / r['s_per_iter']:.2f} vs base"
                  f" | peak {r['peak_gb']:.2f} GB")
        report["timing"] = timing

    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved {args.out_json}")


if __name__ == "__main__":
    main()
