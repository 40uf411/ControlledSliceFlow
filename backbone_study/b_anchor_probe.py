#!/usr/bin/env python
"""B anchor probe (E61-70): build an isolated resume command from B_e60 with a
gradient-calibrated lambda_dc_anchor, and measure gain / c=0 spread / morphology
before (E60) vs after (E70) at both midpoint-4 and midpoint-64.

Subcommands:
  cmd   --ckpt <B/ckpt_epoch_0060.pth> --lambda-dc-anchor <val> --output-dir <new_dir>
        Prints a bash script that copies ckpt_epoch_0060.pth into <new_dir>/cfm/p3D/
        (never touching the original B folder) and resumes E61-70 ONLY via
        --stop_after_epoch 70 (preserving the exact 50-adv-epoch cosine LR schedule),
        changing ONLY lambda_dc_anchor, seed, save_every, export_every, and output_dir.

  eval  --before <B/export_e60> --after <B_probe/export_e70> --out <json>
        Paired before/after evaluation (same eps and c draws) on both ckpt.pth and
        ckpt_ema.pth at midpoint-4 and midpoint-64: global gain (95% CI), corr(c, phi),
        c=0 porosity sd, mean porosity, interface density (S_V), and mid4-vs-mid64 flip rate.
        Peak VRAM < 6 GB (CAN run next to training on a 40 GB MIG slice).

Usage:
    python backbone_study/b_anchor_probe.py cmd \
        --ckpt outputs_bb/unet_local/cfm/p3D/ckpt_epoch_0060.pth \
        --lambda-dc-anchor 5.0 \
        --output-dir outputs_bb/unet_local_anchor_probe_l5 > run_B_anchor_probe.sh

    python backbone_study/b_anchor_probe.py eval \
        --before outputs_bb/unet_local/cfm/p3D/export_e60 \
        --after  outputs_bb/unet_local_anchor_probe_l5/cfm/p3D/export_e70 \
        --out    runs/b_anchor_probe_eval.json
"""
from __future__ import annotations

import argparse
import ast
import json
import shlex
import sys
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from flow_matching.models.backbones import build_flow, load_flow_from_checkpoint  # noqa: E402


def _fmt(v):
    if isinstance(v, bool):
        return ["True" if v else "False"]
    if isinstance(v, (list, tuple)):
        return [str(x) for x in v]
    if v == "":
        return ["''"]
    return [shlex.quote(str(v))]


def _script_arg_defaults(train_py: Path) -> dict:
    """Read ScriptArguments defaults via AST (no comet_ml/matplotlib import needed)."""
    tree = ast.parse(train_py.read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ScriptArguments")
    out = {}
    for node in cls.body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            try:
                out[node.target.id] = ast.literal_eval(node.value) if node.value is not None else None
            except ValueError:
                out[node.target.id] = "<expr>"
    return out


def _same(a, b):
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return list(a) == list(b)
    try:
        return a == b or (isinstance(a, (int, float)) and isinstance(b, (int, float)) and float(a) == float(b))
    except Exception:
        return False


def cmd_build(a):
    ckpt_path = Path(a.ckpt)
    obj = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not isinstance(obj, dict) or "args" not in obj:
        sys.exit(f"{ckpt_path}: not a full training checkpoint")
    saved = obj["args"] if isinstance(obj["args"], dict) else vars(obj["args"])
    ep = int(obj.get("epoch", 0))
    if ep != 60:
        print(f"# WARNING: expected epoch 60 checkpoint, got epoch {ep}", file=sys.stderr)

    defaults = _script_arg_defaults(ROOT / "train.py")
    dataset = saved.get("dataset", "p3D")
    out_root = Path(a.output_dir)
    target_ckpt = out_root / "cfm" / dataset / ckpt_path.name

    over = {
        "output_dir": str(out_root),
        "exp": a.exp or f"{saved.get('exp', 'unet_local')}_anchor_l{a.lambda_dc_anchor:g}_e61_70",
        "resume": True,
        "do_sample": False,
        "seed": a.seed,
        "save_every": 10,
        "export_every": 10,
        "stop_after_epoch": a.stop_after_epoch,
        "lambda_dc_anchor": float(a.lambda_dc_anchor),
        "grad_log_every": a.grad_log_every,
    }
    if a.norm_impl != "legacy":
        over["bb_norm_impl"] = a.norm_impl

    tokens = []
    for k, d in defaults.items():
        if k not in saved and k not in over:
            continue
        v = over.get(k, saved.get(k))
        if k not in over and _same(v, d):
            continue
        if v is None:
            continue
        tokens.append(f"--{k} " + " ".join(_fmt(v)))

    log = a.log or f"train_B_anchor_probe_l{a.lambda_dc_anchor:g}_e{ep + 1}_{a.stop_after_epoch}.log"
    print("#!/usr/bin/env bash")
    print(f"# B anchor probe: E{ep + 1}-{a.stop_after_epoch} with lambda_dc_anchor={a.lambda_dc_anchor} (unchanged LR schedule).")
    print(f"# Original checkpoint {ckpt_path} is copied into isolated folder {out_root}.")
    print("set -euo pipefail")
    print(f"test -f {shlex.quote(str(ckpt_path))}")
    print(f"mkdir -p {shlex.quote(str(target_ckpt.parent))}")
    print(f"cp -n {shlex.quote(str(ckpt_path))} {shlex.quote(str(target_ckpt))}")
    print(f"nohup {shlex.quote(a.python)} train.py \\")
    for i, tok in enumerate(tokens):
        print(f"    {tok}" + (" \\" if i < len(tokens) - 1 else f" \\\n    > {shlex.quote(log)} 2>&1 &"))
    print(f'echo "started B anchor probe, PID $!; log: {log}"')


@torch.no_grad()
def _sample_set(model, eps: torch.Tensor, c: torch.Tensor, steps: int, batch_size: int, device: torch.device, use_amp: bool):
    amp_ctx = (lambda: torch.autocast(device_type="cuda", dtype=torch.bfloat16)) if (use_amp and device.type == "cuda") else nullcontext
    outs = []
    n = eps.size(0)
    dt = 1.0 / steps
    for i0 in range(0, n, batch_size):
        i1 = min(n, i0 + batch_size)
        x = (eps[i0:i1] + c[i0:i1]).to(device).float()
        B = x.size(0)
        for k in range(steps):
            t = k * dt
            with amp_ctx():
                v = model(t=torch.full((B,), t, device=device), x=x, y=None).float()
            xm = x + 0.5 * dt * v
            with amp_ctx():
                vm = model(t=torch.full((B,), t + 0.5 * dt, device=device), x=xm, y=None).float()
            x = x + dt * vm
        outs.append(x.cpu())
    return torch.cat(outs, dim=0)


def _metrics_from_vols(vols: torch.Tensor, c_vals: np.ndarray) -> dict[str, float]:
    """Binary (x < 0) porosity, global gain (95% bootstrap CI), corr, and interface density."""
    pore = (vols[:, 0] < 0.0).numpy()  # [N, D, H, W]
    phi = pore.mean(axis=(1, 2, 3))
    # Interface density (fraction of 6-neighbor pairs that differ)
    iface = (
        (pore[:, 1:, :, :] != pore[:, :-1, :, :]).mean(axis=(1, 2, 3))
        + (pore[:, :, 1:, :] != pore[:, :, :-1, :]).mean(axis=(1, 2, 3))
        + (pore[:, :, :, 1:] != pore[:, :, :, :-1]).mean(axis=(1, 2, 3))
    ) / 3.0
    out = {
        "n": int(len(phi)),
        "porosity_mean": float(phi.mean()),
        "porosity_sd": float(phi.std(ddof=1)) if len(phi) > 1 else 0.0,
        "interface_mean": float(iface.mean()),
    }
    if np.std(c_vals) > 1e-8:
        cc = c_vals - c_vals.mean()
        pc = phi - phi.mean()
        slope = float(np.dot(cc, pc) / np.dot(cc, cc))
        gain = slope / -0.5
        corr = float(np.corrcoef(c_vals, phi)[0, 1])
        # Bootstrap 95% CI on gain
        rng = np.random.default_rng(0)
        boots = []
        n = len(phi)
        for _ in range(500):
            idx = rng.integers(0, n, size=n)
            cb = c_vals[idx] - c_vals[idx].mean()
            pb = phi[idx] - phi[idx].mean()
            denom = float(np.dot(cb, cb))
            if denom > 1e-12:
                boots.append(float(np.dot(cb, pb) / denom) / -0.5)
        lo, hi = np.percentile(boots, [2.5, 97.5]) if boots else (gain, gain)
        out.update({
            "gain": gain,
            "gain_ci95": [float(lo), float(hi)],
            "corr": corr,
            "residual_sd": float(np.std(phi - (phi.mean() + slope * cc), ddof=1)),
        })
    return out


def cmd_eval(a):
    device = torch.device(a.device)
    use_amp = (not a.no_amp) and (device.type == "cuda")
    S = a.size

    g = torch.Generator(device="cpu").manual_seed(a.seed)
    eps_c = torch.randn((a.n_cond, 1, S, S, S), generator=g)
    c_vec = torch.randn((a.n_cond,), generator=g) * float(a.sigma_dc)
    c_cond = c_vec.view(a.n_cond, 1, 1, 1, 1)
    eps_0 = torch.randn((a.n_zero, 1, S, S, S), generator=g)
    c_zero = torch.zeros((a.n_zero, 1, 1, 1, 1))

    targets = []
    if a.synthetic:
        for tag, seed in (("before_ckpt", 1), ("after_ckpt", 2)):
            m = build_flow((1, 64, 64, 64), "unet_local", num_channels=16, num_res_blocks=1,
                           norm="layer", bottleneck_attn=False).to(device).eval()
            gg = torch.Generator(device="cpu").manual_seed(seed)
            with torch.no_grad():
                for p in m.parameters():
                    p.add_(torch.randn(p.shape, generator=gg).to(device) * 0.03)
            targets.append((tag, m))
    else:
        for label, folder in (("before", Path(a.before)), ("after", Path(a.after))):
            for fname in a.weights:
                p = folder / fname if folder.is_dir() else folder
                if not p.is_file():
                    continue
                m, _ = load_flow_from_checkpoint(p, device=device)
                targets.append((f"{label}:{p.name}", m))

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    results = {}
    print(f"\n=== B Anchor Probe Gain Eval (S={S}, n_cond={a.n_cond}, n_zero={a.n_zero}, sigma_dc={a.sigma_dc}) ===")
    for tag, model in targets:
        results[tag] = {}
        vols_by_steps = {}
        for steps in a.steps_list:
            v_c = _sample_set(model, eps_c, c_cond, steps, a.batch_size, device, use_amp)
            v_0 = _sample_set(model, eps_0, c_zero, steps, a.batch_size, device, use_amp)
            vols_by_steps[steps] = v_c
            mc = _metrics_from_vols(v_c, c_vec.numpy())
            m0 = _metrics_from_vols(v_0, np.zeros(a.n_zero))
            results[tag][f"mid{steps}"] = {"cond": mc, "c0": m0}
            print(
                f"  {tag:24s} mid{steps:<2d} | gain={mc['gain']:.3f} [{mc['gain_ci95'][0]:.3f},{mc['gain_ci95'][1]:.3f}] "
                f"corr={mc['corr']:+.3f} | c=0 sd={m0['porosity_sd']:.4f} | phi={mc['porosity_mean']:.3f} S_V={mc['interface_mean']:.3f}"
            )
        if len(a.steps_list) >= 2:
            s_lo, s_hi = min(a.steps_list), max(a.steps_list)
            flips = float(((vols_by_steps[s_lo] < 0) != (vols_by_steps[s_hi] < 0)).float().mean().item())
            results[tag][f"flip_rate_mid{s_lo}_vs_mid{s_hi}"] = flips
            print(f"    -> mid{s_lo} vs mid{s_hi} voxel flip rate: {flips:.4f}")

    peak_gb = (torch.cuda.max_memory_allocated(device) / 1024 ** 3) if device.type == "cuda" else 0.0
    print(f"peak VRAM = {peak_gb:.2f} GB")
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps({"peak_memory_gb": round(peak_gb, 3), "results": results}, indent=2), encoding="utf-8")
        print(f"wrote {a.out}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="sub", required=True)

    p_cmd = sub.add_parser("cmd", help="generate isolated E61-70 resume script for B_e60")
    p_cmd.add_argument("--ckpt", required=True, help="B_e60 full checkpoint (ckpt_epoch_0060.pth)")
    p_cmd.add_argument("--lambda-dc-anchor", type=float, required=True, help="calibrated from measure_grad_ratio.py")
    p_cmd.add_argument("--output-dir", required=True, help="isolated output dir (never overwrite original B)")
    p_cmd.add_argument("--exp", default=None)
    p_cmd.add_argument("--seed", type=int, default=61)
    p_cmd.add_argument("--stop-after-epoch", type=int, default=70)
    p_cmd.add_argument("--grad-log-every", type=int, default=50)
    p_cmd.add_argument("--norm-impl", default="legacy", choices=["legacy", "chunked"],
                       help="keep 'legacy' for strict parity with B_e60, or 'chunked' for speed")
    p_cmd.add_argument("--python", default="python")
    p_cmd.add_argument("--log", default=None)

    p_ev = sub.add_parser("eval", help="paired before/after gain evaluation (mid4 + mid64)")
    p_ev.add_argument("--before", help="export_e60 folder (or single .pth)")
    p_ev.add_argument("--after", help="export_e70 folder (or single .pth)")
    p_ev.add_argument("--weights", nargs="+", default=["ckpt.pth", "ckpt_ema.pth"])
    p_ev.add_argument("--steps-list", nargs="+", type=int, default=[4, 64])
    p_ev.add_argument("--n-cond", type=int, default=100)
    p_ev.add_argument("--n-zero", type=int, default=50)
    p_ev.add_argument("--sigma-dc", type=float, default=0.14)
    p_ev.add_argument("--size", type=int, default=64)
    p_ev.add_argument("--batch-size", type=int, default=10)
    p_ev.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p_ev.add_argument("--no-amp", action="store_true")
    p_ev.add_argument("--seed", type=int, default=0)
    p_ev.add_argument("--out", type=Path, default=None)
    p_ev.add_argument("--synthetic", action="store_true")

    a = ap.parse_args(argv)
    if a.sub == "cmd":
        cmd_build(a)
    else:
        cmd_eval(a)


if __name__ == "__main__":
    main()
