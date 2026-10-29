#!/usr/bin/env python
"""Side-by-side comparison of the backbone arms: cost, training cost, receptive field, quality.

Input: a study file (JSON) per material, one entry per arm; every path is optional
and a missing one leaves n/a in the table and the arm out of that figure:

    {"material": "carbonate",
     "arms": [
       {"label": "A base U-Net",
        "cost": "runs/cost_unet_base.json",            # toolkit cost_benchmark.py
        "erf": "runs/erf_unet_base_carbonate.json",     # backbone_study/erf.py
        "train_cost": "runs/unet_base/train_cost.jsonl",# written by train.py
        "card": "reports/unet_base_e100/baseline/card/card.json"},  # toolkit baseline_card.py
       ...]}

    python backbone_study/compare.py study_carbonate.json --out reports/backbones/carbonate

Writes summary.md, summary.json and fig_*.png into --out.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

# Categorical slots 1-4 of the validated reference palette (light mode), fixed order:
# an arm keeps its colour in every figure.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#6250d6"]
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"


def load_json(p):
    return json.loads(Path(p).read_text(encoding="utf-8")) if p and Path(p).exists() else None


def load_jsonl(p):
    if not p or not Path(p).exists():
        return []
    return [json.loads(l) for l in Path(p).read_text(encoding="utf-8").splitlines() if l.strip()]


def num(v):
    try:
        x = float(v)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def fmt(v, nd=3):
    if v is None:
        return "n/a"
    if isinstance(v, str):
        return v
    if isinstance(v, (int, np.integer)) and not isinstance(v, bool):
        return str(int(v))
    v = float(v)
    if v != 0 and (abs(v) < 1e-2 or abs(v) >= 1e4):
        return f"{v:.2e}"
    return f"{v:.{nd}g}"


# ---------------------------------------------------------------------
def cost_rows(cost):
    out = {}
    if not cost:
        return out
    by = {int(r["size"]): r for r in cost}
    any_row = next(iter(by.values()))
    out["parameters (M)"] = any_row["parameters"] / 1e6
    r64 = by.get(64, {})
    out["GFLOPs per network call, 64^3"] = (num(r64.get("flops_per_nfe")) or 0) / 1e9 or None
    for s in sorted(by):
        r = by[s]
        if r.get("status") == "ok":
            out[f"ms per network call, {s}^3"] = num(r.get("time_per_nfe_ms"))
            out[f"s per volume (8 calls), {s}^3"] = num(r.get("time_per_sample_s"))
            out[f"peak inference memory GB, {s}^3"] = num(r.get("peak_memory_gb"))
        else:
            for k in ("ms per network call", "s per volume (8 calls)", "peak inference memory GB"):
                out[f"{k}, {s}^3"] = r.get("status", "error").upper()
    out["cost dtype / device"] = f"{any_row.get('dtype')} / {any_row.get('device')}"
    return out


def train_rows(rows):
    out, med = {}, {}
    for phase in ("adv", "reflow"):
        rs = [r for r in rows if r.get("phase") == phase and num(r.get("seconds"))]
        if rs:
            med[phase] = float(np.median([r["seconds"] for r in rs]))
            out[f"training s per epoch, {phase} (median, n={len(rs)})"] = med[phase]
            sps = [r["seconds_per_step"] for r in rs if num(r.get("seconds_per_step"))]
            out[f"training s per step, {phase}"] = float(np.median(sps)) if sps else None
            mem = [r["peak_memory_gb"] for r in rs if num(r.get("peak_memory_gb"))]
            out[f"training peak memory GB, {phase}"] = float(np.max(mem)) if mem else None
    if len(med) == 2:
        out["GPU-hours per 20-epoch cycle (10 adv + 10 reflow)"] = 10 * (med["adv"] + med["reflow"]) / 3600.0
    return out


def erf_rows(erf):
    out = {}
    if not erf:
        return out
    g = erf.get("global_ops", {})
    out["whole-volume layers (GroupNorm / attention / GRN)"] = (
        f"{g.get('group_norm', 0)} / {g.get('attention', 0)} / {g.get('grn', 0)}")
    for S, res in sorted(erf.get("gradient", {}).items(), key=lambda kv: int(kv[0])):
        rows = res.get("centre") or []
        if rows:
            first, last = rows[0], rows[-1]
            out[f"ERF r90 (voxels), {S}^3, first / last call"] = f"{first['r90']:.1f} / {last['r90']:.1f}"
            out[f"ERF mass beyond 32 voxels, {S}^3, first / last call"] = (
                f"{first['mass_beyond_32']:.3f} / {last['mass_beyond_32']:.3f}")
            out[f"ERF far floor, {S}^3, last call"] = last.get("far_floor")
        face = res.get("face") or []
        if face:
            out[f"ERF r90 at a face voxel, {S}^3, last call"] = face[-1]["r90"]
    for S, r in sorted(erf.get("swap", {}).items(), key=lambda kv: int(kv[0])):
        out[f"swap reach 10% / 5% (slices), {S}^3"] = f"{fmt(r.get('reach_10'))} / {fmt(r.get('reach_05'))}"
        out[f"swap difference at the far face / deep, {S}^3"] = r.get("far_rel_diff")
    return out


def card_rows(card):
    """Model-card rows (64^3) for the generated set, plus the real reference."""
    out, ref = {}, {}
    sec = (card or {}).get("1. model card (64^3)") or {}
    for k, v in sec.items():
        name, _, ds = k.rpartition(", ")
        if ds == "Gen64":
            out[f"quality: {name.strip()}"] = v
        elif ds == "GT64":
            ref[f"quality: {name.strip()}"] = v
    return out, ref


# ---------------------------------------------------------------------
def style(ax, title, xlabel, ylabel):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, color=INK, fontsize=10, loc="left")
    ax.set_xlabel(xlabel, color=INK2, fontsize=9)
    ax.set_ylabel(ylabel, color=INK2, fontsize=9)
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=8)


def figures(arms, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def legend(ax):
        if len(ax.get_lines()) + len(ax.patches) > 0:
            ax.legend(frameon=False, fontsize=8, labelcolor=INK)

    made = []
    # ---- inference cost vs size
    if any(a["cost"] for a in arms):
        fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), facecolor=SURFACE)
        for key, ax, ttl, yl in (("time_per_nfe_ms", axs[0], "Time per network call", "ms (log)"),
                                 ("peak_memory_gb", axs[1], "Peak inference memory", "GB (log)")):
            for a in arms:
                if not a["cost"]:
                    continue
                ok = [r for r in a["cost"] if r.get("status") == "ok" and num(r.get(key))]
                ax.plot([int(r["size"]) for r in ok], [r[key] for r in ok], "-o", color=a["color"], lw=2, ms=6,
                        label=a["label"])
            ax.set_yscale("log")
            ax.set_xscale("log", base=2)
            sizes = sorted({int(r["size"]) for a in arms if a["cost"] for r in a["cost"]})
            ax.set_xticks(sizes, [f"{s}³" for s in sizes])
            style(ax, ttl + " (a missing point = out of memory)", "cube side", yl)
            legend(ax)
        fig.tight_layout()
        p = out / "fig_cost.png"; fig.savefig(p, dpi=150); plt.close(fig); made.append(p.name)

    # ---- training cost
    tr = [a for a in arms if a["train_cost"]]
    if tr:
        fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), facecolor=SURFACE)
        phases = ["adv", "reflow"]
        w = 0.8 / max(len(tr), 1)
        for j, a in enumerate(tr):
            sec = [np.median([r["seconds"] for r in a["train_cost"] if r.get("phase") == ph] or [np.nan]) / 60
                   for ph in phases]
            mem = [np.max([r["peak_memory_gb"] for r in a["train_cost"] if r.get("phase") == ph
                           and num(r.get("peak_memory_gb"))] or [np.nan]) for ph in phases]
            x = np.arange(len(phases)) + (j - (len(tr) - 1) / 2) * w
            axs[0].bar(x, sec, w * 0.92, color=a["color"], label=a["label"])
            axs[1].bar(x, mem, w * 0.92, color=a["color"], label=a["label"])
        for ax, ttl, yl in ((axs[0], "Training time per epoch (median)", "minutes"),
                            (axs[1], "Training peak memory", "GB")):
            ax.set_xticks(range(len(phases)), ["adversarial", "reflow"])
            style(ax, ttl, "", yl)
            legend(ax)
        fig.tight_layout()
        p = out / "fig_train_cost.png"; fig.savefig(p, dpi=150); plt.close(fig); made.append(p.name)

    # ---- ERF radius vs call time, per size
    er = [a for a in arms if a["erf"] and a["erf"].get("gradient")]
    if er:
        sizes = sorted({int(s) for a in er for s in a["erf"]["gradient"]})
        fig, axs = plt.subplots(1, len(sizes), figsize=(5 * len(sizes), 3.6), facecolor=SURFACE, squeeze=False)
        for ax, S in zip(axs[0], sizes):
            for a in er:
                rows = (a["erf"]["gradient"].get(str(S)) or {}).get("centre") or []
                if rows:
                    ax.plot([r["t"] for r in rows], [r["r90"] for r in rows], "-o", color=a["color"], lw=2, ms=5,
                            label=a["label"])
            style(ax, f"Effective receptive field, {S}³ (centre voxel)", "flow time t of the network call",
                  "radius with 90% of |∂v/∂x| (voxels)")
            legend(ax)
        fig.tight_layout()
        p = out / "fig_erf_radius.png"; fig.savefig(p, dpi=150); plt.close(fig); made.append(p.name)

        # radial profile, largest size, first and last call
        S = max(sizes)
        fig, axs = plt.subplots(1, 2, figsize=(10, 3.6), facecolor=SURFACE)
        for ax, idx, name in ((axs[0], 0, "first call (t = 0)"), (axs[1], -1, "last call")):
            for a in er:
                rows = (a["erf"]["gradient"].get(str(S)) or {}).get("centre") or []
                if rows:
                    prof = np.asarray(rows[idx]["radial_profile"])
                    ax.plot(np.arange(len(prof)), np.maximum(prof, 1e-12), color=a["color"], lw=2,
                            label=f"{a['label']} (t = {rows[idx]['t']:.3f})")
            ax.set_yscale("log")
            style(ax, f"Gradient vs distance, {S}³, {name}", "distance from the output voxel (voxels)",
                  "mean |∂v/∂x| / its maximum (log)")
            legend(ax)
        fig.tight_layout()
        p = out / "fig_erf_profile.png"; fig.savefig(p, dpi=150); plt.close(fig); made.append(p.name)

    # ---- swap reach
    sw = [a for a in arms if a["erf"] and a["erf"].get("swap")]
    if sw:
        sizes = sorted({int(s) for a in sw for s in a["erf"]["swap"]})
        fig, axs = plt.subplots(1, len(sizes), figsize=(5 * len(sizes), 3.6), facecolor=SURFACE, squeeze=False)
        for ax, S in zip(axs[0], sizes):
            for a in sw:
                r = a["erf"]["swap"].get(str(S))
                if r:
                    ax.plot(r["distance"], np.maximum(r["mean_abs_diff_rel"], 1e-4), color=a["color"], lw=2,
                            label=a["label"])
            ax.axhline(0.10, color=INK2, lw=0.8, ls="--")
            ax.set_yscale("log")
            style(ax, f"Noise swap, {S}³: change in the unchanged half", "distance from the swap plane (slices)",
                  "mean |Δ output| / deep in swapped half (log)")
            legend(ax)
        fig.tight_layout()
        p = out / "fig_swap.png"; fig.savefig(p, dpi=150); plt.close(fig); made.append(p.name)

    # ---- ERF maps
    mp = [a for a in arms if a.get("maps") is not None]
    if mp:
        S = max(int(k.split("_")[0][1:]) for a in mp for k in a["maps"].files)
        keys = lambda a: sorted(k for k in a["maps"].files if k.startswith(f"s{S}_centre_"))
        fig, axs = plt.subplots(len(mp), 2, figsize=(7, 3.3 * len(mp)), facecolor=SURFACE, squeeze=False)
        for i, a in enumerate(mp):
            ks = keys(a)
            for j, k in enumerate((ks[0], ks[-1]) if ks else ()):
                G = a["maps"][k]
                im = np.log10(np.maximum(G / max(G.max(), 1e-30), 1e-4))
                h = axs[i, j].imshow(im, cmap="Greys", vmin=-4, vmax=0)
                cb = fig.colorbar(h, ax=axs[i, j], fraction=0.046, pad=0.03)
                cb.ax.tick_params(labelsize=7, colors=INK2)
                axs[i, j].set_xticks([]); axs[i, j].set_yticks([])
                axs[i, j].set_title(f"{a['label']}, t = {float(k.split('_t')[-1]):.3f}", fontsize=9, color=INK,
                                    loc="left")
        fig.suptitle(f"log10 |∂v/∂x| / max, XZ plane through the centre, {S}³ (z down; darker = larger)", fontsize=10,
                     color=INK)
        fig.tight_layout()
        p = out / "fig_erf_maps.png"; fig.savefig(p, dpi=150); plt.close(fig); made.append(p.name)
    return made


# ---------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("study", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    study = json.loads(a.study.read_text(encoding="utf-8"))
    base = a.study.parent
    rel = lambda p: (p if p is None or Path(p).is_absolute() else str(base / p))
    arms = []
    for i, e in enumerate(study["arms"]):
        erf_p = rel(e.get("erf"))
        maps_p = Path(erf_p).with_name(Path(erf_p).stem + "_maps.npz") if erf_p else None
        arms.append({
            "label": e["label"], "color": SERIES[i % len(SERIES)],
            "cost": load_json(rel(e.get("cost"))), "erf": load_json(erf_p),
            "train_cost": load_jsonl(rel(e.get("train_cost"))), "card": load_json(rel(e.get("card"))),
            "maps": np.load(maps_p) if maps_p and maps_p.exists() else None,
        })
    a.out.mkdir(parents=True, exist_ok=True)

    sections, ref = {}, {}
    for arm in arms:
        q, r = card_rows(arm["card"])
        ref.update({k: v for k, v in r.items() if k not in ref})
        arm["table"] = {"Cost (inference)": cost_rows(arm["cost"]), "Cost (training)": train_rows(arm["train_cost"]),
                        "Receptive field": erf_rows(arm["erf"]), "Quality, model card 64³ (generated)": q}
    for arm in arms:
        for sec, rows in arm["table"].items():
            keys = sections.setdefault(sec, [])
            keys += [k for k in rows if k not in keys]

    labels = [x["label"] for x in arms]
    lines = [f"# Backbone study: {study.get('material', '')}", ""]
    for sec, keys in sections.items():
        with_ref = sec.startswith("Quality")
        head = labels + (["real (GT64)"] if with_ref else [])
        lines += [f"## {sec}", "", "| | " + " | ".join(head) + " |", "|---|" + "---|" * len(head)]
        if not keys:
            lines.append("| (no input) |" + " |" * len(head))
        for k in keys:
            vals = [fmt(arm["table"][sec].get(k)) for arm in arms] + ([fmt(ref.get(k))] if with_ref else [])
            lines.append(f"| {k} | " + " | ".join(vals) + " |")
        lines.append("")
    made = figures(arms, a.out)
    lines += ["## Figures", ""] + [f"- `{m}`" for m in made] + [""]
    (a.out / "summary.md").write_text("\n".join(lines), encoding="utf-8")
    (a.out / "summary.json").write_text(json.dumps(
        {"material": study.get("material"), "arms": {x["label"]: x["table"] for x in arms}, "reference": ref},
        indent=1, default=str), encoding="utf-8")
    print(f"wrote {a.out / 'summary.md'} and {len(made)} figures")


if __name__ == "__main__":
    main()
