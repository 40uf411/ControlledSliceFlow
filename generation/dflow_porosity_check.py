#!/usr/bin/env python
# dflow_porosity_check.py -- where does the porosity link go in the D-Flow sets?
# Reads only files already on disk (volumes.npy, meta/source.npy, c.npy, c_init.npy, prepaste_known.npy,
# index.csv); no GPU, about a minute.
#   python dflow_porosity_check.py $CSF_OUT/carbonate/unet_base_e100_mid4/baseline > porosity_check.txt
# Per set, across the 60 volumes (porosity = share of voxels < 0):
#   slope_gen_known   generated-half porosity against the given half of the source (real cube ~ +0.64)
#   slope_c           final c against the starting c (1 = c unchanged, 0.5 = c halved)
#   gen_vs_c          generated-half porosity against final c (how strongly c still sets porosity)
#   own_known         porosity of the given half as the sampler made it (before paste-back) against the source's
#   gen_vs_own        generated-half porosity against that sampler-made given half
#   mult: b_c, b_known   generated-half porosity ~ c + source given-half porosity, both at once
import csv
import sys
from pathlib import Path

import json

import numpy as np

SETS = ["bl_inpaint_real_dflow_init", "bl_inpaint_real_warm", "bl_inpaint_real_warm_field_lead50",
        "bl_inpaint_real_dflow_c2f_diag", "bl_inpaint_real_dflow_c2f_nomean", "bl_inpaint_real_dflow_c2f4_nomean",
        "bl_inpaint_real_dflow_c2f_lbfgs"]


def slope(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    return float(np.polyfit(x, y, 1)[0]) if x.std() > 1e-12 else float("nan")


def main(root):
    root = Path(root)
    rows = []
    extra = sorted(p.name for p in root.glob("bl_inpaint_real_dflow_*") if p.name not in SETS)
    for name in SETS + extra:
        f = root / name
        if not (f / "volumes.npy").exists():
            print(f"  {name}: not found, skipped")
            continue
        v = np.load(f / "volumes.npy", mmap_mode="r")
        src = np.load(f / "meta" / "source.npy").astype(np.float32)
        sj = f / "meta" / "seam.json"
        K = int(json.loads(sj.read_text())["seam_index"]) if sj.exists() else 32
        if (f / "meta" / "index.csv").exists():
            idx = [int(r["gt_index"]) for r in csv.DictReader(open(f / "meta" / "index.csv"))]
        else:
            sps = int(json.loads((f / "meta" / "run.json").read_text()).get("seeds_per_src", 5))
            idx = [i // sps for i in range(len(v))]
        n = len(idx)
        phi_gen = np.array([(np.asarray(v[i][K:]) < 0).mean() for i in range(n)])
        phi_known = np.array([(src[g][:K] < 0).mean() for g in idx])
        cf = f / "meta" / "c.npy"
        c = np.load(cf).astype(float)[:n] if cf.exists() else np.full(n, np.nan)
        ci = f / "meta" / "c_init.npy"
        c0 = np.load(ci).astype(float)[:n] if ci.exists() else None
        if c0 is None and name.endswith("dflow_init"):
            c0 = c                                   # no optimisation: c is the starting c
        pp = f / "meta" / "prepaste_known.npy"
        own = (np.load(pp).astype(np.float32) < 0).mean((1, 2, 3))[:n] if pp.exists() else None
        # c taken from the given porosity and never changed (init, warm): c and phi_known are the same
        # variable, so the two-variable fit is meaningless there
        collinear = not np.isfinite(c).all() or abs(np.corrcoef(c, phi_known)[0, 1]) > 0.999
        coef = [np.nan] * 3 if collinear else np.linalg.lstsq(np.c_[np.ones(n), c, phi_known], phi_gen, rcond=None)[0]
        rows.append({"set": name.replace("bl_inpaint_real_", ""), "n": n,
                     "slope_gen_known": slope(phi_known, phi_gen),
                     "slope_c": slope(c0, c) if c0 is not None else float("nan"),
                     "c_sd": float(np.std(c)), "gen_vs_c": slope(c, phi_gen) if np.isfinite(c).all() else float("nan"),
                     "own_known": slope(phi_known, own) if own is not None else float("nan"),
                     "gen_vs_own": slope(own, phi_gen) if own is not None else float("nan"),
                     "mult_b_c": float(coef[1]), "mult_b_known": float(coef[2]),
                     "phi_gen_sd": float(phi_gen.std()), "phi_known_sd": float(phi_known.std())})
    keys = list(rows[0])
    print("\t".join(keys))
    for r in rows:
        print("\t".join(r[k] if isinstance(r[k], str) else (str(r[k]) if isinstance(r[k], int) else f"{r[k]:+.3f}")
                        for k in keys))


if __name__ == "__main__":
    main(sys.argv[1])
