# =====================================================================
# cfields_make.py  --  Robust spatial DC-offset template generator.
#
# Consolidates everything learned about spatial conditioning of the
# flow-matching microstructure model via the prior decomposition x0 = eps + c(x):
#
#   * The model has a global/low-frequency DC degree of freedom (offset->mean
#     sensitivity ~1). Spatially-varying c lets you prescribe a LOCAL porosity
#     map; the model fills in texture.
#   * Controllability is bounded by the model's learned realism prior: it
#     follows c where the requested LOCAL structure stays on the material's
#     manifold (smooth gradients between realistic porosities), and RESISTS
#     requests for locally-unrealistic structure (pore-free voids, sharp
#     sub-receptive-field inclusions). Resistance is asymmetric (adding pores
#     vs removing them), because the material's structural vocabulary is.
#
# Design choices that follow:
#   * Background sits at the DATA MEAN offset (in-distribution), not an extreme.
#   * Features deviate MODESTLY and SYMMETRICALLY (+/- C_DELTA) around the mean.
#   * Both feature signs (_pos more-pore, _neg more-solid) so asymmetry is
#     measurable.
#   * Optional FULL INVERSION (_inv): reflect the whole field through the mean
#     (feature + background swap) -- the only way ramps/random get an opposite.
#   * Feature-size sweeps to locate the controllable length-scale floor.
#   * "off_vocab" stress templates: deliberately out-of-distribution requests
#     (extreme offsets, pore-free voids) to probe where the prior overrides c
#     and whether the ODE trajectory destabilizes.
#
# Output: c_<name>.npy of shape (1,D,H,W), previews, and manifest.csv.
# Edit CONFIG, then:  python cfields_make.py
# =====================================================================

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

try:
    from scipy.ndimage import gaussian_filter
    _HAS_SCIPY = True
except Exception:
    _HAS_SCIPY = False

# =====================================================================
# CONFIG
# =====================================================================
OUTPUT_DIR = "c_fields"
VOLUME_SIZE = 64
IN_CHANNELS = 1

# Background offset giving the realistic mean porosity = model's offset=0
# baseline out_mean. Keeps every template in-distribution.
C_MEAN_OFFSET = -0.147

# Local deviation around the mean (within texture-safe band). Feature swing is
# +/- C_DELTA about the background.
C_DELTA = 0.15

FEATURE_SIGN = "both"        # "+1" | "-1" | "both"  (flip FEATURE only)
EMIT_OPPOSITE = True         # also emit _inv = 2*base - field (full mirror)

SMOOTH_SIGMA = 5.0
RENORM_LOCALIZED = True      # restore localized feature amplitude post-smooth

# Which families to emit
EMIT_STRUCTURED = True       # ramps, half-split, random, uniform
EMIT_LOCALIZED = True        # blobs, tubes, bands, two-blobs
EMIT_SWEEPS = True           # feature-size sweeps
EMIT_OFF_VOCAB = True        # out-of-distribution stress probes

TUBE_RADII_SWEEP = [0.06, 0.10, 0.15, 0.20]
BLOB_RADII_SWEEP = [0.10, 0.15, 0.20, 0.28]

RANDOM_SMOOTH_SIGMA = 10.0

# off-vocab stress: extreme offsets the texture-safe sweep did NOT cover, and
# a pore-free void request. These SHOULD partly fail / be overridden by the
# prior; the point is to see HOW (and whether the ODE trajectory breaks).
OFF_VOCAB_EXTREME = 0.8      # uniform offset well beyond texture-safe range
SEED = 0


# =====================================================================
def _coords(D, H, W):
    z = np.linspace(0, 1, D)[:, None, None]
    y = np.linspace(0, 1, H)[None, :, None]
    x = np.linspace(0, 1, W)[None, None, :]
    return z, y, x


def _smooth(f, s):
    return gaussian_filter(f, sigma=s, mode="nearest") if (s > 0 and _HAS_SCIPY) else f


def _renorm_dev(field, base, max_dev):
    dev = field - base
    m = float(np.abs(dev).max())
    return field if m < 1e-9 else base + dev * (max_dev / m)


def build_uniform(D, H, W, val):
    return np.full((D, H, W), val, dtype=np.float32)


def build_ramp(D, H, W, axis, base, delta):
    z, y, x = _coords(D, H, W)
    c = np.broadcast_to({"z": z, "y": y, "x": x}[axis], (D, H, W)).astype(np.float32)
    return (base + (2 * c - 1.0) * delta).astype(np.float32)


def build_half_split(D, H, W, axis, base, delta):
    z, y, x = _coords(D, H, W)
    c = np.broadcast_to({"z": z, "y": y, "x": x}[axis], (D, H, W))
    return (base + np.where(c < 0.5, +delta, -delta)).astype(np.float32)


def build_blob(D, H, W, center, radius, base, dev):
    z, y, x = _coords(D, H, W)
    cz, cy, cx = center
    g = np.exp(-(((z - cz) ** 2 + (y - cy) ** 2 + (x - cx) ** 2)) / (2 * radius ** 2))
    return np.broadcast_to(base + dev * g, (D, H, W)).astype(np.float32).copy()


def build_tube(D, H, W, axis, c2d, radius, base, dev):
    z, y, x = _coords(D, H, W)
    if axis == "x":
        a, b, ca, cb = y, z, c2d[0], c2d[1]
    elif axis == "y":
        a, b, ca, cb = x, z, c2d[0], c2d[1]
    else:
        a, b, ca, cb = x, y, c2d[0], c2d[1]
    g = np.exp(-((a - ca) ** 2 + (b - cb) ** 2) / (2 * radius ** 2))
    return np.broadcast_to(base + dev * g, (D, H, W)).astype(np.float32).copy()


def build_plane_band(D, H, W, axis, center, hw, base, dev):
    z, y, x = _coords(D, H, W)
    c = np.broadcast_to({"z": z, "y": y, "x": x}[axis], (D, H, W))
    g = np.exp(-((c - center) ** 2) / (2 * hw ** 2))
    return (base + dev * g).astype(np.float32)


def build_random_smooth(D, H, W, sigma, base, delta, rng):
    f = _smooth(rng.normal(0, 1, (D, H, W)).astype(np.float32), sigma)
    s = f.std()
    if s < 1e-9:
        return np.full((D, H, W), base, dtype=np.float32)
    field = base + (f / s) * delta
    return np.clip(field, base - 2 * delta, base + 2 * delta).astype(np.float32)


def build_two_blobs(D, H, W, base, dev):
    b1 = build_blob(D, H, W, (0.3, 0.3, 0.3), 0.12, base, dev)
    b2 = build_blob(D, H, W, (0.7, 0.7, 0.7), 0.12, base, dev)
    d1, d2 = b1 - base, b2 - base
    return base + np.where(np.abs(d1) > np.abs(d2), d1, d2)


# =====================================================================
def main():
    rng = np.random.default_rng(SEED)
    out = Path(OUTPUT_DIR); out.mkdir(parents=True, exist_ok=True)
    prev = out / "previews"; prev.mkdir(exist_ok=True)
    D = H = W = VOLUME_SIZE
    base, delta = C_MEAN_OFFSET, C_DELTA

    if not _HAS_SCIPY and SMOOTH_SIGMA > 0:
        print("WARNING: scipy missing; no smoothing. Install scipy or SMOOTH_SIGMA=0.")

    print(f"background={base:+.3f}  delta=+/-{delta:.3f}  "
          f"features in [{base-delta:+.3f},{base+delta:+.3f}]")
    signs = ({"pos": +1.0, "neg": -1.0} if FEATURE_SIGN == "both"
             else {"": float(FEATURE_SIGN)})

    jobs = []  # (name, field, is_localized)

    if EMIT_STRUCTURED:
        jobs += [
            ("uniform_mean", build_uniform(D, H, W, base), False),
            ("ramp_x", build_ramp(D, H, W, "x", base, delta), False),
            ("ramp_y", build_ramp(D, H, W, "y", base, delta), False),
            ("ramp_z", build_ramp(D, H, W, "z", base, delta), False),
            ("half_split_x", build_half_split(D, H, W, "x", base, delta), False),
            ("random_smooth", build_random_smooth(D, H, W, RANDOM_SMOOTH_SIGMA, base, delta, rng), False),
        ]

    def loc_set(sv):
        return [
            ("corner_blob", build_blob(D, H, W, (0.2, 0.2, 0.2), 0.18, base, sv * delta)),
            ("center_blob", build_blob(D, H, W, (0.5, 0.5, 0.5), 0.18, base, sv * delta)),
            ("tube_x", build_tube(D, H, W, "x", (0.5, 0.5), 0.10, base, sv * delta)),
            ("tube_z", build_tube(D, H, W, "z", (0.5, 0.5), 0.10, base, sv * delta)),
            ("plane_band_xy", build_plane_band(D, H, W, "z", 0.5, 0.10, base, sv * delta)),
            ("two_blobs", build_two_blobs(D, H, W, base, sv * delta)),
        ]

    if EMIT_LOCALIZED:
        for sfx, sv in signs.items():
            for nm, fld in loc_set(sv):
                jobs.append((f"{nm}_{sfx}" if sfx else nm, fld, True))

    if EMIT_SWEEPS:
        for r in TUBE_RADII_SWEEP:
            for sfx, sv in signs.items():
                nm = f"tube_x_r{int(round(r*100)):02d}" + (f"_{sfx}" if sfx else "")
                jobs.append((nm, build_tube(D, H, W, "x", (0.5, 0.5), r, base, sv * delta), True))
        for r in BLOB_RADII_SWEEP:
            for sfx, sv in signs.items():
                nm = f"blob_r{int(round(r*100)):02d}" + (f"_{sfx}" if sfx else "")
                jobs.append((nm, build_blob(D, H, W, (0.5, 0.5, 0.5), r, base, sv * delta), True))

    if EMIT_OFF_VOCAB:
        # extreme uniform offsets (beyond texture-safe) -> prior should override
        jobs.append(("offvocab_extreme_high", build_uniform(D, H, W, base + OFF_VOCAB_EXTREME), False))
        jobs.append(("offvocab_extreme_low", build_uniform(D, H, W, base - OFF_VOCAB_EXTREME), False))
        # a sharp deep void (pore-free request the carbonate prior resists)
        void = build_blob(D, H, W, (0.5, 0.5, 0.5), 0.12, base, -3.0 * delta)
        jobs.append(("offvocab_deep_void", void, True))

    manifest = []
    for name, field, is_loc in jobs:
        if name not in ("random_smooth", "uniform_mean") and not name.startswith("offvocab_extreme"):
            field = _smooth(field, SMOOTH_SIGMA)
        if RENORM_LOCALIZED and is_loc and not name.startswith("offvocab"):
            field = _renorm_dev(field, base, delta)
        field = field.astype(np.float32)[None]

        variants = [(name, field, False)]
        if EMIT_OPPOSITE and not name.startswith("offvocab"):
            variants.append((f"{name}_inv", (2.0 * base - field).astype(np.float32), True))

        for vname, vfield, is_inv in variants:
            np.save(out / f"c_{vname}.npy", vfield)
            manifest.append({
                "template": vname, "cmin": float(vfield.min()), "cmax": float(vfield.max()),
                "cmean": float(vfield.mean()), "localized": is_loc, "inverted": is_inv,
                "off_vocab": vname.startswith("offvocab"),
            })
            _save_preview(vfield[0], prev / f"c_{vname}.png", vname, base, delta)

    with open(out / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest[0].keys()))
        w.writeheader(); w.writerows(manifest)

    n_off = sum(m["off_vocab"] for m in manifest)
    print(f"\nWrote {len(manifest)} templates to {out}/  ({n_off} off-vocab stress probes)")
    print("Pipeline: cfields_make.py -> cfields_sample.py -> cfields_analyze.py")


def _save_preview(field, path, title, base, delta):
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    D, H, W = field.shape
    vmin, vmax = base - delta, base + delta
    fig, ax = plt.subplots(1, 3, figsize=(10, 3.2))
    ax[0].imshow(field[D // 2], vmin=vmin, vmax=vmax, cmap="coolwarm"); ax[0].set_title("XY")
    ax[1].imshow(field[:, H // 2], vmin=vmin, vmax=vmax, cmap="coolwarm"); ax[1].set_title("XZ")
    im = ax[2].imshow(field[:, :, W // 2], vmin=vmin, vmax=vmax, cmap="coolwarm"); ax[2].set_title("YZ")
    for a in ax:
        a.set_xticks([]); a.set_yticks([])
    fig.colorbar(im, ax=ax, shrink=0.7, label="c (blue=solid, red=pore)")
    fig.suptitle(f"{title}  (bg={base:+.2f})")
    fig.savefig(path, dpi=100, bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    main()
