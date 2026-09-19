"""
preview_render.py
=================

Sanity-check the rendering pipeline without loading the trained model.

Synthesises a fake denoising trajectory (Gaussian noise blended with a
spherical-shell target) and runs the same side-by-side render as
animate_flow_3d.py. Useful for iterating on visuals on a laptop before
moving the real run to the GPU box.

    python preview_render.py --out-prefix preview
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from tqdm import tqdm

# Pure rendering helpers — no torch required for the preview.
from render_utils import (
    build_frame_plan,
    find_phase_thresholds,
    make_plotters,
    render_frame,
    write_outputs,
)


def synthesise_trajectory(volume_size: int, n_steps: int, seed: int) -> np.ndarray:
    """
    Build a fake (noise -> 3-phase structure) sweep we can render.

    Constructs a target volume whose histogram has three soft modes
    centred near -1, 0, and +1, matching the user's real flow-matching
    output for 3-phase microstructure data (pore / matrix / mineral).
    """
    rng = np.random.default_rng(seed)
    D = volume_size

    from scipy.ndimage import gaussian_filter

    # Two independent smoothed-noise fields define which phase each voxel
    # belongs to. The first field selects "low vs high" (pore vs solid),
    # the second sub-selects within the solid: matrix vs mineral.
    field_a = gaussian_filter(rng.standard_normal((D, D, D)).astype(np.float32), sigma=D * 0.07)
    field_b = gaussian_filter(rng.standard_normal((D, D, D)).astype(np.float32), sigma=D * 0.05)
    field_a = (field_a - field_a.mean()) / (field_a.std() + 1e-8)
    field_b = (field_b - field_b.mean()) / (field_b.std() + 1e-8)

    # Hard phase assignment with thresholds tuned for roughly 1/3 each.
    phase = np.zeros((D, D, D), dtype=np.float32)
    phase[field_a < -0.43] = -1.0                          # pore
    phase[(field_a >= -0.43) & (field_a <= 0.43)] = 0.0    # matrix
    phase[field_a > 0.43] = 1.0                            # mineral
    # Re-shuffle the mineral/matrix boundary using field_b for spatial variety,
    # so the three phases interlock realistically.
    swap_mask = (phase != -1.0) & (field_b > 0.0)
    phase[swap_mask & (phase == 0.0)] = 1.0
    phase[swap_mask & (phase == 1.0)] = 0.0

    # Soften the hard transitions a touch so the histogram has Gaussian-like
    # modes rather than three delta spikes.
    target = gaussian_filter(phase, sigma=0.7).astype(np.float32)
    # Add a small amount of intra-phase variation so each mode has visible width.
    target = target + 0.08 * rng.standard_normal((D, D, D)).astype(np.float32)

    noise = rng.standard_normal((D, D, D)).astype(np.float32) * 2.0

    traj = np.empty((n_steps + 1, D, D, D), dtype=np.float32)
    for i in range(n_steps + 1):
        t = i / n_steps
        traj[i] = (1.0 - t) * noise + t * target
    return traj


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--volume-size", type=int, default=64)
    p.add_argument("--ode-steps", type=int, default=80)
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--clip-seconds", type=float, default=5.0)
    p.add_argument("--hold-fraction", type=float, default=0.3)
    p.add_argument("--total-revolutions", type=float, default=1.0)
    p.add_argument("--frame-size", type=int, default=480)
    p.add_argument("--phase-colors", type=str, nargs="+",
                   default=["black", "#606060", "#f0f0f0"])
    p.add_argument("--phase-thresholds", type=float, nargs="+", default=None)
    p.add_argument("--show-pores", action="store_true")
    p.add_argument("--background", type=str, default="#f5f5f5")
    p.add_argument("--outline-color", type=str, default="dimgray")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out-prefix", type=str, default="preview")
    p.add_argument("--no-mp4", action="store_true")
    p.add_argument("--no-gif", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    traj = synthesise_trajectory(args.volume_size, args.ode_steps, args.seed)

    final_vol = traj[-1]
    fv_min, fv_max = float(final_vol.min()), float(final_vol.max())
    margin = 0.05 * (fv_max - fv_min)
    global_clim = (fv_min - margin, fv_max + margin)

    n_phases = len(args.phase_colors)
    if args.phase_thresholds is not None:
        phase_thresholds = sorted(args.phase_thresholds)
    else:
        phase_thresholds = find_phase_thresholds(final_vol, n_phases=n_phases)
    print(f"[..] clim={global_clim}, phase_thresholds={phase_thresholds}")

    traj_indices, angles = build_frame_plan(args, n_traj=traj.shape[0])
    plotters = make_plotters(args)
    frames: list[np.ndarray] = []
    for idx, az in tqdm(list(zip(traj_indices, angles)), desc="rendering"):
        t_value = idx / (traj.shape[0] - 1)
        frames.append(render_frame(
            plotters, vol=traj[idx], azimuth=float(az), t_value=float(t_value),
            phase_thresholds=phase_thresholds, phase_colors=args.phase_colors,
            global_clim=global_clim, outline_color=args.outline_color,
            background=args.background, skip_first_phase=not args.show_pores,
        ))
    for p in plotters:
        p.close()
    write_outputs(args, frames)
    return 0


if __name__ == "__main__":
    sys.exit(main())
    sys.exit(main())
