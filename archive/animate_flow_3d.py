"""
animate_flow_3d.py
==================

Renders a 3D animation of a flow-matching sample as the cube denoises and
rotates. Produces a side-by-side comparison: volume rendering (X-ray look)
on the left, isosurface on the right. Outputs both MP4 and GIF.

The animation has three phases:
    1) Denoising sweep + rotation       (~3.5 s)  t goes 0 -> 1, camera spins
    2) Hold on final clean volume       (~1.5 s)  extra rotation, no denoising
Total ~5 s at 30 fps.

Usage
-----
    python animate_flow_3d.py \
        --ckpt outputs/cfm/p3D/ckpt_ema.pth \
        --volume-size 64 \
        --out-prefix flow_rotation

Run with -h to see all options. Sensible defaults match the training config
in train.py (unet_num_channels=48, num_res_blocks=2, volume_size=64).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

# Project imports — these come from the user's existing flow_matching package.
from flow_matching.models import UNetModel
from flow_matching.solver import ModelWrapper, ODESolver

# Rendering helpers live in a separate module so preview_render.py can use
# them without importing torch / flow_matching.
from render_utils import (
    build_frame_plan,
    find_phase_thresholds,
    make_plotters,
    render_frame,
    write_outputs,
)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)

    # Model / checkpoint
    p.add_argument("--ckpt", type=str, required=True,
                   help="Path to ckpt_ema.pth (or ckpt.pth) from training.")
    p.add_argument("--volume-size", type=int, default=64)
    p.add_argument("--channels", type=int, default=1)
    p.add_argument("--unet-num-channels", type=int, default=48)
    p.add_argument("--unet-num-res-blocks", type=int, default=2)

    # Sampling
    p.add_argument("--ode-method", type=str, default="midpoint",
                   choices=["midpoint", "rk4", "euler", "dopri5"])
    p.add_argument("--ode-steps", type=int, default=80,
                   help="Number of ODE solver steps. More = smoother denoising.")
    p.add_argument("--seed", type=int, default=42)

    # Animation
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--clip-seconds", type=float, default=5.0)
    p.add_argument("--hold-fraction", type=float, default=0.3,
                   help="Fraction of the clip spent holding on the final volume.")
    p.add_argument("--total-revolutions", type=float, default=1.0,
                   help="How many full rotations across the entire clip.")
    p.add_argument("--frame-size", type=int, default=720,
                   help="Height in pixels of each panel (width = 2x this).")

    # Rendering — multi-phase
    p.add_argument("--phase-colors", type=str, nargs="+",
                   default=["black", "#606060", "#f0f0f0"],
                   help="One colour per phase, lowest values first. Default is "
                        "pore=black, matrix=dark grey, mineral=near-white.")
    p.add_argument("--phase-thresholds", type=float, nargs="+", default=None,
                   help="Optional explicit threshold values that split the "
                        "scalar range into len(phase-colors) phases. If "
                        "omitted, thresholds are auto-detected from the "
                        "histogram of the final clean volume.")
    p.add_argument("--show-pores", action="store_true",
                   help="If set, render the lowest phase as a solid mesh in "
                        "the segmentation panel. By default it is left "
                        "transparent so internal structure stays visible.")
    p.add_argument("--background", type=str, default="#f5f5f5",
                   help="Background color. '#f5f5f5' is recommended; 'white' "
                        "also works but the lightest phase may blow out.")
    p.add_argument("--outline-color", type=str, default="dimgray",
                   help="Cube outline colour in the segmentation panel.")

    # Output
    p.add_argument("--out-prefix", type=str, default="flow_rotation",
                   help="Output prefix; produces {prefix}.mp4 and {prefix}.gif.")
    p.add_argument("--no-mp4", action="store_true")
    p.add_argument("--no-gif", action="store_true")
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")

    return p.parse_args()


# ---------------------------------------------------------------------------
# Model loading + trajectory sampling
# ---------------------------------------------------------------------------
def load_flow_model(args: argparse.Namespace) -> torch.nn.Module:
    """Reconstruct the generator and load EMA weights."""
    input_shape = (args.channels, args.volume_size, args.volume_size, args.volume_size)
    flow = UNetModel(
        input_shape,
        num_channels=args.unet_num_channels,
        num_res_blocks=args.unet_num_res_blocks,
        num_classes=1,
        class_cond=False,
        dims=3,
        attention_resolutions="999999",
        use_checkpoint=False,
        use_fp16=False,
        dropout=0.0,
    ).to(args.device)

    state = torch.load(args.ckpt, map_location=args.device)
    # Be tolerant: training also saves big dict-of-dicts checkpoints
    if isinstance(state, dict) and "model_state_dict" in state:
        # Prefer EMA if present in the bundle
        state = state.get("ema_state_dict") or state["model_state_dict"]
    flow.load_state_dict(state)
    flow.eval()
    print(f"[ok] loaded {args.ckpt}")
    return flow


@torch.no_grad()
def sample_trajectory(args: argparse.Namespace, flow: torch.nn.Module) -> np.ndarray:
    """
    Run the ODE solver and return *every* intermediate volume.

    Returns
    -------
    np.ndarray of shape (N_STEPS + 1, D, H, W), dtype float32.
    Index 0 is pure noise, index -1 is the clean sample.
    """
    class Wrapped(ModelWrapper):
        def forward(self, x, t, **extras):
            return self.model(x=x, t=t, **extras)

    torch.manual_seed(args.seed)
    x0 = torch.randn(
        1, args.channels, args.volume_size, args.volume_size, args.volume_size,
        device=args.device, dtype=torch.float32,
    )

    solver = ODESolver(Wrapped(flow))
    time_grid = torch.linspace(0.0, 1.0, args.ode_steps + 1, device=args.device)

    print(f"[..] sampling {args.ode_steps}-step trajectory ({args.ode_method})")
    traj = solver.sample(
        x_init=x0,
        step_size=None,
        method=args.ode_method,
        time_grid=time_grid,
        return_intermediates=True,
        y=None,
    )
    # Shape: (T+1, B=1, C=1, D, H, W) -> (T+1, D, H, W)
    traj_np = traj.squeeze(1).squeeze(1).cpu().numpy().astype(np.float32)
    print(f"[ok] trajectory shape {traj_np.shape}, "
          f"value range [{traj_np.min():.2f}, {traj_np.max():.2f}]")
    return traj_np


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    args = parse_args()

    flow = load_flow_model(args)
    traj = sample_trajectory(args, flow)
    del flow                                           # free GPU memory before rendering
    torch.cuda.empty_cache() if args.device == "cuda" else None

    # Color limits: use the FINAL clean volume's range (with a small margin)
    # so the three phases span the full colormap and read clearly at t=1.
    # Using the full trajectory range instead would put the clean phases in
    # only ~15% of the colormap (because pure noise has 4-5x wider range),
    # which makes the volume render look uniformly grey and washes out the
    # phase distinctions. The trade-off: noise frames look softer/less
    # contrasty, but that's actually correct — noise *should* look uniform.
    final_vol = traj[-1]
    fv_min, fv_max = float(final_vol.min()), float(final_vol.max())
    margin = 0.05 * (fv_max - fv_min)
    global_clim = (fv_min - margin, fv_max + margin)

    # Phase thresholds: auto-detect from the histogram of the FINAL clean
    # volume so each phase corresponds to one of the trained model's modes.
    # The user can override with --phase-thresholds if the auto-detection
    # picks bad cutpoints (e.g. when one mode is very small).
    n_phases = len(args.phase_colors)
    if args.phase_thresholds is not None:
        if len(args.phase_thresholds) != n_phases - 1:
            raise SystemExit(
                f"--phase-thresholds must have {n_phases - 1} values for "
                f"{n_phases} phases; got {len(args.phase_thresholds)}."
            )
        phase_thresholds = sorted(args.phase_thresholds)
    else:
        phase_thresholds = find_phase_thresholds(final_vol, n_phases=n_phases)
    print(f"[..] clim={global_clim}, phase_thresholds={phase_thresholds}, "
          f"phase_colors={args.phase_colors}")

    traj_indices, angles = build_frame_plan(args, n_traj=traj.shape[0])
    print(f"[..] rendering {len(traj_indices)} frames")

    plotters = make_plotters(args)
    frames: list[np.ndarray] = []
    for i, (idx, az) in enumerate(tqdm(list(zip(traj_indices, angles)), desc="rendering")):
        t_value = idx / (traj.shape[0] - 1)
        frame = render_frame(
            plotters,
            vol=traj[idx],
            azimuth=float(az),
            t_value=float(t_value),
            phase_thresholds=phase_thresholds,
            phase_colors=args.phase_colors,
            global_clim=global_clim,
            outline_color=args.outline_color,
            background=args.background,
            skip_first_phase=not args.show_pores,
        )
        frames.append(frame)
    for p in plotters:
        p.close()

    write_outputs(args, frames)
    return 0


if __name__ == "__main__":
    sys.exit(main())
