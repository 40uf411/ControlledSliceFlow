"""
render_utils.py
===============

Rendering helpers shared by animate_flow_3d.py and preview_render.py.
This module deliberately depends only on numpy / pyvista / imageio so the
preview script can run on a laptop without torch installed.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import pyvista as pv


def build_frame_plan(
    args: argparse.Namespace, n_traj: int
) -> tuple[np.ndarray, np.ndarray]:
    """
    Map each output frame to (trajectory index, camera azimuth).

    Phase 1: denoising sweep    -> traj index advances 0 -> n_traj-1
    Phase 2: hold on clean      -> traj index pinned at n_traj-1

    Camera azimuth rotates linearly across the entire clip.
    """
    total_frames = int(round(args.fps * args.clip_seconds))
    hold_frames = int(round(total_frames * args.hold_fraction))
    sweep_frames = total_frames - hold_frames

    sweep_idx = np.linspace(0, n_traj - 1, sweep_frames).astype(int)
    hold_idx = np.full(hold_frames, n_traj - 1, dtype=int)
    traj_indices = np.concatenate([sweep_idx, hold_idx])

    angles = np.linspace(0.0, 360.0 * args.total_revolutions, total_frames)
    return traj_indices, angles


def make_plotters(args: argparse.Namespace) -> tuple[pv.Plotter, pv.Plotter]:
    """
    Two separate off-screen plotters (one per panel).

    Using two plotters instead of a single shape=(1,2) plotter is deliberate:
    `add_volume` inside a multi-viewport plot is fragile in PyVista (the
    volume mapper sometimes ends up attached to the wrong renderer and you
    get an empty left panel). Rendering each panel independently and
    stitching them with numpy is rock-solid and only marginally slower.
    """
    vol_plotter = pv.Plotter(
        off_screen=True, window_size=(args.frame_size, args.frame_size), border=False,
    )
    iso_plotter = pv.Plotter(
        off_screen=True, window_size=(args.frame_size, args.frame_size), border=False,
    )
    vol_plotter.background_color = args.background
    iso_plotter.background_color = args.background
    return vol_plotter, iso_plotter


def volume_to_pvgrid(vol: np.ndarray) -> pv.ImageData:
    """Wrap a numpy volume as a PyVista ImageData with point-centred scalars."""
    grid = pv.ImageData(dimensions=vol.shape)
    grid.point_data["values"] = vol.flatten(order="F")
    return grid


def find_phase_thresholds(
    volume: np.ndarray, n_phases: int = 3, nbins: int = 128,
    smooth_sigma: float = 2.0,
) -> list[float]:
    """
    Find threshold values that separate phases in a multi-modal histogram.

    For 3-phase data with soft modes near (-1, 0, +1), the histogram has
    three peaks separated by two valleys. We find those valleys and use
    them as cutpoints. This works whether the modes are exactly at integers
    or shifted — the algorithm just looks at where the density is lowest
    between peaks.

    Returns a sorted list of n_phases-1 threshold values.
    """
    flat = volume.ravel()
    # Clip extreme tails so the histogram resolves the modes clearly.
    lo, hi = np.percentile(flat, [1, 99])
    clipped = np.clip(flat, lo, hi)
    counts, edges = np.histogram(clipped, bins=nbins, range=(lo, hi))
    centres = 0.5 * (edges[:-1] + edges[1:])

    # Smooth the histogram so we find broad valleys, not single-bin dips.
    counts = counts.astype(np.float64)
    if smooth_sigma > 0:
        # Light Gaussian smoothing via FFT-free convolution to avoid scipy dep.
        k = max(3, int(smooth_sigma * 4)) | 1  # odd kernel size
        x = np.arange(k) - k // 2
        kernel = np.exp(-(x ** 2) / (2 * smooth_sigma ** 2))
        kernel /= kernel.sum()
        counts = np.convolve(counts, kernel, mode="same")

    # Find local maxima (peaks) and minima (valleys) in the smoothed histogram.
    d = np.diff(counts)
    sign_changes = np.diff(np.sign(d))
    peak_idx = np.where(sign_changes < 0)[0] + 1
    valley_idx = np.where(sign_changes > 0)[0] + 1

    # If we don't find enough peaks, fall back to evenly-spaced thresholds.
    if len(peak_idx) < n_phases:
        return list(np.linspace(lo, hi, n_phases + 1)[1:-1])

    # Keep the n_phases tallest peaks (by sorted position).
    peak_heights = counts[peak_idx]
    keep = np.argsort(peak_heights)[-n_phases:]
    peaks = np.sort(peak_idx[keep])

    # Between each pair of adjacent peaks, take the bin with the lowest count
    # as the threshold (or fall back to the midpoint if no valley exists there).
    thresholds = []
    for a, b in zip(peaks[:-1], peaks[1:]):
        between = counts[a:b + 1]
        if len(between) == 0:
            thresholds.append(float(centres[(a + b) // 2]))
            continue
        local_min = a + int(np.argmin(between))
        thresholds.append(float(centres[local_min]))
    return thresholds


def _text_color_for(background: str) -> str:
    """Pick a readable overlay text colour for the chosen background."""
    light_named = {"white", "lightgray", "lightgrey", "ivory", "snow", "ghostwhite"}
    bg = background.lower().strip()
    if bg in light_named:
        return "black"
    if bg.startswith("#") and len(bg) == 7:
        try:
            r, g, b = int(bg[1:3], 16), int(bg[3:5], 16), int(bg[5:7], 16)
            if min(r, g, b) >= 0xC0:
                return "black"
        except ValueError:
            pass
    return "white"


def _build_multiphase_opacity(n_phases: int) -> list[float]:
    """
    Opacity ramp for the volume rendering with multi-phase data.

    Returns a short list of per-voxel opacity control points that PyVista
    interpolates across the colour-mapping scalar range.

    For 3 phases (pore=dark / matrix=mid / mineral=light) on a light
    background, the empirically-tuned ramp is a U-shape: HIGHER opacity at
    both ends so dark and light voxels register clearly, LOWER opacity in
    the middle so the matrix doesn't dominate. This was validated by
    sweeping opacity profiles and measuring contrast (std of output
    pixels): the U-shape gives clearly separable three-shade output, while
    a flat or monotonic ramp produces a washed-out gradient.

    Counterintuitive note: dark phases need MORE opacity than light phases
    in volume rendering, because the bright background bleeds through any
    voxel with low opacity — making low-opacity dark voxels invisible.
    """
    if n_phases == 3:
        return [0.30, 0.15, 0.05, 0.15, 0.30]
    return [0.04, 0.08, 0.12, 0.16, 0.20]


def _build_multiphase_colormap(phase_colors: list[str]):
    """
    Build a custom colormap that maps each phase to its target colour with
    sharp transitions between phases.

    The returned object is a matplotlib Colormap that PyVista accepts via
    the `cmap` argument. Phases are placed at the centre of equal-width
    bands across the [0, 1] colormap range; mappings between phases use
    short ramps so the boundaries read as distinct rather than blended.
    """
    from matplotlib.colors import LinearSegmentedColormap
    n = len(phase_colors)
    # Build (position, colour) pairs. Each phase occupies a band of width 1/n,
    # and we put narrow transitions (5% of the band) between bands.
    band = 1.0 / n
    stops = []
    for i, c in enumerate(phase_colors):
        lo = i * band + 0.05 * band
        hi = (i + 1) * band - 0.05 * band
        stops.append((lo, c))
        stops.append((hi, c))
    # Force endpoints
    stops[0] = (0.0, phase_colors[0])
    stops[-1] = (1.0, phase_colors[-1])
    return LinearSegmentedColormap.from_list("multiphase", stops, N=256)


def _render_volume_panel(
    plotter: pv.Plotter, grid: pv.ImageData, azimuth: float, t_value: float,
    global_clim: tuple[float, float], phase_colors: list[str], text_color: str,
) -> np.ndarray:
    plotter.clear()
    opacity = _build_multiphase_opacity(len(phase_colors))
    cmap_obj = _build_multiphase_colormap(phase_colors)
    plotter.add_volume(
        grid, scalars="values", cmap=cmap_obj, clim=global_clim,
        opacity=opacity, shade=False, show_scalar_bar=False,
    )
    plotter.camera_position = "iso"
    plotter.camera.azimuth = azimuth
    plotter.camera.zoom(1.15)
    plotter.add_text("volume rendering", position="upper_left",
                     font_size=10, color=text_color)
    plotter.add_text(f"t = {t_value:.2f}", position="lower_left",
                     font_size=10, color=text_color)
    return np.asarray(plotter.screenshot(return_img=True))


def _render_isosurface_panel(
    plotter: pv.Plotter, grid: pv.ImageData, azimuth: float, t_value: float,
    phase_thresholds: list[float], phase_colors: list[str],
    global_clim: tuple[float, float], outline_color: str, text_color: str,
    skip_first_phase: bool = True,
) -> np.ndarray:
    """
    Render the multi-phase segmentation panel.

    For each phase we use `grid.threshold([lo, hi])` to extract the voxels
    in that value range as a solid block, then render them in the phase's
    colour. The first phase (pores) is typically skipped because rendering
    it as solid would occlude everything else; setting `skip_first_phase=False`
    is useful for debugging but not for the final look.
    """
    plotter.clear()
    vmin, vmax = global_clim
    bounds = [vmin] + list(phase_thresholds) + [vmax]
    n_phases = len(phase_colors)
    assert len(bounds) == n_phases + 1, "thresholds + colors don't match"

    for i in range(n_phases):
        if skip_first_phase and i == 0:
            continue  # pores stay transparent / show as background
        lo, hi = bounds[i], bounds[i + 1]
        # `threshold` extracts the subset of voxels with values in [lo, hi].
        # invert=False is the default but stating it for clarity.
        try:
            sub = grid.threshold(value=(lo, hi), scalars="values", invert=False)
            if sub.n_points > 0:
                plotter.add_mesh(
                    sub, color=phase_colors[i], show_scalar_bar=False,
                    smooth_shading=False, specular=0.15, specular_power=15,
                    ambient=0.4, diffuse=0.7,
                )
        except Exception:
            pass

    plotter.add_mesh(grid.outline(), color=outline_color, line_width=1)
    plotter.camera_position = "iso"
    plotter.camera.azimuth = azimuth
    plotter.camera.zoom(1.15)
    plotter.add_text("phase segmentation", position="upper_left",
                     font_size=10, color=text_color)
    plotter.add_text(f"t = {t_value:.2f}", position="lower_left",
                     font_size=10, color=text_color)
    return np.asarray(plotter.screenshot(return_img=True))


def render_frame(
    plotters: tuple[pv.Plotter, pv.Plotter],
    vol: np.ndarray,
    azimuth: float,
    t_value: float,
    phase_thresholds: list[float],
    phase_colors: list[str],
    global_clim: tuple[float, float],
    outline_color: str = "dimgray",
    background: str = "#f5f5f5",
    skip_first_phase: bool = True,
) -> np.ndarray:
    """
    Render one frame (volume + segmentation panels) and stitch them.

    Parameters
    ----------
    plotters : (volume_plotter, segmentation_plotter) from make_plotters()
    vol : current 3D volume to display (D, H, W)
    azimuth : camera angle in degrees
    t_value : normalized timestep label for overlay text
    phase_thresholds : n_phases - 1 cutpoints that split the value range
        into n_phases buckets. For 3 phases with modes near (-1, 0, +1)
        these would typically be near (-0.5, +0.5).
    phase_colors : one colour per phase, ordered from lowest values to
        highest. For pore/matrix/mineral on a white background:
        ['black', '#606060', '#f0f0f0'].
    global_clim : (vmin, vmax) reused across all frames for stable colour
        mapping in the volume panel
    outline_color : cube outline colour on the segmentation panel
    background : background colour (used to pick readable overlay text)
    skip_first_phase : if True (default), the lowest phase is not drawn
        as a solid mesh in the segmentation panel — useful when phase 0
        is pores and you want to see through them.
    """
    vol_plotter, iso_plotter = plotters
    grid = volume_to_pvgrid(vol)
    text_color = _text_color_for(background)
    left = _render_volume_panel(
        vol_plotter, grid, azimuth, t_value, global_clim,
        phase_colors=phase_colors, text_color=text_color,
    )
    right = _render_isosurface_panel(
        iso_plotter, grid, azimuth, t_value,
        phase_thresholds=phase_thresholds, phase_colors=phase_colors,
        global_clim=global_clim, outline_color=outline_color,
        text_color=text_color, skip_first_phase=skip_first_phase,
    )
    if left.shape[0] != right.shape[0]:
        h = min(left.shape[0], right.shape[0])
        left, right = left[:h], right[:h]
    return np.concatenate([left, right], axis=1)


def write_outputs(args: argparse.Namespace, frames: list[np.ndarray]) -> None:
    out_prefix = Path(args.out_prefix)
    if out_prefix.parent and str(out_prefix.parent) not in ("", "."):
        out_prefix.parent.mkdir(parents=True, exist_ok=True)

    if not args.no_mp4:
        mp4_path = out_prefix.with_suffix(".mp4")
        imageio.mimsave(
            mp4_path, frames, fps=args.fps,
            codec="libx264", quality=8, macro_block_size=1,
        )
        print(f"[ok] wrote {mp4_path}  ({len(frames)} frames @ {args.fps} fps)")

    if not args.no_gif:
        gif_path = out_prefix.with_suffix(".gif")
        # GIFs get big fast; downscale 2x to keep them slide-friendly.
        small = [f[::2, ::2] for f in frames]
        imageio.mimsave(gif_path, small, fps=args.fps, loop=0)
        print(f"[ok] wrote {gif_path}  (downscaled 2x for GIF size)")
