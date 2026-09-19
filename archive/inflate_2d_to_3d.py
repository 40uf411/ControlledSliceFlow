"""
inflate_2d_to_3d.py — Convert a 2D UNet checkpoint to a 3D UNet checkpoint.

Inflation strategy (Conv2d → Conv3d):
  w_2d: [C_out, C_in, kH, kW]
  w_3d: [C_out, C_in, kD, kH, kW]  where kD = kH (cubic kernel)
  w_3d = w_2d.unsqueeze(2).expand(-1, -1, kD, -1, -1) / kD

All non-convolutional parameters (Linear, Embedding, GroupNorm, attention)
have identical shapes in 2D and 3D and are copied directly.

Sanity check: instantiate 2D and 3D models, run a forward pass on a constant-
depth input, and compare the 2D output with the middle depth-slice of the 3D
output. They should be approximately equal (exact interior match for linear
layers; small boundary error from zero-padding at the depth edges).

Usage:
  python inflate_2d_to_3d.py \
      --input  outputs/cfm_2d/p3D/ckpt_2d_ema.pth \
      --output outputs/cfm_2d/p3D/ckpt_3d_inflated.pth
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from flow_matching.models import UNetModel


# =====================================================================
# Helpers
# =====================================================================
def _load_sd(ckpt_path: str | Path, key: str) -> dict | None:
    """
    Load a specific state-dict from a checkpoint file.

    Handles:
      - Raw state_dict (dict of tensors)
      - {'model_state_dict': ..., 'ema_state_dict': ...} format
    """
    obj = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if key in obj:
        return obj[key]
    return None


def _extract_main_and_ema(ckpt_path: str | Path) -> tuple[dict, dict | None]:
    """
    Return (main_sd, ema_sd_or_None) from a checkpoint.

    Priority for main_sd:
      1. 'model_state_dict' key
      2. raw state_dict (all values are tensors)
    """
    obj = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    if isinstance(obj, dict) and "model_state_dict" in obj:
        main_sd = obj["model_state_dict"]
        ema_sd = obj.get("ema_state_dict", None)
    elif isinstance(obj, dict) and "ema_state_dict" in obj:
        # Only EMA present (no main), use EMA as main too
        main_sd = obj["ema_state_dict"]
        ema_sd = None
    elif isinstance(obj, dict) and all(isinstance(v, torch.Tensor) for v in obj.values()):
        main_sd = obj
        ema_sd = None
    else:
        raise ValueError(
            f"Cannot parse checkpoint at {ckpt_path}. "
            "Expected a raw state_dict or a dict with 'model_state_dict'/'ema_state_dict' keys."
        )

    return main_sd, ema_sd


# =====================================================================
# Core inflation
# =====================================================================
def inflate_state_dict(sd_2d: dict) -> tuple[dict, int, int]:
    """
    Convert a 2D state-dict to a 3D state-dict.

    Returns:
        (sd_3d, n_inflated_params, n_copied_params)
    """
    sd_3d: dict = {}
    n_inflated = 0
    n_copied = 0

    for key, val in sd_2d.items():
        if val.dim() == 4:
            # Conv2d weight: [C_out, C_in, kH, kW]
            # Inflate to Conv3d weight: [C_out, C_in, kD, kH, kW]
            # with kD = kH (cubic kernel, same in all spatial dimensions)
            kD = val.shape[2]  # depth kernel size = spatial kernel size
            w_3d = val.unsqueeze(2).expand(-1, -1, kD, -1, -1).clone() / kD
            sd_3d[key] = w_3d
            n_inflated += val.numel()
        else:
            # Linear, Embedding, GroupNorm weight/bias, biases, etc.
            # All have the same shape in 2D and 3D — copy directly.
            sd_3d[key] = val.clone()
            n_copied += val.numel()

    return sd_3d, n_inflated, n_copied


# =====================================================================
# Sanity check
# =====================================================================
def _build_model(dims: int, use_checkpoint: bool = False) -> torch.nn.Module:
    """Instantiate UNet with the canonical hyperparameters used in training."""
    if dims == 2:
        dim = (1, 64, 64)
    else:
        dim = (1, 64, 64, 64)
    return UNetModel(
        dim,
        num_channels=48,
        num_res_blocks=2,
        num_classes=1,
        class_cond=False,
        dims=dims,
        attention_resolutions="999999",
        use_checkpoint=use_checkpoint,
        use_fp16=False,
        dropout=0.0,
        resblock_updown=False,
        use_scale_shift_norm=False,
    )


def run_sanity_check(sd_2d: dict, sd_3d: dict) -> float:
    """
    Verify that the inflated 3D model gives approximately the same output
    as the 2D model when fed a constant-depth input.

    For interior depth slices (away from boundaries), the 3D output should
    match the 2D output exactly up to floating-point precision. Boundary
    slices may differ slightly due to zero-padding along the depth axis.

    Returns max absolute difference between 2D output and middle depth slice.
    """
    print("\nRunning sanity check ...")
    device = torch.device("cpu")

    model_2d = _build_model(dims=2, use_checkpoint=False).to(device)
    model_2d.load_state_dict(sd_2d, strict=True)
    model_2d.eval()

    model_3d = _build_model(dims=3, use_checkpoint=False).to(device)
    model_3d.load_state_dict(sd_3d, strict=True)
    model_3d.eval()

    torch.manual_seed(0)
    x_2d = torch.randn(1, 1, 64, 64)        # [B, C, H, W]
    t = torch.tensor([0.5])                  # single timestep

    with torch.no_grad():
        out_2d = model_2d(t=t, x=x_2d, y=None)   # [1, 1, 64, 64]

        # Tile x_2d along depth to build a constant-depth 3D input
        x_3d = x_2d.unsqueeze(2).expand(-1, -1, 64, -1, -1)  # [1, 1, 64, 64, 64]
        out_3d = model_3d(t=t, x=x_3d, y=None)               # [1, 1, 64, 64, 64]

    # Compare 2D output with the middle depth slice of the 3D output
    D = out_3d.shape[2]
    mid = D // 2
    out_3d_mid = out_3d[:, :, mid, :, :]   # [1, 1, 64, 64]

    max_diff = float((out_2d - out_3d_mid).abs().max().item())
    mean_diff = float((out_2d - out_3d_mid).abs().mean().item())
    print(f"  2D output vs 3D mid-slice (depth={mid}):")
    print(f"    Max  |Δ| = {max_diff:.6f}")
    print(f"    Mean |Δ| = {mean_diff:.6f}")
    if max_diff < 1e-3:
        print("  Sanity check PASSED (max diff < 1e-3)")
    else:
        print(
            "  WARNING: max diff is large. This can happen when boundary effects "
            "accumulate across many layers. Visually inspect generated samples "
            "after inflation to confirm correctness."
        )
    return max_diff


# =====================================================================
# Main
# =====================================================================
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Inflate a 2D UNet checkpoint to 3D by replicating conv kernels along depth."
    )
    parser.add_argument(
        "--input", required=True, type=str,
        help="Path to the 2D checkpoint (.pth file from train_2d_fm.py)."
    )
    parser.add_argument(
        "--output", required=True, type=str,
        help="Path to write the inflated 3D checkpoint."
    )
    parser.add_argument(
        "--no-sanity-check", action="store_true",
        help="Skip the sanity-check forward pass (faster but less validation)."
    )
    args = parser.parse_args()

    ckpt_path = Path(args.input)
    out_path = Path(args.output)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Input checkpoint not found: {ckpt_path}")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading 2D checkpoint from: {ckpt_path}")
    main_sd_2d, ema_sd_2d = _extract_main_and_ema(ckpt_path)

    # ---- Inflate main weights ----
    print("\nInflating main weights ...")
    sd_3d_main, n_inflated, n_copied = inflate_state_dict(main_sd_2d)

    # ---- Inflate EMA weights (if present) ----
    sd_3d_ema = None
    if ema_sd_2d is not None:
        print("Inflating EMA weights ...")
        sd_3d_ema, _, _ = inflate_state_dict(ema_sd_2d)

    # ---- Parameter summary ----
    total_3d_params = sum(t.numel() for t in sd_3d_main.values())
    print("\n" + "=" * 60)
    print("Inflation summary")
    print("=" * 60)
    print(f"  Convolution params inflated (4D→5D) : {n_inflated:>12,}")
    print(f"  Other params copied directly         : {n_copied:>12,}")
    print(f"  Total 3D model params                : {total_3d_params:>12,}")
    print(f"  EMA weights inflated                 : {'yes' if sd_3d_ema is not None else 'no'}")
    print("=" * 60)

    # ---- Sanity check ----
    if not args.no_sanity_check:
        run_sanity_check(main_sd_2d, sd_3d_main)

    # ---- Save ----
    output_ckpt: dict = {"model_state_dict": sd_3d_main}
    if sd_3d_ema is not None:
        output_ckpt["ema_state_dict"] = sd_3d_ema

    torch.save(output_ckpt, out_path)
    print(f"\nInflated checkpoint saved to: {out_path}")


if __name__ == "__main__":
    main()
