# =====================================================================
# cfields_sample_export.py
#
# Minimal spatial-conditioning sampler for thesis visualisation.
#
# No Matplotlib. No 3D rendering.
#
# For each selected prescribed C(r) field:
#   x0(r) = eps(r) + C(r)
#   -> run the model
#   -> save generated data as:
#        * one batch .npy
#        * one .npy per generated volume
#        * one ParaView-readable legacy .vtk per generated volume
#   -> also save C(r) as .npy and .vtk
#
# The VTK file stores:
#   1) "generator_output" : continuous float volume
#   2) "phase_label"      : optional integer segmentation
#
# ParaView:
#   - Open the .vtk file.
#   - Colour by "generator_output" for the raw field, or "phase_label"
#     for categorical phases.
#   - Use "Threshold", "Contour", "Clip", or "Slice" filters as desired.
#
# Array convention:
#   numpy volume shape = (D,H,W) = (z,y,x)
#   VTK dimensions      = (W,H,D) = (x,y,z)
#
# =====================================================================

from __future__ import annotations

import os
import importlib
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch


# =====================================================================
# CONFIG
# =====================================================================

# ----- model -----
CKPT_PATH = "outputs/cfm/final_mp-illite/ckpt_epoch_0020.pth"
TRAIN_MODULE = os.environ.get("SAMPLER_TRAIN_MODULE", "train")

VOLUME_SIZE = 64
IN_CHANNELS = 1
UNET_NUM_CHANNELS = 48
UNET_NUM_RES_BLOCKS = 2

SAMPLER_ODE_METHOD = "midpoint"
SAMPLER_ODE_STEPS = 64
OVERRIDE_SAMPLER_FROM_CONFIG = False

# ----- templates -----
C_FIELDS_DIR = "c_fields"

# Names WITHOUT c_ prefix and .npy suffix.
# Set to None to process all c_*.npy files.
SELECT_TEMPLATES = [
    "ramp_x",
    "half_split_x",
    "plane_band_xy_pos",
    "center_blob_pos",
    "tube_x_pos",
    "random_smooth",
]

# ----- sampling -----
OUTPUT_DIR = "conditioned_exports"
N_PER_TEMPLATE = 4
BATCH_SIZE = 4
USE_AMP = True
SEED = 1234

# Optional explicit device. Examples:
#   None       -> cuda if available, otherwise cpu
#   "cuda:0"
#   "cuda:1"
DEVICE = None

# ----- ParaView export -----
SAVE_INDIVIDUAL_NPY = True
SAVE_VTK = True
SAVE_CFIELD_VTK = True

# Add an integer phase-label array to every VTK file.
SAVE_PHASE_LABEL = True

# "multiphase_scalar" for Chapter-5 multiphase compacted illite
# "binary"            for carbonate / other binary materials
PHASE_MODE = "multiphase_scalar"

# IMPORTANT: set these to the exact thresholds used in your analysis.
MULTIPHASE_THRESHOLDS = (-0.5, 0.5)
BINARY_THRESHOLD = 0.0

# Labels written to the VTK file:
# multiphase: pore=0, clay=1, mineral=2
# binary:     pore=0, solid=1


# =====================================================================
# MODEL
# =====================================================================

T = importlib.import_module(TRAIN_MODULE)
UNetModel = T.UNetModel
rollout_ode_midpoint = T.rollout_ode_midpoint


def _extract_state_dict(obj):
    if isinstance(obj, dict) and (
        "ema_state_dict" in obj
        or "model_state_dict" in obj
        or "state_dict" in obj
    ):
        saved_args = obj.get("args")
        saved_shape = obj.get("input_shape")

        if obj.get("ema_state_dict") is not None:
            return obj["ema_state_dict"], "EMA", saved_shape, saved_args

        if obj.get("model_state_dict") is not None:
            return obj["model_state_dict"], "model", saved_shape, saved_args

        return obj["state_dict"], "state_dict", saved_shape, saved_args

    return obj, "bare", None, None


def build_model():
    if DEVICE is not None:
        device = torch.device(DEVICE)
    else:
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    obj = torch.load(CKPT_PATH, map_location="cpu")
    state_dict, tag, saved_shape, saved_args = _extract_state_dict(obj)

    input_shape = (
        tuple(saved_shape)
        if saved_shape is not None
        else (
            IN_CHANNELS,
            VOLUME_SIZE,
            VOLUME_SIZE,
            VOLUME_SIZE,
        )
    )

    method = SAMPLER_ODE_METHOD
    steps = SAMPLER_ODE_STEPS
    nch = UNET_NUM_CHANNELS
    nrb = UNET_NUM_RES_BLOCKS

    if saved_args is not None:
        if not OVERRIDE_SAMPLER_FROM_CONFIG:
            method = saved_args.get(
                "sampler_ode_method", method
            )
            steps = int(
                saved_args.get(
                    "sampler_ode_steps", steps
                )
            )

        nch = int(
            saved_args.get(
                "unet_num_channels", nch
            )
        )
        nrb = int(
            saved_args.get(
                "unet_num_res_blocks", nrb
            )
        )

    sampler_args = SimpleNamespace(
        sampler_ode_method=method,
        sampler_ode_steps=steps,
    )

    flow = UNetModel(
        input_shape,
        num_channels=nch,
        num_res_blocks=nrb,
        num_classes=1,
        class_cond=False,
        dims=3,
        attention_resolutions="999999",
        use_checkpoint=False,
        use_fp16=False,
        dropout=0.0,
    ).to(device)

    flow.load_state_dict(
        state_dict,
        strict=True,
    )
    flow.eval()

    print(
        f"Loaded [{tag}] {Path(CKPT_PATH).name}"
    )
    print(
        f"shape={input_shape}, "
        f"sampler={method}-{steps}, "
        f"device={device}"
    )

    return (
        flow,
        sampler_args,
        input_shape,
        device,
    )


@torch.no_grad()
def rollout(
    flow,
    sampler_args,
    x0,
    device,
):
    amp = (
        torch.autocast(
            device_type="cuda",
            dtype=torch.bfloat16,
        )
        if (
            USE_AMP
            and device.type == "cuda"
        )
        else nullcontext()
    )

    with amp:
        x = rollout_ode_midpoint(
            sampler_args,
            flow,
            x0,
        )

    return x.float().cpu()


@torch.no_grad()
def sample_cfield(
    flow,
    sampler_args,
    input_shape,
    device,
    c_field,
    n,
    seed,
):
    """
    Sample with the actual prescribed field:
        x0 = eps + C(r)
    """
    c = torch.from_numpy(
        c_field
    ).to(
        device,
        dtype=torch.float32,
    )

    if tuple(c.shape) != tuple(input_shape):
        raise ValueError(
            f"C(r) shape {tuple(c.shape)} "
            f"does not match model input "
            f"{tuple(input_shape)}"
        )

    output = torch.empty(
        (n, *input_shape),
        dtype=torch.float32,
    )

    generator = torch.Generator(
        device=device
    ).manual_seed(seed)

    i = 0
    batch_size = BATCH_SIZE

    while i < n:
        b = min(
            batch_size,
            n - i,
        )

        eps = torch.randn(
            (b, *input_shape),
            generator=generator,
            device=device,
        )

        x0 = eps + c.unsqueeze(0)

        try:
            output[i:i + b] = rollout(
                flow,
                sampler_args,
                x0,
                device,
            )

            i += b

            if device.type == "cuda":
                torch.cuda.empty_cache()

        except RuntimeError as exc:
            if (
                "out of memory"
                in str(exc).lower()
                and device.type == "cuda"
                and batch_size > 1
            ):
                torch.cuda.empty_cache()
                batch_size = max(
                    1,
                    batch_size // 2,
                )
                print(
                    f"OOM -> batch size "
                    f"{batch_size}"
                )
                continue

            raise

    return output


# =====================================================================
# PHASE LABELS
# =====================================================================

def make_phase_labels(volume):
    """
    Return int32 phase labels for ParaView.

    multiphase_scalar:
        0 = pore
        1 = clay
        2 = mineral

    binary:
        0 = pore
        1 = solid
    """
    v = np.asarray(volume)

    if PHASE_MODE == "multiphase_scalar":
        lo, hi = MULTIPHASE_THRESHOLDS

        labels = np.empty(
            v.shape,
            dtype=np.int32,
        )

        labels[v < lo] = 0
        labels[
            (v >= lo)
            & (v < hi)
        ] = 1
        labels[v >= hi] = 2

        return labels

    if PHASE_MODE == "binary":
        labels = np.empty(
            v.shape,
            dtype=np.int32,
        )

        labels[
            v < BINARY_THRESHOLD
        ] = 0
        labels[
            v >= BINARY_THRESHOLD
        ] = 1

        return labels

    raise ValueError(
        "PHASE_MODE must be "
        "'multiphase_scalar' or 'binary'."
    )


# =====================================================================
# LEGACY VTK WRITER
# =====================================================================

def _write_be_array(
    file_handle,
    array,
    dtype,
):
    """
    Write a numpy array as big-endian binary,
    required by legacy VTK binary format.
    """
    arr = np.asarray(
        array,
        dtype=dtype,
    )

    arr = np.ascontiguousarray(
        arr
    )

    file_handle.write(
        arr.tobytes(order="C")
    )
    file_handle.write(b"\n")


def write_vtk_volume(
    path,
    continuous,
    phase_labels=None,
    continuous_name="generator_output",
):
    """
    Write a legacy VTK STRUCTURED_POINTS volume.

    Input numpy shape:
        (D,H,W) = (z,y,x)

    VTK point ordering for DIMENSIONS W H D uses x fastest,
    then y, then z. Numpy C-order flattening of (z,y,x)
    already has exactly this ordering.
    """
    volume = np.asarray(
        continuous,
        dtype=np.float32,
    )

    if volume.ndim != 3:
        raise ValueError(
            f"Expected 3D array, "
            f"got shape {volume.shape}"
        )

    D, H, W = volume.shape
    n_points = D * H * W

    path = Path(path)
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with open(path, "wb") as f:
        header = (
            "# vtk DataFile Version 3.0\n"
            "ControlledSliceFlow generated volume\n"
            "BINARY\n"
            "DATASET STRUCTURED_POINTS\n"
            f"DIMENSIONS {W} {H} {D}\n"
            "ORIGIN 0 0 0\n"
            "SPACING 1 1 1\n"
            f"POINT_DATA {n_points}\n"
            f"SCALARS {continuous_name} float 1\n"
            "LOOKUP_TABLE default\n"
        )

        f.write(
            header.encode("ascii")
        )

        # Legacy VTK binary scalars must be big-endian.
        _write_be_array(
            f,
            volume,
            dtype=">f4",
        )

        if phase_labels is not None:
            labels = np.asarray(
                phase_labels,
                dtype=np.int32,
            )

            if labels.shape != volume.shape:
                raise ValueError(
                    "phase_labels shape does "
                    "not match volume."
                )

            f.write(
                (
                    "SCALARS phase_label int 1\n"
                    "LOOKUP_TABLE default\n"
                ).encode("ascii")
            )

            _write_be_array(
                f,
                labels,
                dtype=">i4",
            )


# =====================================================================
# TEMPLATE LOADING
# =====================================================================

def load_templates():
    directory = Path(
        C_FIELDS_DIR
    )

    if SELECT_TEMPLATES is None:
        paths = sorted(
            directory.glob(
                "c_*.npy"
            )
        )
    else:
        paths = [
            directory
            / f"c_{name}.npy"
            for name
            in SELECT_TEMPLATES
        ]

    loaded = {}

    for path in paths:
        if not path.exists():
            print(
                f"WARNING missing: {path}"
            )
            continue

        name = path.stem
        if name.startswith("c_"):
            name = name[2:]

        c = np.load(
            path
        ).astype(
            np.float32
        )

        if c.ndim == 3:
            c = c[None]

        loaded[name] = c

    if not loaded:
        raise FileNotFoundError(
            f"No c-fields found in "
            f"{directory.resolve()}"
        )

    return loaded


# =====================================================================
# MAIN
# =====================================================================

def main():
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    output_root = Path(
        OUTPUT_DIR
    )

    output_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    flow, sampler_args, input_shape, device = build_model()
    templates = load_templates()

    print(
        f"\nSampling "
        f"{len(templates)} templates"
    )

    for template_index, (
        name,
        c_field,
    ) in enumerate(
        templates.items()
    ):
        print(
            f"\n[{template_index + 1}/"
            f"{len(templates)}] "
            f"{name}"
        )

        if (
            tuple(c_field.shape)
            != tuple(input_shape)
        ):
            print(
                "  SKIP: "
                f"C(r) shape "
                f"{c_field.shape} "
                f"!= {input_shape}"
            )
            continue

        template_dir = (
            output_root
            / name
        )

        template_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        # Preserve exact C(r) used for this export.
        np.save(
            template_dir
            / f"{name}_C.npy",
            c_field,
        )

        if (
            SAVE_VTK
            and SAVE_CFIELD_VTK
        ):
            write_vtk_volume(
                template_dir
                / f"{name}_C.vtk",
                c_field[0],
                phase_labels=None,
                continuous_name="C_field",
            )

        template_seed = (
            SEED
            + 1009 * template_index
        )

        volumes = sample_cfield(
            flow,
            sampler_args,
            input_shape,
            device,
            c_field,
            N_PER_TEMPLATE,
            template_seed,
        )

        volumes_np = (
            volumes.numpy()
        )

        # Whole batch:
        # shape = (N,1,D,H,W)
        np.save(
            template_dir
            / f"{name}_volumes.npy",
            volumes_np,
        )

        for sample_index in range(
            N_PER_TEMPLATE
        ):
            volume = (
                volumes_np[
                    sample_index,
                    0,
                ]
            )

            stem = (
                f"{name}"
                f"_sample"
                f"{sample_index:02d}"
            )

            if SAVE_INDIVIDUAL_NPY:
                np.save(
                    template_dir
                    / f"{stem}.npy",
                    volume,
                )

            labels = None

            if SAVE_PHASE_LABEL:
                labels = (
                    make_phase_labels(
                        volume
                    )
                )

                np.save(
                    template_dir
                    / f"{stem}"
                    f"_phase_label.npy",
                    labels,
                )

            if SAVE_VTK:
                write_vtk_volume(
                    template_dir
                    / f"{stem}.vtk",
                    volume,
                    phase_labels=labels,
                )

        print(
            f"  saved {N_PER_TEMPLATE} "
            f"volumes to "
            f"{template_dir}"
        )

    print(
        "\nDone."
    )
    print(
        f"Exports: "
        f"{output_root.resolve()}"
    )

    if SAVE_VTK:
        print(
            "\nParaView:"
        )
        print(
            "  Open any *_sampleXX.vtk."
        )
        print(
            '  Use "generator_output" '
            "for the continuous field."
        )
        if SAVE_PHASE_LABEL:
            print(
                '  Use "phase_label" '
                "for segmented phases."
            )
            if (
                PHASE_MODE
                == "multiphase_scalar"
            ):
                print(
                    "    0=pore, "
                    "1=clay, "
                    "2=mineral"
                )
            else:
                print(
                    "    0=pore, "
                    "1=solid"
                )
        print(
            "  The matching prescribed "
            "field is *_C.vtk."
        )


if __name__ == "__main__":
    main()
