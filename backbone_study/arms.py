"""The arms of the backbone study, defined once.

``train_args`` are ScriptArguments fields (train.py); everything else in the
training command stays as in the base run, so the arms differ only here.

    python backbone_study/arms.py            # parameter count, ratio to A, whole-volume layers, train flags
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flow_matching.models.backbones import backbone_config_from_args  # noqa: E402

# Training schedule shared by every arm, A included: 100 epochs straight in train.py,
# 5 cycles of 10 adversarial + 10 reflow epochs, no separate reflow.py step.
# train_command.py applies these on top of the base run's saved settings.
PROTOCOL: dict = {
    "use_reflow_cycle": True, "num_cycles": 5, "adv_epochs": 10, "reflow_epochs": 10,
    # Training fixes of 30 Oct 2026, set explicitly so the base run's saved settings
    # cannot put the old behaviour back (see the header of train.py):
    "lr_schedule_epochs": 0,                 # cosine over the 50 adversarial epochs
    "gan_loss": "nonsat",                    # as every earlier run; "rpgan" = what the paper describes
    "r_lazy_scale": True,                    # R1/R2 scaled by r1_every (gammas converted by train_command)
    "dc_anchor_mode": "projection",          # anchor constrains only the c-driven part of the output
    "eval_every": 5,
    "reflow_teacher": "unroll",              # buffer endpoints from the training integrator (8 calls)
    "reflow_buffer_size": 1024,
    "reflow_gen_batch": 16, "reflow_gen_amp": True,
    "reflow_reassign_pairs": True, "reflow_reassign_within_mode": True,
    "reflow_ema_decay": 0.99, "reflow_init_from_ema": True,
    "reflow_warmup_steps": 50, "reflow_t_grid_frac": 0.5,
}

ARMS: dict[str, dict] = {
    "A_unet_base": {
        "label": "A base U-Net",
        "train_args": {"backbone": "unet_base"},
        "note": "retrained with the 100-epoch protocol (the old E100 was E90 + a separate reflow.py run)",
    },
    "B_unet_local": {
        "label": "B modified base",
        "train_args": {"backbone": "unet_local", "bb_norm": "layer", "bb_bottleneck_attn": False,
                       "bb_padding_mode": "zeros"},
        "note": "per-voxel LayerNorm over channels, no bottleneck attention, zero padding as A",
    },
    "B_unet_local_pad": {
        "label": "B modified base + replicate padding",
        "train_args": {"backbone": "unet_local", "bb_norm": "layer", "bb_bottleneck_attn": False,
                       "bb_padding_mode": "replicate"},
        "note": "optional run: isolates the padding's effect on the face depletion",
    },
    "C_convnext_v2": {
        "label": "C ConvNeXt V2 U-Net",
        "train_args": {"backbone": "convnext_v2", "cnx_width": 48, "cnx_channel_mult": "1,2,4,8",
                       "cnx_depths": "3,3,9,3", "cnx_dec_depths": "", "cnx_mid_depth": 2,
                       "cnx_kernel_size": 7, "cnx_mlp_ratio": 4, "cnx_grn": True,
                       "cnx_dw_impl": "fft", "cnx_channels_last": False, "bb_padding_mode": "zeros"},
        "note": "7^3 depthwise (computed by FFT, same maths), per-voxel LayerNorm + time scale/shift, "
                "4x MLP with GRN (as published)",
    },
}


def arm_kwargs(name: str, use_checkpoint: bool = False) -> dict:
    cfg = backbone_config_from_args(ARMS[name]["train_args"], use_checkpoint=use_checkpoint)
    return cfg


def train_flags(name: str) -> str:
    out = []
    for k, v in ARMS[name]["train_args"].items():
        if isinstance(v, bool):
            v = str(v)
        out.append(f"--{k} {v}" if v != "" else f'--{k} ""')
    return " ".join(out)


if __name__ == "__main__":
    import torch  # noqa: F401
    from flow_matching.models.backbones import build_flow, describe_global_ops

    shape = (1, 64, 64, 64)
    base = None
    print(f"{'arm':20s} {'params (M)':>10s} {'/ A':>6s}  whole-volume layers")
    for name in ARMS:
        cfg = arm_kwargs(name)
        bb = cfg.pop("backbone")
        m = build_flow(shape, bb, **cfg)
        n = sum(p.numel() for p in m.parameters())
        base = base or n
        print(f"{name:20s} {n / 1e6:10.3f} {n / base:6.3f}  {describe_global_ops(m)}")
    print()
    for name in ARMS:
        print(f"{name}: {train_flags(name)}")
