"""Drop-in ``load_model`` for generation/generate_experiments.py (and so generate_baseline.py).

The original builds the base U-Net from ``unet_num_channels`` / ``unet_num_res_blocks``
only, so a unet_local or convnext_v2 checkpoint would fail to load. In
generate_experiments.py (or your generate_experiments_base.py), replace the whole
``def load_model(T, ckpt, device): ...`` function with:

    from backbone_study.gx_load_model import load_model

Same signature, same return value (flow, input_shape, info); ``T`` is no longer
needed but is accepted. The info dict keeps the keys the generation scripts read
(weights, input_shape, unet_num_channels, unet_num_res_blocks, ckpt_sigma_dc) and
adds the backbone and its settings, so every set's meta/run.json records them.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flow_matching.models.backbones import load_flow_from_checkpoint  # noqa: E402


def load_model(T, ckpt, device):
    flow, info = load_flow_from_checkpoint(ckpt, device=device)
    return flow, tuple(info["input_shape"]), info
