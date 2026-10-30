"""Glue for the toolkit's cost benchmark (analysis_toolkit/scripts/cost_benchmark.py).

The toolkit's default call is ``model(x, t)``; every backbone here is called
``model(t=t, x=x, y=None)``, as in train.py. Without ``--forward`` the
benchmark passes the volume as t and errors, so always pass:

    --forward backbone_study.forward:forward_tx

Factories (``--factory``), run from the repo root. The per-arm ones take no
kwargs, so no JSON has to pass through the shell:
    backbone_study.forward:arm_A / arm_B / arm_B_pad / arm_C   the arms of arms.py, untrained

    backbone_study.forward:make_model       untrained, from builder kwargs
        --kwargs '{"backbone": "convnext_v2", "input_shape": [1, 64, 64, 64], "width": 48}'
    backbone_study.forward:from_checkpoint  trained weights, architecture read from the checkpoint
        --kwargs '{"path": "runs/convnext/ckpt_epoch_0060.pth"}'

Cost does not depend on the weights, so make_model is enough for the cost
table (and allows an untrained DiT to be costed later without training it).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flow_matching.models.backbones import build_flow, load_flow_from_checkpoint  # noqa: E402


def forward_tx(model, x, t):
    return model(t=t, x=x, y=None)


def make_model(backbone: str = "unet_base", input_shape=(1, 64, 64, 64), **kwargs):
    kwargs.setdefault("use_checkpoint", False)
    return build_flow(tuple(input_shape), backbone, **kwargs)


def from_checkpoint(path: str, input_shape=None, prefer_ema: bool = True):
    model, _ = load_flow_from_checkpoint(path, device="cpu", input_shape=input_shape, prefer_ema=prefer_ema)
    return model


def _arm(name: str, input_shape=(1, 64, 64, 64)):
    from backbone_study.arms import arm_kwargs
    kw = arm_kwargs(name, use_checkpoint=False)
    return build_flow(tuple(input_shape), kw.pop("backbone"), **kw)


def arm_A():
    return _arm("A_unet_base")


def arm_B():
    return _arm("B_unet_local")


def arm_B_pad():
    return _arm("B_unet_local_pad")


def arm_C():
    return _arm("C_convnext_v2")
