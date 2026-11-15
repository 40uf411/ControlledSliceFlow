"""generate_experiments.py with the backbone-aware ``load_model``, without editing it.

    python generate_baseline.py --gx-module backbone_study.gx_backbone --ckpt <any arm> ...

Every helper (noise, scalar_c, rollout, save_set, ...) is generate_experiments.py's own;
only ``load_model`` is replaced by backbone_study.gx_load_model.load_model, which builds
the network from the checkpoint's backbone. Set GX_BASE_MODULE to use another helper
module (e.g. generate_experiments_base).
"""
from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
_gx = importlib.import_module(os.environ.get("GX_BASE_MODULE", "generate_experiments"))

from backbone_study.gx_load_model import load_model  # noqa: E402,F401


def __getattr__(name):
    return getattr(_gx, name)
