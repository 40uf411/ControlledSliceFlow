"""generate_experiments.py with the backbone-aware ``load_model``, without editing it.

    python generate_baseline.py --gx-module backbone_study.gx_backbone --ckpt <any arm> ...

Every helper (noise, scalar_c, rollout, save_set, ...) is generate_experiments.py's own;
only ``load_model`` is replaced by backbone_study.gx_load_model.load_model, which builds
the network from the checkpoint's backbone.

The helper module is looked up as GX_BASE_MODULE if set, else generate_experiments, else
generate_experiments_base; in the current directory, the repo root, and generation/.
"""
from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
for _p in (Path.cwd(), _ROOT, _ROOT / "generation", Path.cwd() / "generation"):
    if str(_p) not in sys.path:
        sys.path.append(str(_p))

_names = [os.environ["GX_BASE_MODULE"]] if os.environ.get("GX_BASE_MODULE") else \
    ["generate_experiments", "generate_experiments_base"]
_gx = None
for _n in _names:
    try:
        _gx = importlib.import_module(_n)
        break
    except ModuleNotFoundError as e:
        if e.name != _n:          # the module exists but one of its imports is missing
            raise
if _gx is None:
    raise ModuleNotFoundError(
        f"none of {_names} found in {Path.cwd()}, {_ROOT} or generation/: copy generate_experiments.py "
        f"(from the project's generation/ folder) next to generate_baseline.py, or set GX_BASE_MODULE")

from backbone_study.gx_load_model import load_model  # noqa: E402,F401


def __getattr__(name):
    return getattr(_gx, name)
