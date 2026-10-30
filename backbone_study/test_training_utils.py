"""CPU checks for flow_matching/training_utils.py (the anchor, reassignment, reflow t, LR length).

    python -m pytest backbone_study/test_training_utils.py -q
    (or: python backbone_study/test_training_utils.py)
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from flow_matching.training_utils import (  # noqa: E402
    assign_pairs, dc_anchor_legacy, dc_anchor_projection, lr_schedule_epochs, reflow_t_sample,
)


def _smooth(shape, sigma_vox, seed):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(shape, generator=g)
    k = int(3 * sigma_vox) * 2 + 1
    w = torch.exp(-(torch.arange(k) - k // 2).float() ** 2 / (2 * sigma_vox ** 2)); w /= w.sum()
    for ax in (2, 3, 4):
        sh = [1, 1, 1, 1, 1]; sh[ax] = k
        x = F.conv3d(x, w.view(sh), padding="same")
    return x


def _texture(B=4, S=32, seed=0):
    """+-1 field with ~8-voxel chords, independent of any c."""
    t = _smooth((B, 1, S, S, S), 1.5, seed)
    return torch.where(t < t.flatten(1).quantile(0.6, dim=1).view(-1, 1, 1, 1, 1), -1.0, 1.0)


def _spatial_c(B=4, S=32, seed=1, sd=0.14):
    c = _smooth((B, 1, S, S, S), 6.0, seed)
    return c / c.flatten(1).std(dim=1).view(-1, 1, 1, 1, 1) * sd


def test_projection_ignores_texture_and_none_mode():
    tex = _texture()
    zeros = torch.zeros_like(tex)
    assert float(dc_anchor_projection(tex, zeros, pool=4)) == 0.0          # "none" batch: no constraint
    assert float(dc_anchor_legacy(tex, zeros, 4, True)) > 0.1               # legacy flattened texture
    c = _spatial_c()
    perfect = c + tex                                                        # follows c with gain 1, plus texture
    lp, ll = float(dc_anchor_projection(perfect, c, pool=4)), float(dc_anchor_legacy(perfect, c, 4, True))
    assert ll > 50 * max(lp, 1e-6), (lp, ll)                                 # legacy is mostly texture


def test_projection_penalises_wrong_gain():
    c = _spatial_c()
    assert float(dc_anchor_projection(c, c, pool=4)) < 1e-10
    half = float(dc_anchor_projection(0.5 * c, c, pool=4))
    cv = c.flatten(1).mean(dim=1)
    expect = 0.25 * (float(F.avg_pool3d(c - c.mean(dim=(2, 3, 4), keepdim=True), 4).pow(2).mean())
                     + float((cv - cv.mean()).pow(2).mean()))      # within + between volumes
    assert abs(half - expect) / expect < 0.05, (half, expect)
    # scalar c: only the between-volume term
    cs = torch.tensor([-0.2, -0.1, 0.1, 0.2]).view(-1, 1, 1, 1, 1).expand(4, 1, 16, 16, 16)
    assert float(dc_anchor_projection(cs, cs, pool=4)) < 1e-10
    assert float(dc_anchor_projection(0.5 * cs, cs, pool=4)) > 0


def test_projection_gradient_flows():
    c = _spatial_c(B=2, S=16)
    out = (0.3 * c).clone().requires_grad_(True)
    dc_anchor_projection(out, c, pool=4).backward()
    assert out.grad is not None and float(out.grad.abs().sum()) > 0


def test_assign_pairs_within_groups():
    rng = np.random.default_rng(0)
    cost = rng.random((12, 12))
    groups = np.array(["none"] * 4 + ["scalar"] * 4 + ["spatial"] * 4)
    perm = assign_pairs(cost, groups)
    assert sorted(perm.tolist()) == list(range(12))
    assert (groups[perm] == groups).all()
    free = assign_pairs(cost)
    assert cost[np.arange(12), free].sum() <= cost[np.arange(12), perm].sum() + 1e-12
    diag = np.ones((5, 5)) - np.eye(5)
    assert (assign_pairs(diag) == np.arange(5)).all()


def test_reflow_t_and_lr_length():
    grid = torch.arange(8, dtype=torch.float32) * 0.125
    t = reflow_t_sample(1000, "cpu", 1e-4, grid, grid_frac=1.0)
    assert set(torch.unique(t).tolist()) <= set(grid.tolist())
    t = reflow_t_sample(1000, "cpu", 1e-4, grid, grid_frac=0.0)
    assert float(t.min()) >= 1e-4 and float(t.max()) <= 1 - 1e-4
    a = SimpleNamespace(use_reflow_cycle=True, num_cycles=5, adv_epochs=10, n_epochs=90, lr_schedule_epochs=0)
    assert lr_schedule_epochs(a) == 50
    a.lr_schedule_epochs = 90
    assert lr_schedule_epochs(a) == 90
    a.use_reflow_cycle, a.lr_schedule_epochs = False, 0
    assert lr_schedule_epochs(a) == 90


if __name__ == "__main__":
    fails = 0
    for k, f in list(globals().items()):
        if k.startswith("test_") and callable(f):
            try:
                f(); print(f"ok    {k}")
            except Exception as e:  # noqa: BLE001
                fails += 1; print(f"FAIL  {k}: {type(e).__name__}: {e}")
    sys.exit(1 if fails else 0)
