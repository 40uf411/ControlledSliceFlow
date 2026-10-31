"""Small, dependency-light pieces of the training loop (imported by train.py and
tested on their own in backbone_study/test_backbones.py)."""
from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------
# DC anchor
# ---------------------------------------------------------------------
def dc_anchor_projection(out: torch.Tensor, c: torch.Tensor, pool: int = 4,
                         target_gain: float = 1.0) -> torch.Tensor:
    """Anchor that constrains only the part of the output that follows c.

    The legacy anchor, mean((out_dev - c_dev)^2), also penalises every
    variation of the output that c does not carry: the material's own
    block-to-block porosity texture (17x the c variance for 4^3 blocks of a
    porosity-0.6 field with 8-voxel chords) and its natural between-volume
    spread. Here the centred output is split as out_dev = beta * c_dev + r with
    r orthogonal to c_dev, and only the c-driven part is penalised:

        (beta - target_gain)^2 * mean(c_dev^2)

    which is the c component of the legacy loss (at target_gain = 1); the
    residual r costs nothing. Two terms, both in raw output units:
      between volumes: per-volume means, centred over the batch;
      within volumes:  pool^3 block means, centred per volume.
    A term whose c has no variation (c = 0, or a scalar c for the within term)
    is zero, so the "none" prior mode is never pushed towards a uniform output.

    out, c: [B, 1, D, H, W].
    """
    out = out.float()
    c = c.float()
    B = out.size(0)
    loss = out.new_zeros(())

    o_v = out.reshape(B, -1).mean(dim=1)
    c_v = c.reshape(B, -1).mean(dim=1)
    if B >= 2:
        oc, cc = o_v - o_v.mean(), c_v - c_v.mean()
        css = (cc * cc).sum()
        if float(css) > 1e-10:
            beta = (oc * cc).sum() / css
            loss = loss + (beta - target_gain) ** 2 * (cc * cc).mean()

    k = max(1, int(pool))
    po = F.avg_pool3d(out, kernel_size=k) if k > 1 else out
    pc = F.avg_pool3d(c, kernel_size=k) if k > 1 else c
    po = (po - po.mean(dim=(2, 3, 4), keepdim=True)).reshape(B, -1)
    pc = (pc - pc.mean(dim=(2, 3, 4), keepdim=True)).reshape(B, -1)
    msq = (pc * pc).mean(dim=1)
    valid = msq > 1e-8
    if bool(valid.any()):
        beta_w = (po * pc).sum(dim=1)[valid] / (pc * pc).sum(dim=1)[valid]
        loss = loss + ((beta_w - target_gain) ** 2 * msq[valid]).sum() / B
    return loss


def dc_anchor_legacy(out: torch.Tensor, c: torch.Tensor, pool: int, spatial: bool) -> torch.Tensor:
    """The anchor as trained before 30 Oct 2026 (kept to reproduce old runs)."""
    out = out.float()
    c = c.float()
    if spatial and pool > 1:
        po = F.avg_pool3d(out, kernel_size=pool)
        pc = F.avg_pool3d(c, kernel_size=pool)
        return ((po - po.mean()) - (pc - pc.mean())).pow(2).mean()
    B = out.size(0)
    pv = out.reshape(B, -1).mean(dim=1)
    cv = c.reshape(B, -1).mean(dim=1)
    return ((pv - pv.mean()) - (cv - cv.mean())).pow(2).mean()


# ---------------------------------------------------------------------
# ReFlow
# ---------------------------------------------------------------------
def assign_pairs(cost: np.ndarray, groups: Sequence | None = None) -> np.ndarray:
    """Minimum-total-cost one-to-one assignment. Returns perm with source i -> endpoint perm[i].

    groups (one label per pair, e.g. the prior mode the pair was drawn with):
    sources are only matched to endpoints of their own group, so an x0 with a
    spatial c pattern is never paired with an endpoint generated without it.
    """
    from scipy.optimize import linear_sum_assignment

    n = cost.shape[0]
    perm = np.arange(n, dtype=np.int64)
    if groups is None:
        r, c = linear_sum_assignment(cost)
        perm[r] = c
        return perm
    groups = np.asarray(groups)
    for g in np.unique(groups):
        idx = np.nonzero(groups == g)[0]
        if idx.size < 2:
            continue
        r, c = linear_sum_assignment(cost[np.ix_(idx, idx)])
        perm[idx[r]] = idx[c]
    return perm


def reflow_t_sample(bsz: int, device, t_eps: float, grid: torch.Tensor | None = None,
                    grid_frac: float = 0.0) -> torch.Tensor:
    """t for the ReFlow regression: uniform on (eps, 1 - eps); a fraction grid_frac
    is drawn instead from the times the few-step sampler actually queries."""
    t = torch.rand(bsz, device=device) * (1.0 - 2 * t_eps) + t_eps
    if grid is not None and grid_frac > 0.0 and grid.numel() > 0:
        use = torch.rand(bsz, device=device) < grid_frac
        pick = grid.to(device)[torch.randint(0, grid.numel(), (bsz,), device=device)]
        t = torch.where(use, pick, t)
    return t


def lr_schedule_epochs(args) -> int:
    """Length of the cosine LR schedule in epochs of optimizer steps. The schedules
    step only in adversarial epochs, so with the reflow cycle the default (0)
    is the number of adversarial epochs in the plan, not n_epochs."""
    e = int(getattr(args, "lr_schedule_epochs", 0) or 0)
    if e > 0:
        return e
    if getattr(args, "use_reflow_cycle", False):
        return int(args.num_cycles) * int(args.adv_epochs)
    return int(args.n_epochs)
