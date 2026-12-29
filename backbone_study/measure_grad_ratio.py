#!/usr/bin/env python
"""Measure ||grad_dc_anchor|| / ||grad_adv|| (total and on the DC subspace) over
N adversarial steps starting from a full training checkpoint (e.g. ckpt_epoch_0060.pth).

Does NOT write any checkpoint or modify disk state (unless --out JSON is given).
Restores flow, disc, optimizer_G, optimizer_D, and saved args from the checkpoint
and runs live in-memory adversarial steps (or stationary weights with --freeze).

Metrics reported per prior mode (scalar, spatial, all conditioned):
  - total L2 gradient norms on z_terminal_vol: ||g_anc||_2, ||g_adv||_2, ratio
  - global DC subspace (volume-mean) projection norms: ||P_global(g_anc)||_2,
    ||P_global(g_adv)||_2, ratio, and cosine similarity cos(P_global(g_anc), P_global(g_adv))
  - local spatial-DC subspace (4^3-pooled, c-aligned) norms & cosine for spatial batches
  - calibrated lambda_dc_anchor estimates to reach target DC ratios (0.25, 0.5, 1.0)

Usage (workstation, CANNOT run next to training on a 40 GB MIG slice at batch 6):
    python backbone_study/measure_grad_ratio.py \
        --ckpt outputs_bb/unet_local/cfm/p3D/ckpt_epoch_0060.pth \
        --steps 50 --out runs/grad_ratio_B_e60.json

CPU / dry-run check without real data:
    python backbone_study/measure_grad_ratio.py --synthetic --steps 6 --batch-size 2 --volume-size 16
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from flow_matching.discriminator import (  # noqa: E402
    ConditionalDiscriminator2D,
    discriminator_loss_nonsat,
    discriminator_loss_relativistic,
    extract_oriented_slices,
    generator_loss_nonsat,
    generator_loss_relativistic,
    r1_regularization,
)
from flow_matching.models.backbones import build_flow_from_args  # noqa: E402
from flow_matching.training_utils import dc_anchor_legacy, dc_anchor_projection  # noqa: E402


def set_seed(seed: int):
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _gaussian_blur_3d(x: torch.Tensor, sigma: float) -> torch.Tensor:
    if sigma <= 0:
        return x
    radius = max(1, int(round(3.0 * sigma)))
    coords = torch.arange(-radius, radius + 1, device=x.device, dtype=torch.float32)
    k1d = torch.exp(-(coords ** 2) / (2 * sigma * sigma))
    k1d = k1d / k1d.sum()
    out = x
    for axis in (2, 3, 4):
        shape = [1, 1, 1, 1, 1]
        shape[axis] = k1d.numel()
        pad = [0, 0, 0, 0, 0, 0]
        pad[(4 - axis) * 2] = radius
        pad[(4 - axis) * 2 + 1] = radius
        out = F.conv3d(F.pad(out, pad, mode="replicate"), k1d.view(shape))
    return out


def _sample_prior_mixture(B: int, input_shape, device: torch.device, args):
    eps = torch.randn((B, *input_shape), device=device, dtype=torch.float32)
    sigma_dc = float(args.sigma_dc)
    if sigma_dc <= 0.0:
        return eps, torch.zeros_like(eps), "none"
    if not getattr(args, "spatial_dc", True):
        c = torch.randn(B, device=device) * sigma_dc
        cf = c.view(B, 1, 1, 1, 1).expand(B, *input_shape).contiguous()
        return eps + cf, cf, "scalar"
    w = torch.tensor([args.mix_none, args.mix_scalar, args.mix_spatial], dtype=torch.float32)
    mode = ["none", "scalar", "spatial"][int(torch.multinomial(w / w.sum().clamp_min(1e-8), 1).item())]
    if mode == "none":
        return eps, torch.zeros_like(eps), "none"
    if mode == "scalar":
        c = torch.randn(B, device=device) * sigma_dc
        cf = c.view(B, 1, 1, 1, 1).expand(B, *input_shape).contiguous()
        return eps + cf, cf, "scalar"
    corr_len = float(torch.empty(1).uniform_(args.spatial_corr_len_min, args.spatial_corr_len_max).item())
    raw = torch.randn((B, *input_shape), device=device, dtype=torch.float32)
    cf = _gaussian_blur_3d(raw, corr_len)
    std = cf.reshape(B, -1).std(dim=1).clamp_min(1e-8)
    cf = (cf / std.view(B, 1, 1, 1, 1)) * sigma_dc
    return eps + cf, cf, "spatial"


def _policy_unroll(args, flow, B: int, input_shape, device: torch.device):
    z_init, c_field, mode = _sample_prior_mixture(B, input_shape, device, args)
    z = z_init
    vels = []
    for k in range(int(args.unroll_steps)):
        t_k = torch.full((B,), k * float(args.unroll_dt), device=device, dtype=torch.float32)
        v_k = flow(t=t_k, x=z, y=None)
        vels.append(v_k)
        z = z + float(args.unroll_dt) * v_k
    return z, vels, z_init, c_field, mode


def _extract_slices_multiplane(volumes: torch.Tensor, k_per_vol: int, device: torch.device):
    """Extract k_per_vol slices per volume balanced across XY (0), XZ (1), YZ (2)."""
    B = volumes.shape[0]
    per_plane = max(1, k_per_vol // 3)
    sl_list, pid_list = [], []
    for pid in (0, 1, 2):
        pids = torch.full((B,), pid, dtype=torch.long, device=device)
        sl, pid_out, _ = extract_oriented_slices(
            volumes, plane_ids=pids, slices_per_sample=per_plane, strategy="stratified",
        )
        sl_list.append(sl)
        pid_list.append(pid_out)
    return torch.cat(sl_list, dim=0), torch.cat(pid_list, dim=0)


def _pair_reals_to_plane(real_imgs, real_pids, target_pids):
    pools = {int(p): torch.nonzero(real_pids == int(p), as_tuple=False).view(-1) for p in torch.unique(real_pids).tolist()}
    chosen = []
    for p in target_pids.tolist():
        pool = pools.get(int(p))
        if pool is not None and pool.numel() > 0:
            chosen.append(pool[torch.randint(0, pool.numel(), (1,), device=pool.device)])
        else:
            chosen.append(torch.randint(0, real_imgs.size(0), (1,), device=real_imgs.device))
    idx = torch.cat(chosen, dim=0)
    return real_imgs[idx], real_pids[idx]


def _infinite_batches(loader):
    while True:
        for batch in loader:
            yield batch


def _next_real_exact(real_iter, n: int, device: torch.device):
    xs, ps, tot = [], [], 0
    while tot < n:
        x, p = next(real_iter)
        xs.append(x); ps.append(p); tot += x.size(0)
    return torch.cat(xs, dim=0)[:n].to(device), torch.cat(ps, dim=0)[:n].to(device)


def _global_dc_proj(g: torch.Tensor) -> torch.Tensor:
    """Orthogonal projection of [B, 1, D, H, W] onto per-volume constant (DC) subspace."""
    return g.float().mean(dim=(2, 3, 4), keepdim=True).expand_as(g)


def _spatial_c_proj(g: torch.Tensor, c: torch.Tensor, pool: int = 4) -> tuple[torch.Tensor, torch.Tensor]:
    """Project [B, 1, D, H, W] gradient onto (a) the pooled^3 subspace and
    (b) the 1D c_dev direction within each volume (matching dc_anchor_projection).
    """
    gf = g.float()
    cf = c.float()
    B = gf.shape[0]
    if pool > 1:
        # Adjoint/projection onto piecewise-constant pool^3 blocks: average within each block.
        pg = F.avg_pool3d(gf, kernel_size=pool)
        pc = F.avg_pool3d(cf, kernel_size=pool)
        block_vol = float(pool ** 3)
    else:
        pg, pc, block_vol = gf, cf, 1.0

    # Zero-mean within each volume (orthogonal to global DC)
    pg_w = (pg - pg.mean(dim=(2, 3, 4), keepdim=True)).reshape(B, -1)
    pc_w = (pc - pc.mean(dim=(2, 3, 4), keepdim=True)).reshape(B, -1)

    # Norm in full voxel space of the piecewise-constant pooled projection: sqrt(block_vol) * ||pg_w||
    pooled_vec = pg_w * math.sqrt(block_vol)
    # Projection onto the c-direction per volume (exact subspace of dc_anchor_projection's within term)
    c_norm_sq = (pc_w * pc_w).sum(dim=1, keepdim=True).clamp_min(1e-12)
    c_aligned = ((pg_w * pc_w).sum(dim=1, keepdim=True) / c_norm_sq) * pc_w * math.sqrt(block_vol)
    return pooled_vec, c_aligned


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.reshape(-1).float(), b.reshape(-1).float()
    na, nb = float(af.norm(2).item()), float(bf.norm(2).item())
    if na < 1e-12 or nb < 1e-12:
        return float("nan")
    return float(torch.dot(af, bf).item() / (na * nb))


def _summary(vals: list[float]) -> dict[str, float]:
    clean = [v for v in vals if math.isfinite(v)]
    if not clean:
        return {"n": 0, "median": float("nan"), "mean": float("nan"), "p25": float("nan"), "p75": float("nan")}
    clean.sort()
    n = len(clean)
    return {
        "n": n,
        "median": statistics.median(clean),
        "mean": sum(clean) / n,
        "p25": clean[max(0, (n - 1) // 4)],
        "p75": clean[min(n - 1, (3 * (n - 1)) // 4)],
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", type=Path, help="full training checkpoint (ckpt_epoch_XXXX.pth)")
    ap.add_argument("--steps", type=int, default=50, help="number of adversarial steps to measure")
    ap.add_argument("--data-root", type=str, default=None, help="override saved data_root")
    ap.add_argument("--batch-size", type=int, default=None, help="override checkpoint batch_size (default: saved)")
    ap.add_argument("--seed", type=int, default=61)
    ap.add_argument("--freeze", action="store_true", help="do not step optimizers (measure stationary weights)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", type=Path, default=None, help="optional JSON summary output path")
    # CPU / unit-test flags (no checkpoint or real dataset needed)
    ap.add_argument("--synthetic", action="store_true", help="run with random tiny model + synthetic real slices")
    ap.add_argument("--backbone", default="unet_local", choices=["unet_base", "unet_local", "convnext_v2"])
    ap.add_argument("--volume-size", type=int, default=64)
    a = ap.parse_args(argv)

    device = torch.device(a.device)
    set_seed(a.seed)

    defaults = dict(
        backbone="unet_base", bb_norm="layer", bb_norm_impl="legacy", bb_bottleneck_attn=False,
        bb_padding_mode="zeros", unet_num_channels=48, unet_num_res_blocks=2,
        unet_use_checkpoint=True, volume_size=64, batch_size=6, unroll_steps=8, unroll_dt=0.125,
        use_amp=True, learning_rate=1.5e-4, disc_learning_rate=2.5e-5, gan_loss="nonsat",
        r1_gamma=1.25, r2_gamma=1.25, r1_every=4, r_lazy_scale=True, grad_clip_G=5.0, grad_clip_D=5.0,
        lambda_adv_terminal=1.0, lambda_smooth=0.4, lambda_dc_anchor=0.15, dc_anchor_mode="projection",
        dc_anchor_pool=4, dc_anchor_target=1.0, div_warmup_steps=500, sigma_dc=0.14,
        spatial_dc=True, mix_none=0.4, mix_scalar=0.3, mix_spatial=0.3,
        spatial_corr_len_min=4.0, spatial_corr_len_max=10.0, adv_slices_per_sample=12,
        disc_base_channels=64, disc_channel_multipliers=(1, 2, 4, 8),
        disc_timestep_embedding_dim=128, disc_timestep_model_dim=128,
        disc_plane_embedding_dim=128, disc_cond_hidden_dim=256, disc_dropout=0.0, disc_use_sn=True,
        dataset="p3D", data_root=".", horizontal_flip=True, image_size=None, crop_size=64,
        synthetic_length=1000, choose_orientation="random",
    )

    if a.synthetic:
        cfg = dict(defaults)
        cfg.update(
            backbone=a.backbone, volume_size=a.volume_size, batch_size=a.batch_size or 2,
            unet_num_channels=16 if a.backbone == "unet_local" else 48, unet_num_res_blocks=1,
            unroll_steps=4, unroll_dt=0.25, use_amp=(device.type == "cuda"), unet_use_checkpoint=False,
            div_warmup_steps=0, adv_slices_per_sample=6,
        )
        args = SimpleNamespace(**cfg)
        input_shape = (1, args.volume_size, args.volume_size, args.volume_size)
        flow = build_flow_from_args(args, (1, 64, 64, 64), use_checkpoint=False).to(device)
        with torch.no_grad():
            for p in flow.parameters():
                p.add_(torch.randn_like(p) * 0.02)
        disc = ConditionalDiscriminator2D(
            in_channels=1, base_channels=16, channel_multipliers=(1, 2, 4),
            timestep_embedding_dim=32, timestep_model_dim=32,
            plane_embedding_dim=32, cond_hidden_dim=64, num_planes=3, use_sn_D=True,
        ).to(device)
        optimizer_G = torch.optim.AdamW(flow.parameters(), lr=args.learning_rate, betas=(0.0, 0.99))
        optimizer_D = torch.optim.AdamW(disc.parameters(), lr=args.disc_learning_rate, betas=(0.0, 0.99))
        global_step = 1000
        ckpt_epoch = 60
        real_iter = None
    else:
        if not a.ckpt or not a.ckpt.is_file():
            sys.exit("--ckpt <ckpt_epoch_XXXX.pth> is required (or pass --synthetic for a dry run)")
        from flow_matching.datasets.image_datasets_p3D_ad import get_image_dataset, get_train_transform
        obj = torch.load(a.ckpt, map_location="cpu", weights_only=False)
        saved = obj.get("args")
        if not saved:
            sys.exit(f"{a.ckpt} has no saved args; pass a full ckpt_epoch_XXXX.pth")
        saved = saved if isinstance(saved, dict) else vars(saved)
        cfg = {**defaults, **saved}
        args = SimpleNamespace(**cfg)
        if a.data_root:
            args.data_root = a.data_root
        if a.batch_size is not None:
            args.batch_size = a.batch_size
        input_shape = tuple(int(v) for v in obj.get("input_shape", (1, args.volume_size, args.volume_size, args.volume_size)))
        flow = build_flow_from_args(args, input_shape, use_checkpoint=args.unet_use_checkpoint).to(device)
        flow.load_state_dict(obj["model_state_dict"], strict=True)
        disc = ConditionalDiscriminator2D(
            in_channels=input_shape[0], base_channels=args.disc_base_channels,
            channel_multipliers=args.disc_channel_multipliers,
            timestep_embedding_dim=args.disc_timestep_embedding_dim,
            timestep_model_dim=args.disc_timestep_model_dim,
            plane_embedding_dim=args.disc_plane_embedding_dim,
            cond_hidden_dim=args.disc_cond_hidden_dim, num_planes=3,
            dropout=args.disc_dropout, use_sn_D=args.disc_use_sn,
        ).to(device)
        if "disc_state_dict" in obj:
            disc.load_state_dict(obj["disc_state_dict"], strict=True)
        optimizer_G = torch.optim.AdamW(flow.parameters(), lr=args.learning_rate, betas=(0.0, 0.99))
        optimizer_D = torch.optim.AdamW(disc.parameters(), lr=args.disc_learning_rate, betas=(0.0, 0.99))
        if "optimizer_G_state_dict" in obj:
            optimizer_G.load_state_dict(obj["optimizer_G_state_dict"])
        if "optimizer_D_state_dict" in obj:
            optimizer_D.load_state_dict(obj["optimizer_D_state_dict"])
        global_step = int(obj.get("global_step", 0))
        ckpt_epoch = int(obj.get("epoch", 0))
        del obj

        dataset = get_image_dataset(
            args.dataset, root=Path(args.data_root), train=True,
            transform=get_train_transform(
                horizontal_flip=args.horizontal_flip,
                image_size=args.image_size, crop_size=args.crop_size,
            ),
            synthetic_length=args.synthetic_length,
            choose_orientation=args.choose_orientation,
        )
        real_loader = DataLoader(dataset, batch_size=48, shuffle=True, drop_last=False, num_workers=0)
        real_iter = _infinite_batches(real_loader)

    scaler_G = GradScaler("cuda", enabled=(args.use_amp and device.type == "cuda"))
    scaler_D = GradScaler("cuda", enabled=(args.use_amp and device.type == "cuda"))
    flow.train()
    disc.train()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    B = int(args.batch_size)
    records: list[dict] = []

    for step in range(a.steps):
        with autocast(device_type=device.type,
                      dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
                      enabled=(args.use_amp and device.type == "cuda")):
            z_term, step_vels, z_init, c_field, mode = _policy_unroll(
                args, flow, B, input_shape, device,
            )

        # Keep z_term leaf-accessible for autograd.grad
        z_term.retain_grad()
        fake_slices, fake_pids = _extract_slices_multiplane(z_term, int(args.adv_slices_per_sample), device)
        n_reals = fake_slices.size(0)
        if real_iter is not None:
            real_imgs, real_pids = _next_real_exact(real_iter, n_reals, device)
        else:
            real_imgs = torch.where(torch.randn_like(fake_slices) < 0.25, -1.0, 1.0)
            real_pids = fake_pids.clone()

        # Optional D step (mirrors live E61 training when not frozen)
        if not a.freeze:
            optimizer_D.zero_grad(set_to_none=True)
            t_d = torch.ones(fake_slices.size(0), device=device, dtype=torch.float32)
            r_sl, r_pid = (_pair_reals_to_plane(real_imgs, real_pids, fake_pids)
                           if getattr(args, "gan_loss", "nonsat") == "rpgan" else (real_imgs, real_pids))
            with autocast(device_type=device.type,
                          dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
                          enabled=(args.use_amp and device.type == "cuda")):
                d_real = disc(r_sl, timesteps=t_d, plane_ids=r_pid)
                d_fake = disc(fake_slices.detach(), timesteps=t_d, plane_ids=fake_pids)
                d_loss = (discriminator_loss_relativistic(d_real, d_fake)
                          if getattr(args, "gan_loss", "nonsat") == "rpgan"
                          else discriminator_loss_nonsat(d_real, d_fake))
            if args.r1_every > 0 and (global_step % args.r1_every == 0):
                r1 = r1_regularization(disc, r_sl.float(), t_d, r_pid)
                r2 = r1_regularization(disc, fake_slices.detach().float(), t_d, fake_pids)
                lazy = float(args.r1_every) if getattr(args, "r_lazy_scale", True) else 1.0
                d_tot = d_loss.float() + lazy * 0.5 * (args.r1_gamma * r1.float() + args.r2_gamma * r2.float())
            else:
                d_tot = d_loss.float()
            scaler_D.scale(d_tot).backward()
            scaler_D.unscale_(optimizer_D)
            torch.nn.utils.clip_grad_norm_(disc.parameters(), max_norm=args.grad_clip_D)
            scaler_D.step(optimizer_D)
            scaler_D.update()

        # Compute loss_adv_term and eff_lambda_anchor * loss_dc_anchor separately on z_term
        disc.requires_grad_(False)
        optimizer_G.zero_grad(set_to_none=True)
        t_one = torch.ones(fake_slices.size(0), device=device, dtype=torch.float32)

        with autocast(device_type=device.type,
                      dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
                      enabled=(args.use_amp and device.type == "cuda")):
            fake_scores = disc(fake_slices, timesteps=t_one, plane_ids=fake_pids)
            if getattr(args, "gan_loss", "nonsat") == "rpgan":
                paired_real, paired_pids = _pair_reals_to_plane(real_imgs, real_pids, fake_pids)
                with torch.no_grad():
                    real_scores = disc(paired_real, timesteps=t_one, plane_ids=paired_pids)
                loss_adv_term = generator_loss_relativistic(real_scores.detach(), fake_scores)
            else:
                loss_adv_term = generator_loss_nonsat(fake_scores)

            pool = int(args.dc_anchor_pool) if getattr(args, "spatial_dc", False) else 1
            if getattr(args, "dc_anchor_mode", "projection") == "legacy":
                loss_dc_anchor = dc_anchor_legacy(z_term, c_field, int(args.dc_anchor_pool),
                                                  bool(getattr(args, "spatial_dc", False)))
            else:
                loss_dc_anchor = dc_anchor_projection(z_term, c_field, pool=pool,
                                                      target_gain=float(args.dc_anchor_target))

            div_ramp = min(1.0, float(global_step) / float(args.div_warmup_steps)) if args.div_warmup_steps > 0 else 1.0
            eff_lambda_anchor = float(args.lambda_dc_anchor) * div_ramp
            loss_smooth = torch.zeros((), device=device)
            if step_vels and len(step_vels) >= 2 and args.lambda_smooth > 0.0:
                loss_smooth = sum((step_vels[k + 1] - step_vels[k]).pow(2).mean()
                                  for k in range(len(step_vels) - 1)) / (len(step_vels) - 1)

        g_adv = torch.autograd.grad(args.lambda_adv_terminal * loss_adv_term, z_term,
                                    retain_graph=True, create_graph=False)[0].detach().float()
        if loss_dc_anchor.requires_grad and eff_lambda_anchor > 0.0:
            g_anc = torch.autograd.grad(eff_lambda_anchor * loss_dc_anchor, z_term,
                                        retain_graph=True, create_graph=False)[0].detach().float()
        else:
            g_anc = torch.zeros_like(g_adv)

        # Total norms
        n_adv = float(g_adv.norm(2).item())
        n_anc = float(g_anc.norm(2).item())

        # Global DC subspace (per-volume mean)
        g_adv_dc = _global_dc_proj(g_adv)
        g_anc_dc = _global_dc_proj(g_anc)
        n_adv_dc = float(g_adv_dc.norm(2).item())
        n_anc_dc = float(g_anc_dc.norm(2).item())
        cos_dc = _cos(g_anc_dc, g_adv_dc)

        # Local spatial DC subspace (4^3-pooled & c-aligned)
        g_adv_pool, g_adv_calign = _spatial_c_proj(g_adv, c_field, pool=pool)
        g_anc_pool, g_anc_calign = _spatial_c_proj(g_anc, c_field, pool=pool)
        n_adv_pool = float(g_adv_pool.norm(2).item())
        n_anc_pool = float(g_anc_pool.norm(2).item())
        n_adv_calign = float(g_adv_calign.norm(2).item())
        n_anc_calign = float(g_anc_calign.norm(2).item())
        cos_calign = _cos(g_anc_calign, g_adv_calign)

        # Empirical batch gain beta_between for tracking
        ov = z_term.detach().float().reshape(B, -1).mean(dim=1)
        cv = c_field.detach().float().reshape(B, -1).mean(dim=1)
        css = float(((cv - cv.mean()) ** 2).sum().item())
        beta_between = float((((ov - ov.mean()) * (cv - cv.mean())).sum().item()) / css) if css > 1e-10 else float("nan")

        rec = {
            "step": step,
            "mode": mode,
            "beta_between": beta_between,
            "loss_adv": float(loss_adv_term.item()),
            "loss_dc_anchor": float(loss_dc_anchor.item()),
            "norm_adv_total": n_adv,
            "norm_anc_total": n_anc,
            "ratio_total": n_anc / max(n_adv, 1e-12),
            "norm_adv_dc_global": n_adv_dc,
            "norm_anc_dc_global": n_anc_dc,
            "ratio_dc_global": n_anc_dc / max(n_adv_dc, 1e-12),
            "cos_dc_global": cos_dc,
            "norm_adv_dc_pool": n_adv_pool,
            "norm_anc_dc_pool": n_anc_pool,
            "ratio_dc_pool": n_anc_pool / max(n_adv_pool, 1e-12),
            "norm_adv_c_aligned": n_adv_calign,
            "norm_anc_c_aligned": n_anc_calign,
            "ratio_c_aligned": n_anc_calign / max(n_adv_calign, 1e-12),
            "cos_c_aligned": cos_calign,
        }
        records.append(rec)

        if not a.freeze:
            loss_G = args.lambda_adv_terminal * loss_adv_term + eff_lambda_anchor * loss_dc_anchor + args.lambda_smooth * loss_smooth
            scaler_G.scale(loss_G).backward()
            scaler_G.unscale_(optimizer_G)
            torch.nn.utils.clip_grad_norm_(flow.parameters(), max_norm=args.grad_clip_G)
            scaler_G.step(optimizer_G)
            scaler_G.update()
        disc.requires_grad_(True)
        global_step += 1

    peak_gb = (torch.cuda.max_memory_allocated(device) / 1024 ** 3) if device.type == "cuda" else 0.0

    by_mode = {}
    for label, pred in (
        ("all", lambda r: True),
        ("conditioned", lambda r: r["mode"] in ("scalar", "spatial")),
        ("scalar", lambda r: r["mode"] == "scalar"),
        ("spatial", lambda r: r["mode"] == "spatial"),
        ("none", lambda r: r["mode"] == "none"),
    ):
        sub = [r for r in records if pred(r)]
        by_mode[label] = {
            "n": len(sub),
            "beta_between": _summary([r["beta_between"] for r in sub]),
            "ratio_total": _summary([r["ratio_total"] for r in sub]),
            "ratio_dc_global": _summary([r["ratio_dc_global"] for r in sub]),
            "cos_dc_global": _summary([r["cos_dc_global"] for r in sub]),
            "ratio_dc_pool": _summary([r["ratio_dc_pool"] for r in sub]),
            "ratio_c_aligned": _summary([r["ratio_c_aligned"] for r in sub]),
            "cos_c_aligned": _summary([r["cos_c_aligned"] for r in sub]),
            "norm_adv_total": _summary([r["norm_adv_total"] for r in sub]),
            "norm_anc_total": _summary([r["norm_anc_total"] for r in sub]),
            "norm_adv_dc_global": _summary([r["norm_adv_dc_global"] for r in sub]),
            "norm_anc_dc_global": _summary([r["norm_anc_dc_global"] for r in sub]),
        }

    # Recommend lambda_dc_anchor from scalar global-DC ratio (fallback to conditioned)
    cur_lam = float(args.lambda_dc_anchor)
    ref_ratio = by_mode["scalar"]["ratio_dc_global"]["median"]
    if not math.isfinite(ref_ratio) or ref_ratio <= 0:
        ref_ratio = by_mode["conditioned"]["ratio_dc_global"]["median"]
    rec_lambdas = {}
    if math.isfinite(ref_ratio) and ref_ratio > 0:
        for target_r in (0.25, 0.5, 1.0):
            rec_lambdas[f"target_dc_ratio_{target_r:g}"] = round(cur_lam * (target_r / ref_ratio), 3)

    report = {
        "ckpt": str(a.ckpt) if a.ckpt else "synthetic",
        "backbone": args.backbone,
        "epoch": ckpt_epoch,
        "steps": a.steps,
        "batch_size": B,
        "freeze": a.freeze,
        "lambda_dc_anchor": cur_lam,
        "dc_anchor_mode": getattr(args, "dc_anchor_mode", "projection"),
        "peak_memory_gb": round(peak_gb, 3),
        "summary": by_mode,
        "recommended_lambda_dc_anchor": rec_lambdas,
        "per_step": records,
    }

    print(f"\n=== Grad Ratio Report: {args.backbone} (epoch {ckpt_epoch}, steps={a.steps}, B={B}, freeze={a.freeze}) ===")
    print(f"current lambda_dc_anchor = {cur_lam} ({report['dc_anchor_mode']}) | peak VRAM = {peak_gb:.2f} GB")
    for m in ("scalar", "spatial", "conditioned"):
        s = by_mode[m]
        if s["n"] == 0:
            continue
        print(
            f"  [{m:11s} n={s['n']:2d}] "
            f"total={s['ratio_total']['median']:.4g} | "
            f"dc_global={s['ratio_dc_global']['median']:.4g} (cos={s['cos_dc_global']['median']:+.3f}) | "
            f"c_aligned={s['ratio_c_aligned']['median']:.4g} (cos={s['cos_c_aligned']['median']:+.3f}) | "
            f"beta={s['beta_between']['median']:.3f}"
        )
    if rec_lambdas:
        print("  recommended lambda_dc_anchor (from scalar global-DC median):", rec_lambdas)

    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
