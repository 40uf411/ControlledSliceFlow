#!/usr/bin/env python
"""2D-premise conditional inpainting fine-tuning (zero-leakage, no 3D real data).

Pipeline:
  1. Target generation: sample N volumes from the frozen pretrained base generator
     at gen_size (96^3 or 128^3) with its scalar c prior, crop the interior 64^3
     sub-volume (removing outer-face artefacts), and cache shards on disk.
  2. Stem extension: replace the 1-channel input Conv3d with a 3-channel Conv3d
     ([x_t, x_known_bin * mask, mask]), copying channel 0 verbatim and
     zero-initialising channels 1-2 (verified bit-identical at step 0).
  3. Conditional Flow Matching + real 2D seam-crossing slice critic:
     - Random octahedral 3D augmentation on target crops;
     - Mask mixture: 20% empty (preserves unconditional/C(r)), 40% half-slab
       (random axis/side), 40% L-shape (two orthogonal slabs, 3D tiling primitive);
     - x_known binarised to {-1, +1} with probability binarize_known_prob (0.85);
     - Fresh independent noise x0 (with scalar c on empty masks, pure N(0,I) on
       masked samples so porosity must be inferred from x_known);
     - Seam-weighted conditional FM loss on the unknown region;
     - Real 2D slice critic (initialised from base full ckpt if provided) scoring
       seam-crossing XZ/YZ slices (with known pasted in) and generated XY slices
       against real 2D slices from Plane2DDataset.
  4. Conditional Reflow block:
     - Generates conditional (x0_fresh, x1_teacher, cond_known, cond_mask) pairs
       from EMA teacher; strictly NO pair reassignment across different x_known;
     - Regresses straight paths with reflow_t_grid_frac=0.5.
  5. Exports weights (ckpt.pth, ckpt_ema.pth, backbone.json with inpaint_cond=true)
     directly loadable by backbone_study.gx_backbone and generate_baseline.py
     (--variants cond).

Usage (workstation, CANNOT run next to training on a 40 GB MIG slice):
    bash backbone_study/inpaint_finetune_A_e100.sh

100-step smoke test (workstation on A_e60 or CPU with --synthetic):
    python backbone_study/inpaint_finetune.py --smoke-test \
        --base-ckpt outputs_bb/unet_base/cfm/p3D/export_e60/ckpt.pth \
        --base-full-ckpt outputs_bb/unet_base/cfm/p3D/ckpt_epoch_0060.pth \
        --data-root /path/to/2d_slices --output-dir runs/inpaint_smoke
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from flow_matching.discriminator import (  # noqa: E402
    ConditionalDiscriminator2D,
    discriminator_loss_nonsat,
    generator_loss_nonsat,
    r1_regularization,
)
from flow_matching.models.backbones import (  # noqa: E402
    build_flow,
    load_flow_from_checkpoint,
    set_grad_checkpoint,
    write_backbone_json,
)
from flow_matching.models.inpaint_cond import (  # noqa: E402
    ConditionalInpaintFlow,
    extract_seam_and_unknown_slices,
    inpaint_cond_rollout,
    make_seam_weight,
    random_octahedral_augment,
    sample_inpaint_masks,
)
from flow_matching.training_utils import reflow_t_sample  # noqa: E402


def set_seed(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def _update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float):
    for p_ema, p in zip(ema_model.parameters(), model.parameters()):
        p_ema.lerp_(p.data, 1.0 - decay)


def _infinite_real_batches(loader):
    while True:
        for batch in loader:
            yield batch


def _next_real_batch_exact(real_iter, target_count: int, device: torch.device):
    imgs_list, pids_list, total = [], [], 0
    while total < target_count:
        imgs, pids = next(real_iter)
        imgs_list.append(imgs)
        pids_list.append(pids)
        total += imgs.size(0)
    imgs = torch.cat(imgs_list, dim=0)[:target_count].to(device, non_blocking=True)
    pids = torch.cat(pids_list, dim=0)[:target_count].to(device, non_blocking=True)
    return imgs, pids


# =====================================================================
# Stage 1: Self-supervised 3D target generation (interior crops)
# =====================================================================
@torch.no_grad()
def _sample_midpoint(model, x0: torch.Tensor, steps: int, amp_ctx) -> torch.Tensor:
    B = x0.shape[0]
    device = x0.device
    x = x0.float()
    dt = 1.0 / steps
    for k in range(steps):
        t = k * dt
        with amp_ctx():
            v = model(t=torch.full((B,), t, device=device), x=x, y=None).float()
        xm = x + 0.5 * dt * v
        with amp_ctx():
            vm = model(t=torch.full((B,), t + 0.5 * dt, device=device), x=xm, y=None).float()
        x = x + dt * vm
    return x


def generate_interior_targets(
    base_model,
    target_dir: Path,
    n_targets: int,
    gen_size: int,
    crop_size: int,
    sigma_dc: float,
    batch_size: int,
    steps: int,
    device: torch.device,
    use_amp: bool,
    seed: int,
) -> Path:
    """Sample volumes at gen_size^3 and save interior crop_size^3 crops sharded on disk."""
    meta_path = target_dir / "targets_meta.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if int(meta.get("n_targets", 0)) >= n_targets and int(meta.get("crop_size", 0)) == crop_size:
            print(f"[targets] reusing cached {meta['n_targets']} interior {crop_size}^3 targets in {target_dir}")
            return target_dir

    target_dir.mkdir(parents=True, exist_ok=True)
    for old in target_dir.glob("shard_*.pt"):
        old.unlink()

    assert gen_size >= crop_size and (gen_size % 8 == 0), f"gen_size={gen_size} must be >= {crop_size} and div by 8"
    pad = (gen_size - crop_size) // 2
    amp_ctx = (lambda: autocast(device_type="cuda", dtype=torch.bfloat16)) if (use_amp and device.type == "cuda") else nullcontext

    base_model.eval()
    gen = torch.Generator(device="cpu").manual_seed(seed)
    written, shard = 0, 0
    t0 = time.perf_counter()
    while written < n_targets:
        b = min(batch_size, n_targets - written)
        eps = torch.randn((b, 1, gen_size, gen_size, gen_size), generator=gen).to(device)
        c = torch.randn((b, 1, 1, 1, 1), generator=gen).to(device) * float(sigma_dc)
        vols = _sample_midpoint(base_model, eps + c, steps=steps, amp_ctx=amp_ctx)
        crops = vols[:, :, pad:pad + crop_size, pad:pad + crop_size, pad:pad + crop_size].contiguous()
        # Store fp16 on disk (~512 KB/crop -> ~256 MB for 512 targets)
        torch.save(
            {"x1": crops.half().cpu(), "c": c.view(-1).float().cpu()},
            target_dir / f"shard_{shard:05d}.pt",
        )
        written += b
        shard += 1

    meta = {
        "n_targets": written, "gen_size": gen_size, "crop_size": crop_size,
        "sigma_dc": sigma_dc, "steps": steps, "seconds": round(time.perf_counter() - t0, 2),
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[targets] generated {written} interior {crop_size}^3 crops from {gen_size}^3 in {meta['seconds']}s")
    return target_dir


class _TargetDataset(Dataset):
    def __init__(self, target_dir: Path):
        self.items: list[torch.Tensor] = []
        self.cs: list[float] = []
        for sp in sorted(target_dir.glob("shard_*.pt")):
            d = torch.load(sp, map_location="cpu", weights_only=False)
            x1, c = d["x1"], d["c"]
            for j in range(x1.size(0)):
                self.items.append(x1[j])
                self.cs.append(float(c[j]))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i].float(), torch.tensor(self.cs[i], dtype=torch.float32)


class _CondReflowDataset(Dataset):
    """Stores (x0, x1, cond_known, cond_mask) — strictly paired, NEVER reassigned."""

    def __init__(self, buf_dir: Path):
        self.shards = sorted(buf_dir.glob("shard_*.pt"))
        self.index: list[tuple[int, int]] = []
        self._cache = (-1, None)
        for si, sp in enumerate(self.shards):
            n = torch.load(sp, map_location="cpu", weights_only=False)["x0"].size(0)
            for j in range(n):
                self.index.append((si, j))

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        si, j = self.index[i]
        if self._cache[0] != si:
            self._cache = (si, torch.load(self.shards[si], map_location="cpu", weights_only=False))
        d = self._cache[1]
        return d["x0"][j].float(), d["x1"][j].float(), d["cond_known"][j].float(), d["cond_mask"][j].float()


def _unroll_cond_diff(flow: ConditionalInpaintFlow, x0: torch.Tensor, cond_known: torch.Tensor,
                      cond_mask: torch.Tensor, steps: int = 4) -> torch.Tensor:
    """Differentiable Euler rollout (4 or 8 steps) for the 2D seam-crossing slice critic."""
    B = x0.shape[0]
    device = x0.device
    x = x0
    dt = 1.0 / steps
    for k in range(steps):
        t_b = torch.full((B,), k * dt, device=device, dtype=torch.float32)
        v = flow(t=t_b, x=x, cond_known=cond_known, cond_mask=cond_mask)
        x = x + dt * v
    return x


@torch.no_grad()
def _verify_step0_identity(base_model, cond_flow: ConditionalInpaintFlow, crop_size: int, device: torch.device):
    """Verify bit-identical output at step 0 between pretrained 1-ch base and 3-ch stem."""
    s = min(16, crop_size)
    x = torch.randn((2, 1, s, s, s), device=device)
    t = torch.tensor([0.1, 0.7], device=device)
    m = torch.zeros_like(x)
    m[:, :, : s // 2] = 1.0
    xk = torch.where(torch.randn_like(x) < 0, -1.0, 1.0) * m
    base_model.eval()
    cond_flow.eval()
    ref = base_model(t=t, x=x, y=None)
    out_cond = cond_flow(t=t, x=x, cond_known=xk, cond_mask=m)
    out_uncond = cond_flow(t=t, x=x)
    d_cond = float((ref - out_cond).abs().max().item())
    d_uncond = float((ref - out_uncond).abs().max().item())
    assert d_cond == 0.0 and d_uncond == 0.0, f"Step-0 identity violated: cond={d_cond}, uncond={d_uncond}"
    print(f"[check] step-0 bit-identity verified: max_abs_diff(cond)={d_cond:.1e}, max_abs_diff(uncond)={d_uncond:.1e}")


@torch.no_grad()
def _generate_cond_reflow_buffer(
    ema_flow: ConditionalInpaintFlow,
    target_ds: _TargetDataset,
    buf_dir: Path,
    n_pairs: int,
    batch_size: int,
    sigma_dc: float,
    binarize_prob: float,
    steps: int,
    device: torch.device,
    use_amp: bool,
    seed: int,
) -> Path:
    """Generate conditional reflow pairs (x0_fresh, x1_teacher, cond_known, cond_mask).
    Strictly NO reassignment across different x_known!
    """
    buf_dir.mkdir(parents=True, exist_ok=True)
    for f in buf_dir.glob("*.pt"):
        f.unlink()

    ema_flow.eval()
    amp_ctx = (lambda: autocast(device_type="cuda", dtype=torch.bfloat16)) if (use_amp and device.type == "cuda") else nullcontext
    gen = torch.Generator(device="cpu").manual_seed(seed)
    loader = DataLoader(target_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    it = iter(loader)
    written, shard = 0, 0
    while written < n_pairs:
        try:
            x1_src, _ = next(it)
        except StopIteration:
            it = iter(loader)
            x1_src, _ = next(it)
        b = min(x1_src.size(0), n_pairs - written)
        x1_src = random_octahedral_augment(x1_src[:b], generator=gen).to(device)
        S = x1_src.shape[2]
        mask, _ = sample_inpaint_masks(b, (S, S, S), device, generator=gen)
        # Binarise x_known with probability binarize_prob
        bin_flags = (torch.rand((b, 1, 1, 1, 1), generator=gen).to(device) < binarize_prob)
        xk_bin = torch.where(x1_src < 0.0, -1.0, 1.0)
        cond_known = torch.where(bin_flags, xk_bin, x1_src) * mask

        # Fresh noise; empty-mask samples keep the scalar c prior
        x0 = torch.randn_like(x1_src)
        is_empty = (mask.reshape(b, -1).sum(dim=1) < 0.5)
        if is_empty.any():
            c_empty = torch.randn((b, 1, 1, 1, 1), device=device) * float(sigma_dc)
            x0 = torch.where(is_empty.view(b, 1, 1, 1, 1), x0 + c_empty, x0)

        x1_t = inpaint_cond_rollout(
            ema_flow, cond_known, mask, x0,
            steps=steps, method="midpoint", binarize_known=False, amp_ctx=amp_ctx,
        )
        torch.save(
            {
                "x0": x0.half().cpu(),
                "x1": x1_t.half().cpu(),
                "cond_known": cond_known.half().cpu(),
                "cond_mask": mask.half().cpu(),
            },
            buf_dir / f"shard_{shard:05d}.pt",
        )
        written += b
        shard += 1
    print(f"[cond-reflow] generated {written} strictly-paired conditional trajectories (no reassignment)")
    return buf_dir


def _save_export(dest: Path, flow: ConditionalInpaintFlow, ema: ConditionalInpaintFlow,
                 base_info: dict, input_shape: tuple[int, ...], meta_extra: dict):
    dest.mkdir(parents=True, exist_ok=True)
    # Save base state dict (with extended 3-ch stem) + inpaint_cond flag in backbone.json
    torch.save(flow.base.state_dict(), dest / "ckpt.pth")
    torch.save(ema.base.state_dict(), dest / "ckpt_ema.pth")
    bb_cfg = {k: v for k, v in base_info.items()
              if k in ("backbone", "num_channels", "num_res_blocks", "norm", "norm_impl",
                       "bottleneck_attn", "padding_mode", "width", "channel_mult", "depths",
                       "dec_depths", "mid_depth", "kernel_size", "mlp_ratio", "grn",
                       "channels_last", "dw_impl")}
    bb_cfg["input_shape"] = [int(v) for v in input_shape]
    bb_cfg["sigma_dc"] = base_info.get("ckpt_sigma_dc", 0.14)
    bb_cfg["inpaint_cond"] = True
    bb_cfg["inpaint_extra_channels"] = flow.extra_channels
    (dest / "backbone.json").write_text(json.dumps(bb_cfg, indent=1), encoding="utf-8")
    (dest / "export.json").write_text(json.dumps(meta_extra, indent=2), encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-ckpt", type=Path, help="pretrained weights export (e.g. export_e100/ckpt.pth)")
    ap.add_argument("--base-full-ckpt", type=Path, default=None,
                    help="optional full ckpt_epoch_*.pth to warm-start the 2D slice critic")
    ap.add_argument("--data-root", type=Path, default=None, help="2D real slice dataset root (Plane2DDataset)")
    ap.add_argument("--dataset", default="p3D")
    ap.add_argument("--output-dir", type=Path, required=True)
    # Target generation
    ap.add_argument("--n-targets", type=int, default=512, help="interior 64^3 crops from gen_size^3 volumes")
    ap.add_argument("--gen-size", type=int, default=96, help="96 or 128 (cropped centrally to crop-size)")
    ap.add_argument("--crop-size", type=int, default=64)
    ap.add_argument("--target-batch", type=int, default=4)
    # Stage 2: Conditional FM + 2D seam-crossing slice critic
    ap.add_argument("--fm-epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1.0e-4)
    ap.add_argument("--disc-lr", type=float, default=2.5e-5)
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--seam-radius", type=int, default=4)
    ap.add_argument("--seam-weight", type=float, default=2.0)
    ap.add_argument("--binarize-known-prob", type=float, default=0.85)
    ap.add_argument("--t-grid-frac", type=float, default=0.25)
    ap.add_argument("--lambda-adv", type=float, default=0.05, help="weight on real 2D seam-crossing critic (0=off)")
    ap.add_argument("--adv-every", type=int, default=2, help="run 2D critic step every N FM steps")
    ap.add_argument("--adv-batch-size", type=int, default=2, help="mini-batch for differentiable unroll")
    ap.add_argument("--adv-unroll-steps", type=int, default=4, help="Euler unroll steps for critic")
    ap.add_argument("--r1-gamma", type=float, default=1.25)
    ap.add_argument("--r1-every", type=int, default=4)
    # Stage 3: Conditional Reflow (strictly no reassignment)
    ap.add_argument("--reflow-epochs", type=int, default=6)
    ap.add_argument("--reflow-buffer-size", type=int, default=512)
    ap.add_argument("--reflow-lr", type=float, default=1.0e-4)
    ap.add_argument("--reflow-t-grid-frac", type=float, default=0.5)
    # Runtime / test controls
    ap.add_argument("--use-checkpoint", action="store_true", default=True)
    ap.add_argument("--no-checkpoint", dest="use_checkpoint", action="store_false")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--no-amp", action="store_true")
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--smoke-test", action="store_true",
                    help="100-step end-to-end smoke test (80 FM+critic steps + 20 cond-reflow steps)")
    ap.add_argument("--synthetic", action="store_true",
                    help="CPU/dry-run mode using tiny random backbone + synthetic 2D slices")
    a = ap.parse_args(argv)

    device = torch.device(a.device)
    use_amp = (not a.no_amp) and (device.type == "cuda")
    set_seed(a.seed)
    a.output_dir.mkdir(parents=True, exist_ok=True)

    # ---- Load pretrained base model ----
    if a.synthetic:
        crop_s = 16
        gen_s = 24
        base_model = build_flow((1, 64, 64, 64), "unet_local", num_channels=16, num_res_blocks=1,
                                norm="layer", bottleneck_attn=False).to(device).eval()
        with torch.no_grad():
            for p in base_model.parameters():
                p.add_(torch.randn_like(p) * 0.03)
        base_info = {"backbone": "unet_local", "num_channels": 16, "num_res_blocks": 1,
                     "norm": "layer", "bottleneck_attn": False, "padding_mode": "zeros",
                     "ckpt_sigma_dc": 0.14}
        input_shape = (1, 64, 64, 64)
    else:
        if not a.base_ckpt or not a.base_ckpt.is_file():
            sys.exit("--base-ckpt is required (or pass --synthetic for a CPU dry run)")
        base_model, base_info = load_flow_from_checkpoint(a.base_ckpt, device=device)
        crop_s = a.crop_size
        gen_s = a.gen_size
        input_shape = (1, crop_s, crop_s, crop_s)

    sigma_dc = float(base_info.get("ckpt_sigma_dc") or 0.14)

    # Smoke test overrides
    if a.smoke_test:
        n_targets = 8 if a.synthetic else 16
        target_batch = min(a.target_batch, 4)
        fm_max_steps = 80
        reflow_max_steps = 20
        reflow_buf_n = 8 if a.synthetic else 16
        batch_size = 2 if a.synthetic else min(a.batch_size, 4)
        adv_bs = min(a.adv_batch_size, batch_size)
    else:
        n_targets = a.n_targets
        target_batch = a.target_batch
        fm_max_steps = 0
        reflow_max_steps = 0
        reflow_buf_n = a.reflow_buffer_size
        batch_size = a.batch_size
        adv_bs = a.adv_batch_size

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    # ---- Stage 1: Generate interior 64^3 crops from generated 96^3 / 128^3 volumes ----
    target_dir = generate_interior_targets(
        base_model=base_model,
        target_dir=a.output_dir / "targets",
        n_targets=n_targets,
        gen_size=gen_s,
        crop_size=crop_s,
        sigma_dc=sigma_dc,
        batch_size=target_batch,
        steps=4,
        device=device,
        use_amp=use_amp,
        seed=a.seed + 11,
    )
    target_ds = _TargetDataset(target_dir)

    # ---- Stage 2: Build 3-channel stem-extended model + verify step-0 bit-identity ----
    cond_flow = ConditionalInpaintFlow(copy.deepcopy(base_model), extra_channels=2).to(device)
    _verify_step0_identity(base_model, cond_flow, crop_s, device)
    del base_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    if a.use_checkpoint:
        set_grad_checkpoint(cond_flow.base, True)
    ema_flow = copy.deepcopy(cond_flow).to(device)
    set_grad_checkpoint(ema_flow.base, False)
    ema_flow.requires_grad_(False).eval()

    # ---- Optional 2D real-slice critic ----
    disc = None
    optimizer_D = None
    scaler_D = None
    real_iter = None
    if a.lambda_adv > 0.0:
        if a.synthetic:
            disc = ConditionalDiscriminator2D(
                in_channels=1, base_channels=16, channel_multipliers=(1, 2, 4),
                timestep_embedding_dim=32, timestep_model_dim=32,
                plane_embedding_dim=32, cond_hidden_dim=64, num_planes=3, use_sn_D=True,
            ).to(device)
        else:
            from flow_matching.datasets.image_datasets_p3D_ad import get_image_dataset, get_train_transform
            saved = {}
            disc_sd = None
            if a.base_full_ckpt and a.base_full_ckpt.is_file():
                full_obj = torch.load(a.base_full_ckpt, map_location="cpu", weights_only=False)
                saved = full_obj.get("args") or {}
                saved = saved if isinstance(saved, dict) else vars(saved)
                disc_sd = full_obj.get("disc_state_dict")
                del full_obj
            disc = ConditionalDiscriminator2D(
                in_channels=1,
                base_channels=int(saved.get("disc_base_channels", 64)),
                channel_multipliers=tuple(saved.get("disc_channel_multipliers", (1, 2, 4, 8))),
                timestep_embedding_dim=int(saved.get("disc_timestep_embedding_dim", 128)),
                timestep_model_dim=int(saved.get("disc_timestep_model_dim", 128)),
                plane_embedding_dim=int(saved.get("disc_plane_embedding_dim", 128)),
                cond_hidden_dim=int(saved.get("disc_cond_hidden_dim", 256)),
                num_planes=3,
                dropout=float(saved.get("disc_dropout", 0.0)),
                use_sn_D=bool(saved.get("disc_use_sn", True)),
            ).to(device)
            if disc_sd is not None:
                disc.load_state_dict(disc_sd, strict=True)
                print(f"[critic] warm-started 2D slice critic from {a.base_full_ckpt}")

            data_root = a.data_root or Path(saved.get("data_root", "."))
            real_ds = get_image_dataset(
                a.dataset, root=data_root, train=True,
                transform=get_train_transform(
                    horizontal_flip=True,
                    image_size=saved.get("image_size", None),
                    crop_size=crop_s,
                ),
                synthetic_length=int(saved.get("synthetic_length", 1000)),
                choose_orientation="random",
            )
            real_iter = _infinite_real_batches(DataLoader(real_ds, batch_size=48, shuffle=True, num_workers=0))

        optimizer_D = torch.optim.AdamW(disc.parameters(), lr=a.disc_lr, betas=(0.0, 0.99))
        scaler_D = GradScaler("cuda", enabled=use_amp)

    optimizer_G = torch.optim.AdamW(cond_flow.parameters(), lr=a.lr, betas=(0.9, 0.99))
    scaler_G = GradScaler("cuda", enabled=use_amp)

    grid = torch.arange(8, dtype=torch.float32) * 0.125
    fm_loader = DataLoader(target_ds, batch_size=batch_size, shuffle=True, drop_last=(len(target_ds) >= batch_size))
    gen_aug = torch.Generator(device="cpu").manual_seed(a.seed + 23)

    step = 0
    fm_losses, adv_losses, d_losses = [], [], []
    n_fm_epochs = 10_000 if fm_max_steps > 0 else a.fm_epochs
    print(f"[stage 2] conditional FM (+2D critic lambda={a.lambda_adv}) | targets={len(target_ds)}, B={batch_size}")

    cond_flow.train()
    for ep in range(1, n_fm_epochs + 1):
        for x1_cpu, _ in fm_loader:
            x1 = random_octahedral_augment(x1_cpu, generator=gen_aug).to(device)
            B = x1.size(0)
            mask, specs = sample_inpaint_masks(B, (crop_s, crop_s, crop_s), device, generator=gen_aug)
            bin_flags = (torch.rand((B, 1, 1, 1, 1), generator=gen_aug).to(device) < a.binarize_known_prob)
            xk_bin = torch.where(x1 < 0.0, -1.0, 1.0)
            cond_known = torch.where(bin_flags, xk_bin, x1) * mask

            # Fresh noise (scalar c on empty masks only)
            x0 = torch.randn_like(x1)
            is_empty = (mask.reshape(B, -1).sum(dim=1) < 0.5)
            if is_empty.any():
                c_e = torch.randn((B, 1, 1, 1, 1), device=device) * sigma_dc
                x0 = torch.where(is_empty.view(B, 1, 1, 1, 1), x0 + c_e, x0)

            t = reflow_t_sample(B, device, 1e-4, grid=grid, grid_frac=a.t_grid_frac)
            tb = t.view(B, 1, 1, 1, 1)
            x_t = (1.0 - tb) * x0 + tb * x1
            target_v = x1 - x0
            w_vox = make_seam_weight(mask, boundary_radius=a.seam_radius, seam_weight=a.seam_weight)

            optimizer_G.zero_grad(set_to_none=True)
            with autocast(device_type=device.type,
                          dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
                          enabled=use_amp):
                v_pred = cond_flow(t=t, x=x_t, cond_known=cond_known, cond_mask=mask)
                loss_fm = ((v_pred - target_v).pow(2) * w_vox).sum() / w_vox.sum().clamp_min(1.0)

            loss_adv_val = 0.0
            run_adv = (disc is not None and a.lambda_adv > 0.0 and (step % max(1, a.adv_every) == 0))
            if run_adv:
                ab = min(adv_bs, B)
                x0_a = torch.randn((ab, 1, crop_s, crop_s, crop_s), device=device)
                m_a, ck_a, sp_a = mask[:ab], cond_known[:ab], specs[:ab]
                with autocast(device_type=device.type,
                              dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
                              enabled=use_amp):
                    x_gen = _unroll_cond_diff(cond_flow, x0_a, ck_a, m_a, steps=a.adv_unroll_steps)
                    # Composite: pasted binary known + generated unknown so XZ/YZ slices cross the true seam
                    x_comp = m_a * ck_a + (1.0 - m_a) * x_gen
                    fake_sl, fake_pids = extract_seam_and_unknown_slices(x_comp, m_a, sp_a, slices_per_plane=4)

                n_sl = fake_sl.size(0)
                if real_iter is not None:
                    real_sl, real_pids = _next_real_batch_exact(real_iter, n_sl, device)
                else:
                    real_sl = torch.where(torch.randn_like(fake_sl) < 0.25, -1.0, 1.0)
                    real_pids = fake_pids.clone()

                # D step
                optimizer_D.zero_grad(set_to_none=True)
                t_one = torch.ones(n_sl, device=device, dtype=torch.float32)
                with autocast(device_type=device.type,
                              dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
                              enabled=use_amp):
                    d_real = disc(real_sl, timesteps=t_one, plane_ids=real_pids)
                    d_fake = disc(fake_sl.detach(), timesteps=t_one, plane_ids=fake_pids)
                    loss_D = discriminator_loss_nonsat(d_real, d_fake)
                if a.r1_every > 0 and (step % a.r1_every == 0):
                    r1 = r1_regularization(disc, real_sl.float(), t_one, real_pids)
                    r2 = r1_regularization(disc, fake_sl.detach().float(), t_one, fake_pids)
                    loss_D_tot = loss_D.float() + float(a.r1_every) * 0.5 * a.r1_gamma * (r1.float() + r2.float())
                else:
                    loss_D_tot = loss_D.float()
                scaler_D.scale(loss_D_tot).backward()
                scaler_D.unscale_(optimizer_D)
                torch.nn.utils.clip_grad_norm_(disc.parameters(), 5.0)
                scaler_D.step(optimizer_D)
                scaler_D.update()
                d_losses.append(float(loss_D.item()))

                # G adversarial term
                disc.requires_grad_(False)
                with autocast(device_type=device.type,
                              dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
                              enabled=use_amp):
                    g_scores = disc(fake_sl, timesteps=t_one, plane_ids=fake_pids)
                    loss_adv = generator_loss_nonsat(g_scores)
                loss_total = loss_fm + a.lambda_adv * loss_adv
                loss_adv_val = float(loss_adv.item())
                adv_losses.append(loss_adv_val)
            else:
                loss_total = loss_fm

            scaler_G.scale(loss_total).backward()
            scaler_G.unscale_(optimizer_G)
            torch.nn.utils.clip_grad_norm_(cond_flow.parameters(), 5.0)
            scaler_G.step(optimizer_G)
            scaler_G.update()
            if disc is not None:
                disc.requires_grad_(True)

            _update_ema(ema_flow, cond_flow, a.ema_decay)
            fm_losses.append(float(loss_fm.item()))
            step += 1

            if fm_max_steps > 0 and step >= fm_max_steps:
                break
        if fm_max_steps > 0 and step >= fm_max_steps:
            break
        if ep % max(1, a.fm_epochs // 5) == 0 or ep == a.fm_epochs:
            print(f"  [FM ep {ep:3d}/{a.fm_epochs}] step={step} fm={np.mean(fm_losses[-20:]):.4f}"
                  + (f" adv={np.mean(adv_losses[-10:]):.3f} D={np.mean(d_losses[-10:]):.3f}" if adv_losses else ""))

    # ---- Stage 3: Conditional Reflow block (NO reassignment across different x_known) ----
    if a.reflow_epochs > 0:
        # Student starts from EMA (as in rectified flow)
        cond_flow.load_state_dict(ema_flow.state_dict())
        buf_dir = _generate_cond_reflow_buffer(
            ema_flow=ema_flow, target_ds=target_ds, buf_dir=a.output_dir / "cond_reflow_buffer",
            n_pairs=reflow_buf_n, batch_size=max(2, batch_size), sigma_dc=sigma_dc,
            binarize_prob=a.binarize_known_prob, steps=4, device=device, use_amp=use_amp,
            seed=a.seed + 77,
        )
        rf_ds = _CondReflowDataset(buf_dir)
        rf_loader = DataLoader(rf_ds, batch_size=batch_size, shuffle=True, drop_last=(len(rf_ds) >= batch_size))
        opt_R = torch.optim.AdamW(cond_flow.parameters(), lr=a.reflow_lr, betas=(0.9, 0.99))
        scaler_R = GradScaler("cuda", enabled=use_amp)
        rf_step, rf_losses = 0, []
        n_rf_epochs = 10_000 if reflow_max_steps > 0 else a.reflow_epochs
        cond_flow.train()
        for ep in range(1, n_rf_epochs + 1):
            for x0, x1, ck, mk in rf_loader:
                x0, x1, ck, mk = x0.to(device), x1.to(device), ck.to(device), mk.to(device)
                B = x0.size(0)
                t = reflow_t_sample(B, device, 1e-4, grid=grid, grid_frac=a.reflow_t_grid_frac)
                tb = t.view(B, 1, 1, 1, 1)
                x_t = (1.0 - tb) * x0 + tb * x1
                target_v = x1 - x0

                opt_R.zero_grad(set_to_none=True)
                with autocast(device_type=device.type,
                              dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
                              enabled=use_amp):
                    v_pred = cond_flow(t=t, x=x_t, cond_known=ck, cond_mask=mk)
                    loss_rf = (v_pred - target_v).pow(2).mean()
                scaler_R.scale(loss_rf).backward()
                scaler_R.unscale_(opt_R)
                torch.nn.utils.clip_grad_norm_(cond_flow.parameters(), 5.0)
                scaler_R.step(opt_R)
                scaler_R.update()
                _update_ema(ema_flow, cond_flow, 0.99)
                rf_losses.append(float(loss_rf.item()))
                rf_step += 1
                if reflow_max_steps > 0 and rf_step >= reflow_max_steps:
                    break
            if reflow_max_steps > 0 and rf_step >= reflow_max_steps:
                break
        print(f"  [cond-reflow] steps={rf_step}, final_mse={np.mean(rf_losses[-10:]):.4f}")

    # ---- Export & round-trip load verification ----
    peak_gb = (torch.cuda.max_memory_allocated(device) / 1024 ** 3) if device.type == "cuda" else 0.0
    export_dir = a.output_dir / "export_cond"
    meta = {
        "base_ckpt": str(a.base_ckpt) if a.base_ckpt else "synthetic",
        "smoke_test": a.smoke_test,
        "fm_steps": step,
        "final_fm_loss": float(np.mean(fm_losses[-10:])) if fm_losses else float("nan"),
        "peak_memory_gb": round(peak_gb, 3),
        "inpaint_cond": True,
    }
    _save_export(export_dir, cond_flow, ema_flow, base_info, input_shape, meta)

    reloaded, rinfo = load_flow_from_checkpoint(export_dir / "ckpt_ema.pth", device=device)
    assert rinfo.get("inpaint_cond") is True, "Reloaded model missing inpaint_cond=True"
    # Verify both 1-ch unconditional call and inpaint_cond_rollout work on reloaded model
    xt = torch.randn((1, 1, min(16, crop_s), min(16, crop_s), min(16, crop_s)), device=device)
    mt = torch.zeros_like(xt); mt[:, :, : xt.shape[2] // 2] = 1.0
    with torch.no_grad():
        u_out = reloaded(t=torch.zeros(1, device=device), x=xt)
        c_out = inpaint_cond_rollout(reloaded, xt * mt, mt, torch.randn_like(xt), steps=2)
    assert torch.isfinite(u_out).all() and torch.isfinite(c_out).all()
    assert torch.allclose(c_out[:, :, : xt.shape[2] // 2], (xt * mt)[:, :, : xt.shape[2] // 2])
    print(f"[done] exported to {export_dir} | peak VRAM = {peak_gb:.2f} GB | reload & rollout verified")


if __name__ == "__main__":
    main()
