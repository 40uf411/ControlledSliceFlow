# =====================================================================
# distill_run.py  --  Few-step DISTILLATION of a trained flow-matching model.
#
# Goal: train a STUDENT so that a cheap K-step rollout (default Euler-K, small K)
# lands on the SAME endpoint the TEACHER produces with the full midpoint-64
# sampler. After reflow the trajectories are nearly straight, so a 1-4 step
# student should reproduce the 128-NFE teacher at a fraction of the cost.
#
# Objective (endpoint distillation):
#     min_theta  || rollout_student_K(x0; theta) - x1_teacher ||^2
# where x1_teacher = teacher's midpoint-64 endpoint for the SAME x0, and x0 is
# drawn from the DEPLOYMENT prior  x0 = eps + c  (sigma_dc, scalar OR spatial).
#
# WHY the prior matters (this was a latent bug in the standalone reflow runner,
# whose eval sampling used plain randn): the student must be distilled on the
# exact input distribution it will be sampled with. If you deploy with c but
# distill on plain noise, the student is optimized for the wrong inputs. This
# script therefore builds the buffer AND (optionally) the student rollout from
# sample_prior_dc with the same sigma_dc you deploy.
#
# Reuses the teacher buffer machinery from the training module (single source of
# truth). The student rollout is a short, differentiable Euler/midpoint loop
# defined here (training-time, gradients ON), distinct from the no-grad sampler.
#
# Usage:
#   REFLOW_TRAIN_MODULE=exp_b1_train_v2 python distill_run.py \
#       --distill_ckpt outputs/cfm/p3D/reflow_final_ema.pth \
#       --distill_epochs 10 --student_steps 4 --student_method euler \
#       --sigma_dc 0.12 --exp distill_euler4
# =====================================================================

from __future__ import annotations

import os
import copy
import importlib
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import torch
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from transformers import HfArgumentParser

TRAIN_MODULE = os.environ.get("REFLOW_TRAIN_MODULE", "train")
T = importlib.import_module(TRAIN_MODULE)

ScriptArguments = T.ScriptArguments
UNetModel = T.UNetModel
set_seed = T.set_seed
model_size_summary = T.model_size_summary
update_ema = T.update_ema
rollout_ode_midpoint = T.rollout_ode_midpoint
generate_reflow_buffer = T.generate_reflow_buffer          # builds (x0, x1_teacher), eps+c prior
_ReflowBufferDataset = T._ReflowBufferDataset
save_three_plane_figure = T.save_three_plane_figure
sample_prior_dc = T.sample_prior_dc

import comet_ml  # noqa: E402
std_tqdm = T.std_tqdm
tqdm = partial(std_tqdm, dynamic_ncols=True)


@dataclass
class DistillArguments(ScriptArguments):
    distill_ckpt: str = ""                  # teacher checkpoint (required)
    distill_epochs: int = 10
    student_steps: int = 4                  # K: student rollout steps (cheap)
    student_method: str = "euler"           # "euler" (1 NFE/step) or "midpoint" (2)
    distill_buffer_dir: str = "distill_buffer"
    distill_save_every: int = 2
    distill_lr: float = 1e-4
    distill_init_from_ema: bool = True
    # optional: also regress the per-step velocity toward (x1-x0) (light reflow
    # term) to keep the field straight while the endpoint loss pulls the student.
    distill_lambda_vel: float = 0.0


def _load_state_dicts(ckpt_path: Path, device):
    obj = torch.load(ckpt_path, map_location=device)
    if isinstance(obj, dict) and ("model_state_dict" in obj or "state_dict" in obj):
        model_sd = obj.get("model_state_dict", obj.get("state_dict"))
        ema_sd = obj.get("ema_state_dict", model_sd)
        return model_sd, ema_sd, obj.get("input_shape", None)
    return obj, obj, None


def student_rollout(flow, x0, steps, method):
    """Differentiable K-step rollout from t=0 to t=1 (gradients ON). Mirrors the
    inference sampler's integrator but short and backprop-able for distillation."""
    x = x0
    dt = 1.0 / steps
    for k in range(steps):
        t0 = torch.full((x.shape[0],), k * dt, device=x.device, dtype=torch.float32)
        v0 = flow(t=t0, x=x, y=None)
        if method == "midpoint":
            t_mid = torch.full((x.shape[0],), (k + 0.5) * dt, device=x.device, dtype=torch.float32)
            x_mid = x + 0.5 * dt * v0
            v = flow(t=t_mid, x=x_mid, y=None)
        else:  # euler
            v = v0
        x = x + dt * v
    return x


def distill_epoch(args, student, student_ema, opt, scaler, buffer_dir, device, experiment, gstep):
    ds = _ReflowBufferDataset(buffer_dir)
    loader = DataLoader(ds, batch_size=args.reflow_batch_size, shuffle=True,
                        drop_last=True, num_workers=0, pin_memory=(device.type == "cuda"))
    student.train()
    pbar = tqdm(loader, desc="  distill", leave=False)
    for x0, x1 in pbar:
        x0 = x0.to(device, non_blocking=True)
        x1 = x1.to(device, non_blocking=True)   # teacher's full-NFE endpoint
        opt.zero_grad(set_to_none=True)
        with autocast(device_type=device.type,
                      dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
                      enabled=(args.use_amp and device.type == "cuda")):
            x1_hat = student_rollout(student, x0, args.student_steps, args.student_method)
            loss_endpoint = (x1_hat - x1).pow(2).mean()
            loss = loss_endpoint
            if args.distill_lambda_vel > 0.0:
                # light straightness anchor: single-eval velocity toward (x1-x0)
                t = torch.rand(x0.size(0), device=device) * 0.998 + 0.001
                t_b = t.view(-1, 1, 1, 1, 1)
                x_t = (1 - t_b) * x0 + t_b * x1
                v_pred = student(t=t, x=x_t, y=None)
                loss = loss + args.distill_lambda_vel * (v_pred - (x1 - x0)).pow(2).mean()
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(student.parameters(), max_norm=args.grad_clip_G)
        scaler.step(opt); scaler.update()
        if gstep >= args.ema_start_step:
            update_ema(student_ema, student, args.ema_decay)
        experiment.log_metrics({"distill/loss": float(loss.item()),
                                "distill/endpoint_mse": float(loss_endpoint.item())}, step=gstep)
        pbar.set_postfix({"mse": f"{loss_endpoint.item():.4f}"})
        gstep += 1
    return gstep


def distill_run(args: DistillArguments):
    assert args.distill_ckpt, "--distill_ckpt is required"
    ckpt_path = Path(args.distill_ckpt)
    assert ckpt_path.is_file(), f"checkpoint not found: {ckpt_path}"

    experiment = comet_ml.Experiment(project_name=os.environ.get("COMET_PROJECT"),
                                     workspace=os.environ.get("COMET_WORKSPACE"))
    experiment.log_parameters(vars(args)); experiment.set_name(args.exp)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(args.seed)
    output_dir = Path(args.output_dir) / "cfm" / args.dataset
    fig_dir = output_dir / "figs"; output_dir.mkdir(parents=True, exist_ok=True); fig_dir.mkdir(parents=True, exist_ok=True)
    buffer_dir = output_dir / args.distill_buffer_dir

    model_sd, ema_sd, ckpt_shape = _load_state_dicts(ckpt_path, device)
    input_shape = tuple(ckpt_shape) if ckpt_shape is not None else (1, args.volume_size, args.volume_size, args.volume_size)
    print(f"Teacher: {ckpt_path.name}  input_shape={input_shape}  sigma_dc={args.sigma_dc}  "
          f"student={args.student_method}-{args.student_steps}")

    def _build(use_ckpt):
        return UNetModel(input_shape, num_channels=args.unet_num_channels,
                         num_res_blocks=args.unet_num_res_blocks, num_classes=1,
                         class_cond=False, dims=3, attention_resolutions="999999",
                         use_checkpoint=use_ckpt, use_fp16=False, dropout=0.0,
                         resblock_updown=False, use_scale_shift_norm=False).to(device)

    teacher = _build(False)                       # frozen, full-NFE source of x1
    student = _build(args.unet_use_checkpoint)    # trainable few-step model
    student_ema = _build(False)

    teacher.load_state_dict(ema_sd, strict=True); teacher.requires_grad_(False); teacher.eval()
    init_sd = ema_sd if args.distill_init_from_ema else model_sd
    student.load_state_dict(init_sd, strict=True)        # warm-start from teacher
    student_ema.load_state_dict(init_sd, strict=True)
    student_ema.requires_grad_(False); student_ema.eval()
    model_size_summary(student)

    opt = torch.optim.AdamW(student.parameters(), lr=args.distill_lr, betas=(0.9, 0.99))
    scaler = GradScaler("cuda", enabled=(args.use_amp and device.type == "cuda"))

    # Teacher buffer: (x0 = eps + c, x1 = teacher midpoint-64 endpoint). Uses the
    # SAME prior we deploy, so the student is distilled on the right inputs.
    print(f"Building teacher buffer ({args.reflow_buffer_size} pairs, eps+c prior)...")
    n_shards = generate_reflow_buffer(args, teacher, input_shape, device, buffer_dir)
    print(f"  wrote {n_shards} shards")

    def _save_fig(tag):
        with torch.no_grad():
            x0, _ = sample_prior_dc(1, input_shape, device, args.sigma_dc)
            v = student_rollout(student_ema, x0, args.student_steps, args.student_method)
        save_three_plane_figure(v[0].cpu(), fig_dir / f"distill_{tag}.png", normalize=True,
                                title=f"distill {tag} | student {args.student_method}-{args.student_steps}")
        try: experiment.log_image(str(fig_dir / f"distill_{tag}.png"), name=f"distill_{tag}_{args.exp}")
        except Exception: pass

    _save_fig("epoch00_pre")
    gstep = 0
    refresh = max(1, args.reflow_buffer_refresh_epochs)
    for ep in range(1, args.distill_epochs + 1):
        if ep > 1 and ((ep - 1) % refresh == 0):
            # refresh teacher buffer from the FROZEN teacher (teacher never moves
            # in distillation -- the target is fixed, unlike reflow).
            print(f"[distill epoch {ep}] refreshing teacher buffer...")
            n_shards = generate_reflow_buffer(args, teacher, input_shape, device, buffer_dir)
        gstep = distill_epoch(args, student, student_ema, opt, scaler, buffer_dir, device, experiment, gstep)
        _save_fig(f"epoch{ep:02d}")
        if args.distill_save_every > 0 and (ep % args.distill_save_every == 0):
            torch.save({"distill_epoch": ep, "global_step": gstep,
                        "model_state_dict": student.state_dict(),
                        "ema_state_dict": student_ema.state_dict(),
                        "args": vars(args), "input_shape": tuple(input_shape),
                        "teacher_ckpt": str(ckpt_path),
                        "student_method": args.student_method, "student_steps": args.student_steps},
                       output_dir / f"distill_ckpt_epoch_{ep:04d}.pth")
            torch.save(student_ema.state_dict(), output_dir / "distill_final_ema.pth")
            print(f"  saved distill_ckpt_epoch_{ep:04d}.pth")

    torch.save(student_ema.state_dict(), output_dir / "distill_final_ema.pth")
    print(f"Distillation done. Student in {output_dir}/distill_final_ema.pth")
    print(f"Sample it at {args.student_method}-{args.student_steps} "
          f"(NFE={args.student_steps*(2 if args.student_method=='midpoint' else 1)}).")


if __name__ == "__main__":
    parser = HfArgumentParser(DistillArguments)
    dargs, *_ = parser.parse_args_into_dataclasses()
    distill_run(dargs)
