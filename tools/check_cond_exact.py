#!/usr/bin/env python3
"""Part B verification: bit-exact unconditional equivalence of the conditional U-Net (--cond).

Checks on the same noise and c, using midpoint-4 (8 network calls):
  (1) Old unconditional U-Net (use_cond=False);
  (2) New conditional U-Net (use_cond=True) loaded from the same base checkpoint,
      with gate=0 (cond_present=0, even with non-empty x_known and mask);
  (3) New conditional U-Net (use_cond=True) with an empty mask (m == 0 everywhere);
  (4) New conditional U-Net at step 0 (zero-init) with a non-empty mask and gate=1;
  (5) Mixed batch [uncond (gate=0), cond (gate=1)] AFTER perturbing conditioning
      weights to non-zero random values: sample 0 must STILL match (1) bit-for-bit
      while sample 1 must differ (> 0).

PASS ONLY IF max_abs_diff == 0.0 (exact bit-for-bit zero) for (1)=(2)=(3)=(4)
and mixed-batch sample 0, AND mixed-batch sample 1 changes when weights are non-zero.

Usage (workstation):
  python tools/check_cond_exact.py --ckpt outputs_bb/unet_base/cfm/p3D/export_e100/ckpt_ema.pth
"""
from __future__ import annotations

import argparse
import copy
import sys
from contextlib import nullcontext
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from flow_matching.models.backbones import build_flow, load_flow_from_checkpoint
from flow_matching.models.unet import load_base_into_cond_model


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Bit-exact unconditional equivalence check for --cond.")
    p.add_argument("--ckpt", default=None, help="Path to base checkpoint (export or ckpt_epoch_*.pth)")
    p.add_argument("--synthetic", action="store_true", help="Use random weights (for CPU testing)")
    p.add_argument("--size", type=int, default=64, help="Cube size (64 on GPU, 32 on CPU smoke)")
    p.add_argument("--steps", type=int, default=4, help="Midpoint steps (4 = 8 calls)")
    p.add_argument("--cond-mode", choices=["add", "spade"], default="add")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)


@torch.no_grad()
def rollout_mid(model, x0, steps, device, use_amp, *, x_known=None, cond_mask=None, cond_present=None):
    amp = (torch.autocast(device_type="cuda", dtype=torch.bfloat16)
           if (use_amp and device.type == "cuda") else nullcontext())
    cond_feats = None
    if getattr(model, "use_cond", False) and x_known is not None and cond_mask is not None:
        with amp:
            cond_feats = model.encode_cond(x_known, cond_mask, cond_present=cond_present)
    x = x0.float().clone()
    dt = 1.0 / float(steps)
    B = x.shape[0]
    for k in range(steps):
        t = torch.full((B,), k * dt, device=device, dtype=torch.float32)
        with amp:
            v1 = model(t=t, x=x, y=None, cond_feats=cond_feats).float() if cond_feats is not None else model(t=t, x=x, y=None).float()
        xm = x + 0.5 * dt * v1
        tm = torch.full((B,), (k + 0.5) * dt, device=device, dtype=torch.float32)
        with amp:
            v2 = model(t=tm, x=xm, y=None, cond_feats=cond_feats).float() if cond_feats is not None else model(t=tm, x=xm, y=None).float()
        x = x + dt * v2
    return x


def main(argv=None):
    args = parse_args(argv)
    device = torch.device(args.device)
    use_amp = not args.no_amp
    S = int(args.size)
    shape = (1, S, S, S)

    if not args.synthetic and not args.ckpt:
        sys.exit("ERROR: --ckpt is empty (is $CKPT_BASE set? run: source cond_ft_env.sh). "
                 "Pass --synthetic to test with random weights.")
    if args.synthetic:
        torch.manual_seed(args.seed)
        m_old = build_flow(shape, "unet_base", num_channels=48, num_res_blocks=2, use_checkpoint=False).to(device).eval()
        # A freshly constructed UNet has zero_module on self.out[-1]; perturb it so synthetic outputs are non-zero.
        with torch.no_grad():
            for p in m_old.out[-1].parameters():
                p.normal_(0.0, 0.05)
        sd = copy.deepcopy(m_old.state_dict())
    else:
        m_old, info = load_flow_from_checkpoint(args.ckpt, device=device, prefer_ema=True)
        sd = copy.deepcopy(m_old.state_dict())
        print(f"Loaded base checkpoint: {args.ckpt} ({info['weights']}, {info['parameters']/1e6:.2f}M params)")

    m_cond = build_flow(
        shape, "unet_base", num_channels=48, num_res_blocks=2, use_checkpoint=False,
        use_cond=True, cond_mode=args.cond_mode,
    ).to(device).eval()
    missing = load_base_into_cond_model(m_cond, sd, verbose=True)
    assert len(missing) > 0, "Expected new conditioning parameters to be reported as missing"
    n_cond_params = sum(p.numel() for n, p in m_cond.named_parameters() if n in m_cond.cond_parameter_names())
    print(f"Conditioning mode={args.cond_mode} | extra params={n_cond_params/1e6:.3f}M | missing keys={len(missing)}")

    # Deterministic noise + c + non-empty mask/known
    g = torch.Generator(device="cpu").manual_seed(args.seed + 42)
    x0 = (torch.randn((1, 1, S, S, S), generator=g) + 0.07).to(device)
    xk_nonempty = torch.where(torch.randn((1, 1, S, S, S), generator=g) < 0, -1.0, 1.0).to(device)
    m_nonempty = torch.zeros((1, 1, S, S, S), device=device)
    m_nonempty[:, :, : S // 2] = 1.0
    m_empty = torch.zeros((1, 1, S, S, S), device=device)

    # (1) Old unconditional code
    y1 = rollout_mid(m_old, x0, args.steps, device, use_amp)
    # (2) New --cond with gate = 0 (even with non-empty mask/known!)
    y2 = rollout_mid(m_cond, x0, args.steps, device, use_amp,
                     x_known=xk_nonempty, cond_mask=m_nonempty,
                     cond_present=torch.zeros(1, device=device))
    # (3) New --cond with empty mask (gate = 1)
    y3 = rollout_mid(m_cond, x0, args.steps, device, use_amp,
                     x_known=xk_nonempty, cond_mask=m_empty,
                     cond_present=torch.ones(1, device=device))
    # (4) Step-0 zero-init check: non-empty mask and gate = 1
    y4 = rollout_mid(m_cond, x0, args.steps, device, use_amp,
                     x_known=xk_nonempty, cond_mask=m_nonempty,
                     cond_present=torch.ones(1, device=device))

    d12 = float((y1 - y2).abs().max().item())
    d13 = float((y1 - y3).abs().max().item())
    d14 = float((y1 - y4).abs().max().item())

    # (5) Perturb conditioning weights to non-zero, test mixed batch [gate=0, gate=1]
    with torch.no_grad():
        for name, p in m_cond.named_parameters():
            if name in m_cond.cond_parameter_names():
                p.normal_(0.0, 0.05)
    # Verify encoder is truly skipped when gate=0 even with non-zero weights
    y2_nz = rollout_mid(m_cond, x0, args.steps, device, use_amp,
                        x_known=xk_nonempty, cond_mask=m_nonempty,
                        cond_present=torch.zeros(1, device=device))
    y3_nz = rollout_mid(m_cond, x0, args.steps, device, use_amp,
                        x_known=xk_nonempty, cond_mask=m_empty,
                        cond_present=torch.ones(1, device=device))
    # Mixed batch [x0, x0] with cond_present = [0, 1]
    x0_mix = torch.cat([x0, x0], dim=0)
    xk_mix = torch.cat([xk_nonempty, xk_nonempty], dim=0)
    m_mix = torch.cat([m_nonempty, m_nonempty], dim=0)
    p_mix = torch.tensor([0.0, 1.0], device=device)
    y_mix = rollout_mid(m_cond, x0_mix, args.steps, device, use_amp,
                        x_known=xk_mix, cond_mask=m_mix, cond_present=p_mix)
    # Compare single-batch old on [x0, x0] vs y_mix[0] to exclude batch-size cuDNN kernel drift
    y1_b2 = rollout_mid(m_old, x0_mix, args.steps, device, use_amp)

    d12_nz = float((y1 - y2_nz).abs().max().item())
    d13_nz = float((y1 - y3_nz).abs().max().item())
    d_mix_uncond = float((y1_b2[0] - y_mix[0]).abs().max().item())
    d_mix_cond = float((y1_b2[1] - y_mix[1]).abs().max().item())

    checks = [
        ("(1) old vs (2) cond gate=0 (zero-init)", d12 == 0.0, f"max_diff={d12:.3e}"),
        ("(1) old vs (3) cond empty mask (zero-init)", d13 == 0.0, f"max_diff={d13:.3e}"),
        ("(1) old vs (4) cond non-empty mask (zero-init)", d14 == 0.0, f"max_diff={d14:.3e}"),
        ("(1) old vs cond gate=0 (non-zero cond weights)", d12_nz == 0.0, f"max_diff={d12_nz:.3e}"),
        ("(1) old vs cond empty mask (non-zero cond weights)", d13_nz == 0.0, f"max_diff={d13_nz:.3e}"),
        ("mixed batch sample 0 (gate=0, non-zero weights)", d_mix_uncond == 0.0, f"max_diff={d_mix_uncond:.3e}"),
        ("mixed batch sample 1 (gate=1, non-zero weights) changes", d_mix_cond > 1e-5, f"max_diff={d_mix_cond:.3e}"),
    ]

    all_pass = True
    for desc, ok, detail in checks:
        tag = "PASS" if ok else "FAIL"
        if not ok:
            all_pass = False
        print(f"  [{tag}] {desc:52s} | {detail}")

    print(f"\nOVERALL: {'PASS' if all_pass else 'FAIL'}")
    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
