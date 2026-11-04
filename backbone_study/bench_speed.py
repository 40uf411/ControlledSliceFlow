#!/usr/bin/env python
"""Training-speed check for the backbones on the GPU (a few minutes).

1. Depthwise 3D convolution alone, at arm C's four level shapes: which kernel
   PyTorch selects and how long forward + backward take, for kernel 7 / 5 / 3,
   contiguous vs channels-last memory layout vs FFT (same maths, cuFFT), bf16
   autocast as in training.
2. One training-like generator step per arm: 8-step Euler unroll with gradients
   through every step, gradient checkpointing, bf16 autocast, batch 6 at 64^3,
   then backward. This is the bulk of an adversarial step in train.py (the
   critic and the slicing are small next to it). Arm C is timed with and without
   the channels-last depthwise path and with the FFT path, each with
   cudnn.benchmark off and on.

    python backbone_study/bench_speed.py                      # everything
    python backbone_study/bench_speed.py --arms A C --skip-conv
    python backbone_study/bench_speed.py --out runs/bench_speed.json

Read: the "ms" columns; the ratio C / A per training step is what sets the
run length (A: about 7 s per adversarial step in train.py).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backbone_study.arms import ARMS, arm_kwargs  # noqa: E402
from flow_matching.models.backbones import build_flow, fft_depthwise_conv3d  # noqa: E402

ARM_KEYS = {"A": "A_unet_base", "B": "B_unet_local", "C": "C_convnext_v2"}


def sync():
    torch.cuda.synchronize()


def backend_name(x, w, padding, groups):
    try:
        return str(torch._C._select_conv_backend(x, w, None, [1, 1, 1], [padding] * 3, [1, 1, 1],
                                                  False, [0, 0, 0], groups)).split(".")[-1]
    except Exception as e:  # noqa: BLE001
        return f"n/a ({type(e).__name__})"


def time_fn(fn, warmup=2, repeat=5):
    for _ in range(warmup):
        fn()
    sync()
    ts = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        sync()
        ts.append(1000 * (time.perf_counter() - t0))
    ts.sort()
    return ts[len(ts) // 2]


def bench_conv(batch, rows):
    print("\n== Depthwise 3D convolution, forward + backward, bf16 autocast ==")
    print(f"{'C x S^3':>12} {'k':>2} {'layout':>13} {'backend':>18} {'ms':>9}")
    for ch, size in ((48, 64), (96, 32), (192, 16), (384, 8)):
        for k in (7, 5, 3):
            conv = torch.nn.Conv3d(ch, ch, k, padding=k // 2, groups=ch).cuda()
            for layout in ("contiguous", "channels_last", "fft"):
                x = torch.randn(batch, ch, size, size, size, device="cuda")
                if layout == "channels_last":
                    x = x.contiguous(memory_format=torch.channels_last_3d)
                x.requires_grad_(True)
                if layout == "fft":
                    be = "cuFFT (float32)"
                else:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        be = backend_name(x.to(torch.bfloat16), conv.weight.to(torch.bfloat16), k // 2, ch)

                def step():
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        if layout == "fft":
                            y = fft_depthwise_conv3d(x, conv.weight, conv.bias)
                        else:
                            y = conv(x)
                    y.float().square().mean().backward()

                try:
                    ms = time_fn(step)
                except RuntimeError as e:
                    ms = float("nan")
                    be += f" ({str(e).splitlines()[0][:40]})"
                print(f"{ch:>5} x {size:>3}^3 {k:>2} {layout:>13} {be:>18} {ms:>9.1f}")
                rows.append({"part": "conv", "channels": ch, "size": size, "kernel": k, "layout": layout,
                             "backend": be, "ms_fwd_bwd": ms})
                del x
            del conv
            torch.cuda.empty_cache()


def bench_step(arm_letters, batch, size, unroll, repeat, rows, only=None):
    print(f"\n== Training-like generator step: {unroll}-step unroll, batch {batch}, {size}^3, "
          f"bf16, checkpointing ==")
    print(f"{'arm':>22} {'cudnn.bench':>11} {'ms':>9} {'GB':>6}")
    variants = []
    for a in arm_letters:
        if a == "C":
            variants += [("C", "cl", "C channels-last"), ("C", "fft", "C FFT depthwise"),
                         ("C", "contig", "C contiguous (as run)"),
                         ("C", "skip", "C, depthwise removed")]   # timing floor: what no kernel can beat
        else:
            variants.append((a, None, ARMS[ARM_KEYS[a]]["label"]))
    if only:
        variants = [v for v in variants if any(v[2].startswith(o) for o in only)]
    for letter, cl, label in variants:
        kw = arm_kwargs(ARM_KEYS[letter], use_checkpoint=True)
        bb = kw.pop("backbone")
        model = build_flow((1, 64, 64, 64), bb, **kw).cuda().train()
        if cl is not None:
            for m in model.modules():
                if hasattr(m, "channels_last"):
                    m.channels_last = (cl == "cl")
                    m.dw_impl = "fft" if cl == "fft" else "conv"
                    if cl == "skip":           # timing only: the block's depthwise conv costs nothing
                        m.dwconv = torch.nn.Identity()
        with torch.no_grad():   # untrained heads are zero: give the net a real output
            for p in model.parameters():
                p.add_(torch.randn_like(p) * 0.02)
        for bench in (False, True):
            torch.backends.cudnn.benchmark = bench
            x0 = torch.randn(batch, 1, size, size, size, device="cuda")

            def step():
                z = x0
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    for k in range(unroll):
                        t = torch.full((batch,), k / unroll, device="cuda")
                        z = z + model(t=t, x=z, y=None) / unroll
                z.float().square().mean().backward()
                model.zero_grad(set_to_none=True)

            torch.cuda.reset_peak_memory_stats()
            try:
                ms = time_fn(step, warmup=1, repeat=repeat)
                gb = torch.cuda.max_memory_allocated() / 2 ** 30
            except RuntimeError as e:
                ms, gb = float("nan"), float("nan")
                print(f"  {label}: {str(e).splitlines()[0][:80]}")
            print(f"{label:>22} {str(bench):>11} {ms:>9.0f} {gb:>6.1f}")
            rows.append({"part": "step", "arm": label, "cudnn_benchmark": bench, "ms": ms, "peak_gb": gb,
                         "batch": batch, "size": size, "unroll": unroll})
            torch.cuda.empty_cache()
        del model
        torch.cuda.empty_cache()
    torch.backends.cudnn.benchmark = False


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arms", nargs="+", default=["A", "C"], choices=["A", "B", "C"])
    ap.add_argument("--only", nargs="+", default=None,
                    help="step variants to run, by label prefix, e.g. --only 'C FFT' 'C, depthwise'")
    ap.add_argument("--batch", type=int, default=6)
    ap.add_argument("--size", type=int, default=64)
    ap.add_argument("--unroll", type=int, default=8)
    ap.add_argument("--repeat", type=int, default=2)
    ap.add_argument("--skip-conv", action="store_true")
    ap.add_argument("--skip-step", action="store_true")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    if not torch.cuda.is_available():
        sys.exit("needs a CUDA GPU")
    print(f"torch {torch.__version__}, CUDA {torch.version.cuda}, cuDNN {torch.backends.cudnn.version()}, "
          f"{torch.cuda.get_device_name(0)}")
    rows = []
    if not a.skip_conv:
        bench_conv(a.batch, rows)
    if not a.skip_step:
        bench_step(a.arms, a.batch, a.size, a.unroll, a.repeat, rows, only=a.only)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(rows, indent=1))
        print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
