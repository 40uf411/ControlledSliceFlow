#!/usr/bin/env python
"""Export the weights of one epoch checkpoint for sampling.

    python backbone_study/export_weights.py \
        --ckpt outputs_bb/unet_base/cfm/p3D/ckpt_epoch_0060.pth --dest outputs_bb/unet_base/e60

Writes into --dest:
    ckpt.pth       trained weights (model_state_dict): what the runbook compares
    ckpt_ema.pth   EMA weights (ema_state_dict)
    backbone.json  backbone and sigma_dc, so the loaders build the right network
    export.json    source checkpoint, its sha256, epoch, phase, global step

Taken from ckpt_epoch_XXXX.pth, not from the rolling ckpt.pth, so the exported
weights are those of that epoch even if the run went on or was resumed.
Both files are loaded back and run once on a small input before the script returns.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flow_matching.models.backbones import load_flow_from_checkpoint, write_backbone_json  # noqa: E402


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", type=Path, required=True, help="a full ckpt_epoch_XXXX.pth")
    ap.add_argument("--dest", type=Path, required=True)
    ap.add_argument("--force", action="store_true", help="overwrite an existing export")
    a = ap.parse_args(argv)

    if (a.dest / "ckpt.pth").exists() and not a.force:
        print(f"{a.dest / 'ckpt.pth'} exists, kept (--force to overwrite)")
        return
    obj = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    for key in ("model_state_dict", "ema_state_dict", "args", "input_shape"):
        if obj.get(key) is None:
            sys.exit(f"{a.ckpt}: no '{key}'; pass a full ckpt_epoch_XXXX.pth")
    args = obj["args"] if isinstance(obj["args"], dict) else vars(obj["args"])
    epoch, phase = obj.get("epoch"), obj.get("phase")
    if phase not in (None, "reflow"):
        print(f"note: epoch {epoch} ends a '{phase}' epoch, not a reflow block")

    a.dest.mkdir(parents=True, exist_ok=True)
    torch.save(obj["model_state_dict"], a.dest / "ckpt.pth")
    torch.save(obj["ema_state_dict"], a.dest / "ckpt_ema.pth")
    write_backbone_json(a.dest / "backbone.json", args, obj["input_shape"])
    meta = {"source": str(a.ckpt.resolve()), "source_sha256": sha256(a.ckpt), "epoch": epoch, "phase": phase,
            "global_step": obj.get("global_step"), "backbone": args.get("backbone", "unet_base"),
            "sigma_dc": args.get("sigma_dc"), "ckpt.pth": "model_state_dict (trained)",
            "ckpt_ema.pth": "ema_state_dict"}
    (a.dest / "export.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    del obj

    x, t = torch.randn(1, 1, 16, 16, 16), torch.full((1,), 0.5)
    for name in ("ckpt.pth", "ckpt_ema.pth"):
        model, info = load_flow_from_checkpoint(a.dest / name)
        with torch.no_grad():
            out = model(t=t, x=x, y=None)
        assert out.shape == x.shape and torch.isfinite(out).all(), name
    print(f"exported epoch {epoch} ({phase}) of {info['backbone']}, {info['parameters'] / 1e6:.2f}M parameters, "
          f"sigma_dc {info['ckpt_sigma_dc']} -> {a.dest}")


if __name__ == "__main__":
    main()
