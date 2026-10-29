#!/usr/bin/env python
"""Print the train.py command for one arm with the base run's exact settings.

The protocol requires every arm to be trained exactly like the base model
(discriminator, losses, unroll, epochs, reflow schedule, sampler). This reads
the settings saved in a base checkpoint (a full ckpt_epoch_*.pth of the base
run, which stores ``args``), keeps the fields train.py still accepts, sets the
arm's backbone fields from arms.py, and prints the command. Only values that
differ from train.py's defaults are printed, plus every field of the arm, so
the command stays short and the arm is explicit.

    python backbone_study/train_command.py --base-ckpt <base run>/ckpt_epoch_0090.pth \
        --arm C_convnext_v2 --output-dir outputs_backbones/convnext_v2 --exp carbonate_convnext_v2

Check the printed command against the base run's log before starting: the
checkpoint records the final settings, not changes made between resumes.
"""
from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backbone_study.arms import ARMS  # noqa: E402

# Never copied from the base run: they name the run or the machine, or are set by the arm.
RUN_FIELDS = {"output_dir", "exp", "resume", "do_sample"}


def script_argument_defaults(train_py: Path) -> dict:
    """Field -> default of train.ScriptArguments, read with ast (no import of train.py and its deps)."""
    tree = ast.parse(train_py.read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "ScriptArguments")
    out = {}
    for node in cls.body:
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            try:
                out[node.target.id] = ast.literal_eval(node.value) if node.value is not None else None
            except ValueError:
                out[node.target.id] = "<expr>"
    return out


def cli_value(v):
    if isinstance(v, bool):
        return str(v)
    if isinstance(v, (tuple, list)):
        return " ".join(str(x) for x in v)
    if v == "":
        return '""'
    s = str(v)
    return f'"{s}"' if any(c in s for c in " ;&|") else s


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-ckpt", required=True, help="full checkpoint of the base run (with saved args)")
    ap.add_argument("--arm", required=True, choices=list(ARMS))
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--exp", required=True)
    ap.add_argument("--data-root", default=None, help="override the saved data_root (other machine)")
    ap.add_argument("--shell", choices=["bash", "powershell", "cmd"], default="bash")
    a = ap.parse_args(argv)

    import torch
    obj = torch.load(a.base_ckpt, map_location="cpu", weights_only=False)
    saved = obj.get("args") if isinstance(obj, dict) else None
    if not saved:
        sys.exit(f"{a.base_ckpt} has no saved args (a bare state dict?); use a full ckpt_epoch_*.pth")
    saved = saved if isinstance(saved, dict) else vars(saved)
    if saved.get("backbone", "unet_base") != "unet_base":
        print(f"# warning: the base checkpoint's backbone is {saved.get('backbone')!r}", file=sys.stderr)

    defaults = script_argument_defaults(ROOT / "train.py")
    unknown = sorted(k for k in saved if k not in defaults)
    args = {k: v for k, v in saved.items() if k in defaults and k not in RUN_FIELDS}
    for k in [k for k in args if k == "backbone" or k.startswith(("bb_", "cnx_"))]:
        args.pop(k)
    args.update(ARMS[a.arm]["train_args"])
    if a.data_root:
        args["data_root"] = a.data_root
    args.update({"output_dir": a.output_dir, "exp": a.exp})

    parts = []
    for k in sorted(args, key=lambda k: list(defaults).index(k)):
        v = args[k]
        if k in ("output_dir", "exp") or k in ARMS[a.arm]["train_args"] or v != defaults.get(k):
            if isinstance(v, (tuple, list)):
                print(f"# note: --{k} is a tuple; check `python train.py --help` for its syntax", file=sys.stderr)
            parts.append(f"--{k} {cli_value(v)}")
    cont = {"bash": " \\", "powershell": " `", "cmd": " ^"}[a.shell]
    print(f"python train.py{cont}")
    print(f"{cont}\n".join(f"    {p}" for p in parts))
    print(f"# {ARMS[a.arm]['label']}: {ARMS[a.arm]['note']}", file=sys.stderr)
    if unknown:
        print(f"# saved fields train.py no longer has (dropped): {', '.join(unknown)}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
