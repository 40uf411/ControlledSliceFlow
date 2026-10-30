#!/usr/bin/env python
"""Print the train.py (or reflow.py) command for one arm with the base run's exact settings.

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

Study protocol: every arm, A included, trains 100 epochs straight (PROTOCOL in
arms.py: 5 cycles of 10 adversarial + 10 reflow epochs), printed explicitly.

--stage reflow is kept only to reproduce the OLD base E100, which was E90 plus
10 epochs of the standalone reflow.py, which
differs from the cycle's built-in reflow block (it starts the trainable model
from the EMA weights, and the EMA restarts there). To give an arm the same last
step, print the reflow.py command from one of the base run's reflow checkpoints
(reflow_ckpt_epoch_*.pth, which store the reflow settings) and point it at the
arm's E90:

    python backbone_study/train_command.py --stage reflow \
        --base-ckpt <base>/reflow_e90_to_e100/cfm/p3D/reflow_ckpt_epoch_0010.pth \
        --reflow-from outputs_bb/convnext_v2/cfm/p3D/ckpt_epoch_0090.pth \
        --arm C_convnext_v2 --output-dir outputs_bb/convnext_v2_e100 --exp carbonate_convnext_v2_e100

reflow.py reads the backbone from the checkpoint it starts from, so no backbone
flag is printed for this stage.
"""
from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from backbone_study.arms import ARMS, PROTOCOL  # noqa: E402

# Never copied from the base run: they name the run or the machine, or are set by the arm.
RUN_FIELDS = {"output_dir", "exp", "resume", "do_sample", "reflow_ckpt"}


def script_argument_defaults(py: Path, cls_name: str = "ScriptArguments") -> dict:
    """Field -> default of a dataclass in a script, read with ast (no import of train.py and its deps)."""
    tree = ast.parse(py.read_text(encoding="utf-8"))
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls_name)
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
    ap.add_argument("--stage", choices=["train", "reflow"], default="train")
    ap.add_argument("--base-ckpt", required=True,
                    help="train: a full ckpt_epoch_*.pth of the base run; reflow: a reflow_ckpt_epoch_*.pth of "
                         "the base run's E90 -> E100 reflow (both store their args)")
    ap.add_argument("--reflow-from", default=None, help="reflow stage: the arm's ckpt_epoch_0090.pth")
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
    script = "train.py"
    if a.stage == "reflow":
        if not a.reflow_from:
            sys.exit("--stage reflow needs --reflow-from <the arm's ckpt_epoch_0090.pth>")
        if "reflow_epoch" not in obj and "source_ckpt" not in obj:
            print(f"# warning: {a.base_ckpt} does not look like a reflow.py checkpoint", file=sys.stderr)
        defaults.update(script_argument_defaults(ROOT / "reflow.py", "ReflowArguments"))
        script = "reflow.py"
    unknown = sorted(k for k in saved if k not in defaults)
    args = {k: v for k, v in saved.items() if k in defaults and k not in RUN_FIELDS}
    for k in [k for k in args if k == "backbone" or k.startswith(("bb_", "cnx_"))]:
        args.pop(k)
    if a.stage == "train" and "r_lazy_scale" not in saved:
        # Runs before 30 Oct 2026 applied R1/R2 every r1_every steps WITHOUT scaling by
        # r1_every; with the scaling now on, divide their gammas to keep the same strength.
        every = max(1, int(saved.get("r1_every", 4)))
        for k in ("r1_gamma", "r2_gamma"):
            if k in args:
                print(f"# {k}: {args[k]} without lazy scaling = {args[k] / every:g} with it "
                      f"(same effective strength)", file=sys.stderr)
                args[k] = args[k] / every
    if a.stage == "train":
        changed = {k: (args.get(k), v) for k, v in PROTOCOL.items() if args.get(k) != v}
        if changed:
            print("# set by the study protocol (base run had): "
                  + ", ".join(f"{k}={v} ({old})" for k, (old, v) in changed.items()), file=sys.stderr)
        args.update(PROTOCOL)
        args.update(ARMS[a.arm]["train_args"])
    else:
        args["reflow_ckpt"] = a.reflow_from
    if a.data_root:
        args["data_root"] = a.data_root
    args.update({"output_dir": a.output_dir, "exp": a.exp})
    arm_fields = {**PROTOCOL, **ARMS[a.arm]["train_args"]} if a.stage == "train" else {}

    parts = []
    for k in sorted(args, key=lambda k: list(defaults).index(k)):
        v = args[k]
        if k in ("output_dir", "exp", "reflow_ckpt", "r1_gamma", "r2_gamma") or k in arm_fields \
                or v != defaults.get(k):
            if isinstance(v, (tuple, list)):
                print(f"# note: --{k} is a tuple; check `python {script} --help` for its syntax", file=sys.stderr)
            parts.append(f"--{k} {cli_value(v)}")
    cont = {"bash": " \\", "powershell": " `", "cmd": " ^"}[a.shell]
    print(f"python {script}{cont}")
    print(f"{cont}\n".join(f"    {p}" for p in parts))
    print(f"# {ARMS[a.arm]['label']}: {ARMS[a.arm]['note']}", file=sys.stderr)
    if unknown:
        print(f"# saved fields {script} no longer has (dropped): {', '.join(unknown)}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
