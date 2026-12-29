#!/usr/bin/env python
"""Rebuild a run's exact training command from its checkpoint, to resume it unchanged.

Every setting the run was trained with is stored in ckpt_epoch_XXXX.pth ("args"). This script
reads them, checks them against train.py's current ScriptArguments, and prints a command that
resumes with all of them, changing only what you ask for (by default: resume, seed, save_every,
do_sample). Run from the repo root (it imports train.py):

    python make_resume_command.py --ckpt outputs_bb/unet_base/cfm/p3D/ckpt_epoch_0060.pth \\
        --seed 61 --save-every 10 > resume_unet_base.sh
    bash resume_unet_base.sh

Also printed (to the terminal, not into the .sh):
  - settings the run used that differ from train.py's defaults: a command that leaves them out
    trains with the defaults instead;
  - saved settings train.py no longer knows (dropped) and train.py settings the checkpoint does
    not have (they take the default; check that none of them changes the protocol).
"""
from __future__ import annotations

import argparse
import dataclasses
import shlex
import sys
from pathlib import Path


def fmt(v):
    if isinstance(v, bool):
        return ["True" if v else "False"]
    if isinstance(v, (list, tuple)):
        return [str(x) for x in v]
    if v == "":
        return ["''"]
    return [shlex.quote(str(v))]


def default_of(f):
    if f.default is not dataclasses.MISSING:
        return f.default
    if f.default_factory is not dataclasses.MISSING:  # type: ignore[attr-defined]
        return f.default_factory()                     # type: ignore[misc]
    return dataclasses.MISSING


def same(a, b):
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return list(a) == list(b)
    try:
        return a == b or (isinstance(a, (int, float)) and isinstance(b, (int, float)) and float(a) == float(b))
    except Exception:
        return False


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, help="the full checkpoint to resume from (ckpt_epoch_XXXX.pth)")
    ap.add_argument("--seed", type=int, help="new seed (default: keep the run's); a resume restarts the RNG")
    ap.add_argument("--save-every", type=int, default=10, help="full checkpoint every N epochs")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="other changes (avoid: they change the protocol)")
    ap.add_argument("--train-module", default="train")
    ap.add_argument("--log", help="log file (default: train_resume_<exp>_e<epoch>.log)")
    a = ap.parse_args()

    import torch
    obj = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    if not isinstance(obj, dict) or "args" not in obj:
        sys.exit(f"{a.ckpt}: no saved args (not a full training checkpoint)")
    saved = obj["args"] if isinstance(obj["args"], dict) else vars(obj["args"])

    sys.path.insert(0, str(Path.cwd()))
    T = __import__(a.train_module)
    fields = {f.name: f for f in dataclasses.fields(T.ScriptArguments)}
    if "resume" not in fields:
        sys.exit(f"{a.train_module}.ScriptArguments has no 'resume' field; resume-like fields: "
                 f"{[k for k in fields if 'resume' in k]}")

    over = {"resume": True, "do_sample": False, "save_every": a.save_every}
    if a.seed is not None:
        over["seed"] = a.seed
    for kv in a.set:
        k, _, v = kv.partition("=")
        if k not in fields:
            sys.exit(f"--set {k}: not a train.py setting")
        over[k] = v

    unknown = sorted(k for k in saved if k not in fields)
    missing = sorted(k for k in fields if k not in saved and k not in over)
    differs = []
    tokens = []
    for k, f in fields.items():
        if k not in saved and k not in over:
            continue
        v = over.get(k, saved.get(k))
        d = default_of(f)
        if k in saved and k not in over and d is not dataclasses.MISSING and not same(saved[k], d):
            differs.append((k, saved[k], d))
        if k not in over and d is not dataclasses.MISSING and same(v, d):
            continue          # equal to train.py's default: leave it out (avoids parser quirks, e.g. list fields)
        if isinstance(v, (list, tuple)) and "List" not in str(fields[k].type) and "list" not in str(fields[k].type):
            sys.exit(f"{k} = {v!r} differs from the default but its type ({fields[k].type}) takes one value; "
                     f"pass it with --set {k}=<value as train.py expects it>")
        if v is None:
            if d not in (None, dataclasses.MISSING):
                print(f"WARNING: {k} was None in the run but defaults to {d!r}; left to the default", file=sys.stderr)
            continue
        tokens.append(f"--{k} " + " ".join(fmt(v)))

    ep, ph, gs = obj.get("epoch"), obj.get("phase"), obj.get("global_step")
    exp = saved.get("exp", "run")
    log = a.log or f"train_resume_{exp}_e{ep}.log"
    w = lambda m: print(m, file=sys.stderr)
    w(f"checkpoint: epoch {ep}, phase {ph}, global_step {gs}; output_dir {saved.get('output_dir')}, dataset {saved.get('dataset')}")
    w(f"changed for the resume: {over}")
    w(f"\n{len(differs)} settings of the run differ from train.py's defaults (a command without them trains differently):")
    for k, v, d in differs:
        w(f"  {k}: run {v!r}  default {d!r}")
    if unknown:
        w(f"\nsaved settings train.py no longer has (dropped): {unknown}")
    if missing:
        w(f"\ntrain.py settings not in the checkpoint (they take the default; check none changes the protocol): {missing}")

    print("#!/usr/bin/env bash")
    print(f"# Resume {exp} from {a.ckpt} (epoch {ep}, {ph}), every setting as saved in the checkpoint.")
    print(f"# Generated by make_resume_command.py. Changed: {over}")
    print("set -e")
    print(f"test -f {shlex.quote(a.ckpt)}")
    print(f"nohup {shlex.quote(sys.executable)} {a.train_module}.py \\")
    for i, t in enumerate(tokens):
        print(f"    {t}" + (" \\" if i < len(tokens) - 1 else f" \\\n    > {shlex.quote(log)} 2>&1 &"))
    print(f'echo "started, PID $!; log: {log}"')


if __name__ == "__main__":
    main()
