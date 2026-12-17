#!/usr/bin/env python3
"""Content-level leakage check: does any evaluation-cube slice appear inside a 2D training image?

train.py's check_train_eval_disjoint only compares folder paths. This tool compares CONTENT:
every axis-aligned S x S slice of every evaluation cube (all 3 axes, all 8 flips/rotations,
both pore/solid polarities) is hashed, then every S x S window of every 2D training image
(xy/, xz/, yz/ under --data-root, binarised at 128) is hashed and looked up. Hash hits are
confirmed by exact comparison, so a reported match is a real pixel-for-pixel copy.

A PASS means no test-cube slice occurs verbatim in the training images. It does not rule out
training images cut from the same scan next to (but not overlapping) the test cubes.

Usage (workstation, before Step 7 of RUNBOOK_cond_ft.md):
  python tools/check_leakage.py --data-root "$DATA_2D" --gt64 "$CSF_GT64" --sources "$EVAL_SOURCES"
Exit code 0 = PASS, 1 = matches found.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

P_ROW = np.uint64(0x9E3779B97F4A7C15)   # odd -> invertible mod 2^64
P_COL = np.uint64(0xC2B2AE3D27D4EB4F)


def window_hashes(img: np.ndarray, S: int) -> np.ndarray:
    """uint64 polynomial hash of every S x S window of a binary image [H, W] -> [H-S+1, W-S+1]."""
    b = img.astype(np.uint64)
    H, W = b.shape
    if H < S or W < S:
        return np.zeros((0, 0), dtype=np.uint64)
    with np.errstate(over="ignore"):
        row = np.zeros((H, W - S + 1), dtype=np.uint64)
        for k in range(S):
            row = row * P_ROW + b[:, k:k + W - S + 1]
        out = np.zeros((H - S + 1, W - S + 1), dtype=np.uint64)
        for r in range(S):
            out = out * P_COL + row[r:r + H - S + 1, :]
    return out


def hash_weights(S: int) -> np.ndarray:
    """W[r, k] = P_COL^(S-1-r) * P_ROW^(S-1-k) mod 2^64, so hash(slice) = sum(slice * W) == window_hashes."""
    with np.errstate(over="ignore"):
        pr = np.ones(S, dtype=np.uint64)
        pc = np.ones(S, dtype=np.uint64)
        for k in range(S - 2, -1, -1):
            pr[k] = pr[k + 1] * P_ROW
            pc[k] = pc[k + 1] * P_COL
        return pc[:, None] * pr[None, :]


def stack_hashes(stack: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Hashes of a stack of binary slices [N, S, S] (wrap-around uint64 arithmetic)."""
    with np.errstate(over="ignore"):
        return (stack.astype(np.uint64) * W[None]).sum(axis=(1, 2), dtype=np.uint64)


def _variant_stack(st: np.ndarray, vid: int) -> np.ndarray:
    r = np.rot90(st, vid % 4, axes=(1, 2))
    if vid & 4:
        r = r[:, :, ::-1]
    if vid & 8:
        r = ~r
    return r


def _variant(sl: np.ndarray, vid: int) -> np.ndarray:
    """vid 0..15: rotation (vid % 4), mirror (bit 2), polarity inversion (bit 3)."""
    r = np.rot90(sl, vid % 4)
    if vid & 4:
        r = r[:, ::-1]
    if vid & 8:
        r = ~r
    return np.ascontiguousarray(r)


def load_eval_cubes(gt64: str | None, sources: str | None) -> tuple[np.ndarray, list[str]]:
    """Binary pore masks [N, S, S, S] (True = pore) from a GT64 folder (0/1, pore = 0) and/or source.npy."""
    cubes, names = [], []
    if gt64:
        for f in sorted(Path(gt64).glob("*.npy")):
            cubes.append(np.squeeze(np.load(f)) == 0)
            names.append(f.name)
    if sources:
        arr = np.asarray(np.load(sources), dtype=np.float32)
        if arr.ndim == 5:
            arr = arr[:, 0]
        is01 = float(arr.min()) >= 0.0 and float(arr.max()) <= 1.0 + 1e-4
        for i, c in enumerate(arr):
            cubes.append((c == 0.0) if is01 else (c < 0.0))
            names.append(f"{Path(sources).name}[{i}]")
    if not cubes:
        raise SystemExit("give --gt64 and/or --sources")
    return np.stack(cubes, 0), names


def training_images(root: Path, max_images: int):
    files = []
    for o in ("xy", "xz", "yz"):
        d = root / o
        if not d.is_dir():
            raise SystemExit(f"orientation folder not found: {d}")
        files += sorted(p for p in d.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg"))
    return files[:max_images] if max_images > 0 else files


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-root", required=True, help="2D training root with xy/ xz/ yz/ image folders")
    ap.add_argument("--gt64", default=None, help="Folder of evaluation cubes (*.npy, 0/1 with pore = 0)")
    ap.add_argument("--sources", default=None, help="Evaluation source.npy (0/1 or model space -1/+1)")
    ap.add_argument("--max-images", type=int, default=0, help="Check only the first N images (0 = all)")
    ap.add_argument("--max-report", type=int, default=20)
    a = ap.parse_args(argv)

    from PIL import Image

    cubes, names = load_eval_cubes(a.gt64, a.sources)
    S = int(cubes.shape[-1])
    W = hash_weights(S)
    table: dict[int, list[tuple[int, int, int, int]]] = {}
    n_sl = 0
    for ci, cube in enumerate(cubes):
        for ax in range(3):
            st = np.moveaxis(cube, ax, 0)          # [S, S, S]: slice i = np.take(cube, i, axis=ax)
            n_sl += st.shape[0]
            for vid in range(16):
                for i, h in enumerate(stack_hashes(_variant_stack(st, vid), W).tolist()):
                    table.setdefault(int(h), []).append((ci, ax, i, vid))
    print(f"Evaluation: {len(cubes)} cubes, {n_sl} slices of {S}x{S} "
          f"({len(table)} distinct hashes over 8 orientations x 2 polarities)")

    files = training_images(Path(a.data_root), a.max_images)
    print(f"Training images: {len(files)} under {a.data_root}")
    keys = np.fromiter(table.keys(), dtype=np.uint64)
    matches, n_win = [], 0
    for fi, f in enumerate(files):
        img = np.asarray(Image.open(f).convert("L")) >= 128
        hw = window_hashes(img, S)
        n_win += hw.size
        if hw.size == 0:
            continue
        hit = np.isin(hw, keys)
        for (r, c) in zip(*np.nonzero(hit)):
            win = img[r:r + S, c:c + S]
            for ci, ax, i, vid in table[int(hw[r, c])]:
                if np.array_equal(win, _variant(np.take(cubes[ci], i, axis=ax), vid)):
                    matches.append((f, int(r), int(c), names[ci], "zyx"[ax], i))
                    break
        if (fi + 1) % 200 == 0:
            print(f"  {fi + 1}/{len(files)} images, {len(matches)} matches so far", flush=True)

    print(f"Checked {n_win:,} training windows.")
    if not matches:
        print("PASS: no evaluation-cube slice occurs verbatim in the 2D training images")
        sys.exit(0)
    print(f"FAIL: {len(matches)} training windows are exact copies of evaluation-cube slices:")
    for f, r, c, cube, ax, i in matches[: a.max_report]:
        print(f"  {f} @ (row {r}, col {c})  ==  {cube} slice {ax}={i}")
    sys.exit(1)


if __name__ == "__main__":
    main()
