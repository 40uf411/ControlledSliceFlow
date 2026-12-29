#!/usr/bin/env bash
# 2D-premise conditional inpainting fine-tune built on A_E100 (zero 3D real data).
# Peak VRAM: ~18-24 GB (CANNOT run next to training on a 40 GB MIG slice).
#
# Run from the repo root AFTER A finishes E100 and passes the chi_V < 0 gate:
#   DATA_ROOT=/path/to/2d_slices bash backbone_study/inpaint_finetune_A_e100.sh
#
# For the 100-step smoke test on A_e60 first:
#   SMOKE=1 DATA_ROOT=/path/to/2d_slices bash backbone_study/inpaint_finetune_A_e100.sh
set -euo pipefail

PY="${PY:-python}"
DATA_ROOT="${DATA_ROOT:?set DATA_ROOT to the 2D carbonate slice directory used by train.py}"
SMOKE="${SMOKE:-0}"

if [[ "$SMOKE" == "1" ]]; then
    BASE_CKPT="outputs_bb/unet_base/cfm/p3D/export_e60/ckpt.pth"
    FULL_CKPT="outputs_bb/unet_base/cfm/p3D/ckpt_epoch_0060.pth"
    OUT="outputs_bb/unet_base_inpaint_smoke"
    "$PY" backbone_study/inpaint_finetune.py \
        --smoke-test \
        --base-ckpt "$BASE_CKPT" \
        --base-full-ckpt "$FULL_CKPT" \
        --data-root "$DATA_ROOT" \
        --output-dir "$OUT"
    exit 0
fi

BASE_CKPT="${BASE_CKPT:-outputs_bb/unet_base/cfm/p3D/export_e100/ckpt.pth}"
FULL_CKPT="${FULL_CKPT:-outputs_bb/unet_base/cfm/p3D/ckpt_epoch_0100.pth}"
OUT="${OUT:-outputs_bb/unet_base_e100_inpaint_cond}"

test -f "$BASE_CKPT"
test -f "$FULL_CKPT"

nohup "$PY" backbone_study/inpaint_finetune.py \
    --base-ckpt "$BASE_CKPT" \
    --base-full-ckpt "$FULL_CKPT" \
    --data-root "$DATA_ROOT" \
    --output-dir "$OUT" \
    --n-targets 512 \
    --gen-size 96 \
    --crop-size 64 \
    --fm-epochs 25 \
    --batch-size 6 \
    --lr 1e-4 \
    --disc-lr 2.5e-5 \
    --lambda-adv 0.05 \
    --adv-every 2 \
    --adv-batch-size 2 \
    --adv-unroll-steps 4 \
    --reflow-epochs 6 \
    --reflow-buffer-size 512 \
    --reflow-t-grid-frac 0.5 \
    --seed 100 \
    > inpaint_finetune_A_e100.log 2>&1 &

echo "started, PID $!; log: inpaint_finetune_A_e100.log"
echo "after completion, evaluate with generate_baseline.py:"
echo "  python generate_baseline.py --gx-module backbone_study.gx_backbone \\"
echo "      --ckpt $OUT/export_cond/ckpt_ema.pth --model-tag unet_base_e100_cond \\"
echo "      --tracks model inpaint --variants cond warm --gt64 <gt64_dir>"
