#!/usr/bin/env bash
# Model-card sample sets for every arm at one epoch, with a fast and a quality sampler.
#
#   cd <repo root>      # train.py, generate_baseline.py and generate_experiments.py side by side
#   export CSF_OUT=/path/to/csf_out
#   bash backbone_study/sample_epoch.sh
#
# Defaults: epoch 60, 150 x 64^3 per set, samplers midpoint-4 (8 network calls) and
# midpoint-64 (128 network calls), trained weights (ckpt.pth). Override any of them, e.g.
#   RUN_C=outputs_bb/convnext_v2_fft/cfm/p3D bash backbone_study/sample_epoch.sh
#   ARMS="convnext_v2" SAMPLERS="mid64:midpoint:64" bash backbone_study/sample_epoch.sh
#   WEIGHTS=ckpt_ema.pth bash backbone_study/sample_epoch.sh          # EMA instead (tags get _ema)
#
# Per arm: ckpt_epoch_00EE.pth is exported to <run>/export_eEE/ (export_weights.py), then
# generate_baseline.py --tracks model runs once per sampler. Output:
#   $CSF_OUT/<material>/<arm>_eEE_<sampler>/baseline/bl_uncond64/volumes.npy   (+ meta/run.json)
# Volume i has the same noise and the same scalar c (sigma_dc from the checkpoint,
# mean 0) in every arm and every sampler. Finished sets are skipped, so a rerun resumes.
set -euo pipefail

: "${CSF_OUT:?export CSF_OUT first (the generation output root)}"
MATERIAL=${MATERIAL:-carbonate}
EPOCH=${EPOCH:-60}
N=${N:-150}
BATCH=${BATCH:-16}
SEED=${SEED:-0}
WEIGHTS=${WEIGHTS:-ckpt.pth}
ARMS=${ARMS:-"unet_base unet_local convnext_v2"}
SAMPLERS=${SAMPLERS:-"mid4:midpoint:4 mid64:midpoint:64"}      # name:method:steps
RUN_unet_base=${RUN_A:-outputs_bb/unet_base/cfm/p3D}           # folders holding ckpt_epoch_*.pth
RUN_unet_local=${RUN_B:-outputs_bb/unet_local/cfm/p3D}
RUN_convnext_v2=${RUN_C:-outputs_bb/convnext_v2/cfm/p3D}

for f in train.py generate_baseline.py; do
  [[ -f $f ]] || { echo "missing ./$f: run from the repo root, with generate_baseline.py next to train.py"; exit 1; }
done
ls generate_experiments.py generate_experiments_base.py generation/generate_experiments.py >/dev/null 2>&1 || \
  [[ -n ${GX_BASE_MODULE:-} ]] || { echo "missing generate_experiments.py: copy it next to generate_baseline.py"; exit 1; }
E4=$(printf "%04d" "$EPOCH")
SFX=""; [[ $WEIGHTS == ckpt_ema.pth ]] && SFX="_ema"

# 1. export the epoch's weights (once per arm)
declare -A W
for arm in $ARMS; do
  v="RUN_${arm}"; run=${!v:-}
  [[ -n $run ]] || { echo "unknown arm '$arm' (unet_base, unet_local, convnext_v2)"; exit 1; }
  src="$run/ckpt_epoch_${E4}.pth"
  [[ -f $src ]] || { echo "not found: $src (set RUN_A / RUN_B / RUN_C)"; exit 1; }
  dest="$run/export_e${EPOCH}"
  python backbone_study/export_weights.py --ckpt "$src" --dest "$dest"
  W[$arm]="$dest/$WEIGHTS"
done

# 2. sample: every arm with the fast sampler first, then every arm with the quality one
TAGS=()
for spec in $SAMPLERS; do
  IFS=: read -r sname method steps <<< "$spec"
  for arm in $ARMS; do
    tag="${arm}_e${EPOCH}${SFX}_${sname}"
    TAGS+=("$tag")
    set_dir="$CSF_OUT/$MATERIAL/$tag/baseline/bl_uncond64"
    if [[ -f $set_dir/volumes.npy ]]; then echo "exists, skipped: $set_dir"; continue; fi
    mkdir -p "$CSF_OUT/$MATERIAL/$tag/baseline"
    echo "=== $tag: $N x 64^3, $method-$steps, ${W[$arm]}"
    python generate_baseline.py --gx-module backbone_study.gx_backbone \
      --ckpt "${W[$arm]}" --model-tag "$tag" --material "$MATERIAL" --out-root "$CSF_OUT" \
      --tracks model --n-uncond "$N" --method "$method" --steps "$steps" \
      --batch64 "$BATCH" --mean-dc 0 --seed "$SEED" \
      2>&1 | tee "$CSF_OUT/$MATERIAL/$tag/baseline/sample.log"
  done
done

# 3. sampling cost per set, from each set's meta/run.json
python - "$CSF_OUT/$MATERIAL" "${TAGS[@]}" <<'EOF'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
print(f"\n{'set':<30} {'n':>4} {'calls/vol':>9} {'s/volume':>9} {'total min':>9} {'peak GB':>8} {'sigma_dc':>8}")
for tag in sys.argv[2:]:
    p = root / tag / "baseline" / "bl_uncond64" / "meta" / "run.json"
    if not p.exists():
        print(f"{tag:<30} (missing)"); continue
    m = json.loads(p.read_text()); c = m["cost"]
    print(f"{tag:<30} {m['n']:>4} {m['sampler']['nfe']:>9} {c['seconds_per_volume']:>9.2f} "
          f"{c['seconds_total'] / 60:>9.1f} {c['peak_memory_gb'] or 0:>8.1f} {m['prior']['sigma_dc']:>8}")
EOF
