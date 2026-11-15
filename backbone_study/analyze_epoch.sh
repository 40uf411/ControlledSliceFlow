#!/usr/bin/env bash
# Model-card analysis of the sets written by sample_epoch.sh, without permeability:
# for every <arm>_e<EPOCH>_<sampler> tag, the BLM, BLF and BLC stages of run_pipelines.ps1,
# then one card with all tags side by side.
#
#   cd <analysis_toolkit>                  # configs/framework/BL_model.yaml, scripts/baseline_card.py
#   export CSF_OUT=/path/to/csf_out CSF_GT64=/path/to/gt/carbonate_64
#   export CSF_PAPER=/path/to/generated_volumes.npy        # optional: published volumes
#   bash /path/to/ControlledSliceFlow/backbone_study/analyze_epoch.sh
#
# Same overrides as sample_epoch.sh (EPOCH, ARMS, SAMPLERS names, WEIGHTS), plus
#   FACES=/path/to/analyze_faces.py      (default: repo root, then generation/)
#   COMPARE="unet_base_e100"             extra existing cards to add to the side-by-side card
# Per tag, reports go to $CSF_OUT/reports/<tag>/baseline/{model,faces,card}; the
# side-by-side card to $CSF_OUT/reports/backbones_e<EPOCH>/card/card.md.
set -euo pipefail

: "${CSF_OUT:?export CSF_OUT}"
: "${CSF_GT64:?export CSF_GT64 (the real 0/1 64^3 crops)}"
MATERIAL=${MATERIAL:-carbonate}
EPOCH=${EPOCH:-60}
WEIGHTS=${WEIGHTS:-ckpt.pth}
ARMS=${ARMS:-"unet_base unet_local convnext_v2"}
SAMPLERS=${SAMPLERS:-"mid4:midpoint:4 mid64:midpoint:64"}
COMPARE=${COMPARE:-}
CFG=configs/framework
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
FACES=${FACES:-}
for f in "$REPO/analyze_faces.py" "$REPO/generation/analyze_faces.py"; do
  [[ -z $FACES && -f $f ]] && FACES=$f
done
[[ -f $CFG/BL_model.yaml && -f scripts/baseline_card.py ]] || { echo "run from the analysis_toolkit folder"; exit 1; }
[[ -n $FACES && -f $FACES ]] || { echo "analyze_faces.py not found: set FACES=/path/to/analyze_faces.py"; exit 1; }
command -v microstructure-toolkit >/dev/null || { echo "microstructure-toolkit not on PATH (activate the toolkit env)"; exit 1; }
SFX=""; [[ $WEIGHTS == ckpt_ema.pth ]] && SFX="_ema"

# BL_model.yaml without the Paper dataset when the published volumes are not there
MODEL_CFG=$CFG/BL_model.yaml
if [[ -z ${CSF_PAPER:-} || ! -e ${CSF_PAPER:-/nonexistent} ]]; then
  echo "published volumes not found (CSF_PAPER): model card without them"
  export CSF_PAPER=none
  MODEL_CFG=$CSF_OUT/reports/BL_model_nopaper.yaml
  mkdir -p "$(dirname "$MODEL_CFG")"
  sed '/^  - name: Paper$/,+1d' "$CFG/BL_model.yaml" > "$MODEL_CFG"
fi

TAGS=()
for spec in $SAMPLERS; do
  sname=${spec%%:*}
  for arm in $ARMS; do TAGS+=("${arm}_e${EPOCH}${SFX}_${sname}"); done
done

for tag in "${TAGS[@]}"; do
  bl=$CSF_OUT/$MATERIAL/$tag/baseline
  rep=$CSF_OUT/reports/$tag/baseline
  if [[ ! -f $bl/bl_uncond64/volumes.npy ]]; then echo "missing, skipped: $bl/bl_uncond64"; continue; fi
  echo "===== $tag"
  t0=$SECONDS
  if [[ -f $rep/model/tables/phase_fractions_per_sample.csv ]]; then
    echo "  BLM done before, kept (delete $rep/model to redo)"
  else
    CSF_MODEL=$tag microstructure-toolkit "$MODEL_CFG"                      # BLM
  fi
  faces=(GT64="$CSF_GT64" Gen64="$bl/bl_uncond64")
  [[ $CSF_PAPER != none ]] && faces+=(Paper="$CSF_PAPER")
  python "$FACES" "${faces[@]}" --binary GT64 --depths 1 3 6 --out "$rep/faces"   # BLF
  python scripts/baseline_card.py --reports "$rep" --sets "$bl" --label "$tag" --out "$rep/card"   # BLC
  echo "  $tag done in $(( (SECONDS - t0) / 60 )) min"
done

# all tags (and COMPARE cards) side by side
cards=()
for tag in "${TAGS[@]:1}" $COMPARE; do
  c=$CSF_OUT/reports/$tag/baseline/card/card.json
  [[ -f $c ]] && cards+=("$c") || echo "no card for $tag"
done
first=${TAGS[0]}
python scripts/baseline_card.py --reports "$CSF_OUT/reports/$first/baseline" \
  --sets "$CSF_OUT/$MATERIAL/$first/baseline" --label "$first" \
  --out "$CSF_OUT/reports/backbones_e${EPOCH}${SFX}/card" --compare "${cards[@]}"
