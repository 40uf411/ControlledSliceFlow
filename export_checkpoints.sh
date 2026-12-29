#!/usr/bin/env bash
# Exports every full checkpoint of a running training as weights only (export_eNN/, ~100 MB each,
# the same as sample_epoch.sh does), as the checkpoints appear. Optionally deletes the full ones,
# always keeping the newest (needed to resume) and the one the run resumed from.
# Run from the repo root, next to the training, and leave it running:
#   nohup bash export_checkpoints.sh outputs_bb/unet_base/cfm/p3D > export_A.log 2>&1 &
# Options (environment): DELETE_OLD=1 (delete exported full checkpoints except the newest and KEEP),
# KEEP=ckpt_epoch_0060.pth, UNTIL=100 (stop after exporting this epoch), PY=python, EVERY=600 (seconds).
set -uo pipefail
RUN="${1:?usage: export_checkpoints.sh <run folder holding ckpt_epoch_*.pth>}"
PY="${PY:-python}"; DELETE_OLD="${DELETE_OLD:-0}"; KEEP="${KEEP:-ckpt_epoch_0060.pth}"
UNTIL="${UNTIL:-100}"; EVERY="${EVERY:-600}"
[[ -f backbone_study/export_weights.py ]] || { echo "run from the repo root (backbone_study/export_weights.py)"; exit 1; }

while true; do
    mapfile -t cks < <(ls "$RUN"/ckpt_epoch_*.pth 2>/dev/null | sort)
    if ((${#cks[@]} == 0)); then sleep "$EVERY"; continue; fi
    newest="${cks[${#cks[@]}-1]}"
    for f in "${cks[@]}"; do
        # skip a file that may still be being written
        (( $(date +%s) - $(stat -c %Y "$f") < 120 )) && continue
        e=$(basename "$f" .pth); e=$((10#${e#ckpt_epoch_}))
        dest="$RUN/export_e$e"
        if [[ ! -f "$dest/ckpt.pth" ]]; then
            echo "$(date '+%F %T') export $f -> $dest"
            "$PY" backbone_study/export_weights.py --ckpt "$f" --dest "$dest" || { echo "  export failed"; continue; }
        fi
        if [[ "$DELETE_OLD" == 1 && "$f" != "$newest" && "$(basename "$f")" != "$KEEP" && -f "$dest/ckpt.pth" ]]; then
            echo "$(date '+%F %T') delete $f (exported)"; rm -f "$f"
        fi
    done
    [[ -f "$RUN/export_e$UNTIL/ckpt.pth" ]] && { echo "export_e$UNTIL done, stopping"; exit 0; }
    sleep "$EVERY"
done
