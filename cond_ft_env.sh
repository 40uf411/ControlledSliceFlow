# Conditional fine-tune: shell configuration. Usage, from the repo root:  source cond_ft_env.sh
# Every new shell / tmux window needs this again. Edit paths here, not in the runbook.

# Base checkpoint candidates (weights-only exports)
export CKPT_E90="outputs_bb/unet_base/cfm/p3D/export_e90/ckpt_ema.pth"
export CKPT_E100="outputs_bb/unet_base/cfm/p3D/export_e100/ckpt_ema.pth"
# Full checkpoint supplying trained critic weights (disc_state_dict)
export FULL_CKPT_DISC="outputs_bb/unet_base/cfm/p3D/ckpt_epoch_0100.pth"
# Chosen base checkpoint (runbook Step 4)
export CKPT_BASE="$CKPT_E90"

# Data & evaluation paths (real 3D cubes are evaluation-only, never training)
export DATA_2D="/export/home/aaouf/workspace/images/carbonate_dataset"
export CSF_OUT="${CSF_OUT:-csf_out}"
export CSF_GT64="${CSF_GT64:-/export/home/aaouf/workspace/gt/carbonate_inpainting_dataset}"
export EVAL_SOURCES="$CSF_OUT/carbonate/unet_base_e100_mid4/baseline/bl_inpaint_real_dflow_c2f4_fixc_holdhalves/meta/source.npy"

# Fine-tune run settings
export RUN_TAG="cond_ft_v1"
export CACHE_DIR="cond_cache_e90"
export OUT_DIR="outputs_cond"
# Speed flags: set after runbook Step 3 ("" = off)
export UNET_FAST_FLAG="${UNET_FAST_FLAG-}"

mkdir -p logs "$OUT_DIR"
for _v in CKPT_BASE FULL_CKPT_DISC DATA_2D CSF_GT64 EVAL_SOURCES; do
  [ -e "${!_v}" ] || echo "WARNING: $_v does not exist: ${!_v}"
done
echo "cond_ft env: CKPT_BASE=$CKPT_BASE OUT_DIR=$OUT_DIR UNET_FAST_FLAG='${UNET_FAST_FLAG}'"
unset _v
