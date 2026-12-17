# Workstation Runbook: Conditional Fine-Tune (merged into `main`)

Target machine: Linux, one NVIDIA A100 MIG slice (`3g.40gb`, 40 GB VRAM).  
All commands run from the repository root (`ControlledSliceFlow/`).

---

## Configuration variables

**Run `source cond_ft_env.sh` in every new shell or tmux window** (edit paths in that file). Without it `$CKPT_BASE` is empty; the tools now stop with an error instead of silently testing random weights. After Step 3, add the chosen `UNET_FAST_FLAG` to the file or export it again. The file sets the same values as this block:

```bash
# Base checkpoint candidates (weights-only exports)
export CKPT_E90="outputs_bb/unet_base/cfm/p3D/export_e90/ckpt_ema.pth"
export CKPT_E100="outputs_bb/unet_base/cfm/p3D/export_e100/ckpt_ema.pth"

# Full checkpoint supplying trained critic weights (disc_state_dict) when starting from a weights-only export
export FULL_CKPT_DISC="outputs_bb/unet_base/cfm/p3D/ckpt_epoch_0100.pth"

# Chosen base checkpoint (see Step 4 below: E90 passes both S_V and gain gates)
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
```

---

## Step 1: Checkout branch & environment check (~1 min)

```bash
git fetch origin
git checkout main
git pull --ff-only origin main

nvidia-smi
python -c "import torch, numpy, scipy; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
df -h .
ls -lh "$CKPT_E90" "$CKPT_E100" "$FULL_CKPT_DISC" "$EVAL_SOURCES"
```

**PASS criterion:** On `main` at or after `3ec1539`, A100 40 GB visible, `torch.cuda.is_available() == True`, at least 15 GB free disk, all checkpoint/data paths exist.

### Step 1b: Content leakage check, 2D training images vs evaluation cubes (CPU, a few minutes)

`train.py` checks only that the training and evaluation folders do not overlap. This checks content: it hashes every slice of every evaluation cube (3 axes, 8 orientations, both polarities) and looks for an exact copy inside every 64x64 window of every training image.

```bash
python tools/check_leakage.py --data-root "$DATA_2D" --gt64 "$CSF_GT64" --sources "$EVAL_SOURCES"
```

**PASS criterion:** prints `PASS: no evaluation-cube slice occurs verbatim in the 2D training images`. **Do not proceed if FAIL**: it lists each training image and position that copies a test slice.

---

## Step 2: Bit-exact unconditional equivalence check (~1–2 min)

```bash
python tools/check_cond_exact.py --ckpt "$CKPT_BASE"
```

**Expected time:** ~1–2 min.  
**PASS criterion:** Prints `OVERALL: PASS` with `max_diff=0.000e+00` on every unconditional / gate=0 / empty-mask / step-0 check, and `max_diff > 1e-5` on the non-zero conditioned mixed-batch check. **Do not proceed if FAIL.**

---

## Step 3: U-Net memory & speed parity + 256³ + 100-step training check (~10–15 min)

```bash
python tools/check_unet_fast.py \
    --ckpt "$CKPT_BASE" \
    --data-root "$DATA_2D" \
    --train-steps 100 \
    --train-batch 6 \
    --out-json "${OUT_DIR}/check_unet_fast.json"
```

**Expected time:** ~10–15 min (includes 100 base + 100 fast training steps and 256³ single-pass check).  
**PASS criterion:**
- Each size starts with a `[REF ] floor bf16 vs fp32` row: how far bf16 autocast alone (the precision the base was trained in) moves the base model from fp32. Flags are judged against it.
- Raw-velocity section: every sub-flag (`gn_bf16`, `sdpa`, `inplace_silu`, `nonreentrant_ckpt`, `window_attn_8`, `cast_after_out`, `unet_fast`) shows `PASS` at 64³ and 128³: at every call, error `<= max(1e-2, floor)` (`--floor-mult`, default 1.0). `x floor` is the worst ratio to the floor; at or below ~1 the flag adds no more error than autocast already does. Windowed configs at 128³ are `INFO` only.
- `64^3 unet_fast`: `sign_diff <= max(1e-3, sign floor)`, `d_phi` near `0.0000`.
- `128^3 unet_fast_global`: same rule.
- If `gn_bf16` fails, `python tools/diag_gn_bf16.py --ckpt "$CKPT_BASE" --out-json "$OUT_DIR/diag_gn_bf16.json"` (~5 min) splits its error into causes (output rounding, weight/bias rounding, bf16 kernel), ranks the GroupNorm layers by contribution, and times each flag set.
- The 256³ single-pass row is information only; an OOM there does not fail the step (256³ generation uses tiling).
- Training benchmark: `non_finite=0`, similar losses/grad norms, lower peak VRAM and equal or faster step time.
- Prints `OVERALL: PASS`.

Set the flag for Steps 5–8 based on the result:
```bash
export UNET_FAST_FLAG="--unet-fast"   # set to "" if Step 3 fails
```

**Speed flags are a run-time choice.** A checkpoint records the flags it was trained with (in `args`) but they are never re-applied when it is loaded. Every script takes its own flags: `--unet-fast` is bf16 GroupNorm, SDPA, in-place SiLU, non-reentrant checkpointing and 8³ windowed attention. At 64³ windowed attention is identical to global attention; at 128³/256³ it is not. Use `--unet-window-attn 0` for global attention (the model as trained). The bf16 output conv (`--unet-cast-after-out`) is inference-only (`generation/sample_cond.py`, `tools/bench_cond.py`), meant for 256³ memory.

---

## Step 4: Base checkpoint choice (E90 vs E100)

From the recorded model cards (`unet_base_e90_mid4` / `training_A_SV.csv` vs `unet_base_e100_mid4`, against real `GT64` `S_V = 0.2828`):

| Checkpoint | `S_V` (64³) | Diff vs real (`0.2828`) | Gain of `c` | Block end | Decision |
|---|---:|---:|---:|---|---|
| **E90** (`export_e90`) | `0.2884` | **+1.96%** (within 3%) | **0.972** (≥ 0.90) | Adversarial | **Selected (`CKPT_BASE=$CKPT_E90`)** |
| E100 (`export_e100`) | `0.3079` | +8.86% (> 3%) | 0.953 | Reflow | Fallback (`CKPT_E100`) |

**Why E90:** Passes both the ≤ 3% `S_V` gate and the ≥ 0.90 gain gate, and ends an adversarial block so the conditional fine-tune naturally replaces the next adversarial block before a conditional reflow block closes the cycle. Because `export_e90/ckpt_ema.pth` is weights-only, `--init-disc-ckpt "$FULL_CKPT_DISC"` supplies the trained critic weights (or swap to `ckpt_epoch_0090.pth` if kept on disk).

---

## Step 5: Build one-off conditioning cache (~15–20 min)

Generates 2000 volumes at `80^3` (dropping `|c| > 2 * sigma_dc`), crops the interior `64^3` to avoid face artefacts, stores `volumes_fp16.npy` (~1.0 GB) + `c.npy` + `meta.json` (with fitted porosity shrinkage slopes).

```bash
python tools/build_cond_cache.py \
    --ckpt "$CKPT_BASE" \
    --out-dir "$CACHE_DIR" \
    --n 2000 \
    --gen-size 80 \
    --crop-size 64 \
    --batch 8 \
    $UNET_FAST_FLAG
```

**Expected time:** ~15–20 min (~0.5 s/vol at `80^3` batch 8 on A100).  
**PASS criterion:** Writes `$CACHE_DIR/volumes_fp16.npy` (~1024 MB), `c.npy`, `meta.json` with `porosity_mean` near `0.61–0.63`.

---

## Step 6: 100-step + save/resume smoke test (~10–12 min)

```bash
python tools/smoke_cond.py \
    --ckpt "$CKPT_BASE" \
    --init-disc-ckpt "$FULL_CKPT_DISC" \
    --data-root "$DATA_2D" \
    --cond-cache "$CACHE_DIR" \
    --steps 100 \
    --extra-steps 20 \
    --resume-steps 5 \
    --batch 6 \
    $UNET_FAST_FLAG
```

**Expected time:** ~12–14 min (~5–6 s/step at batch 6, plus 12 timed unconditional steps).  
**PASS criterion:** Prints `OVERALL: PASS`:
- `non_finite=0` across all losses and gradients;
- every param group (`base`, `encoder`, `injections`, `input_cond`) receives non-zero finite gradients;
- `peak VRAM < 34.0 GB`;
- `loss_given` falls over the 100 steps;
- `loss_vel_tie < 0.25`;
- save → 20 extra steps → resume continues smoothly (`first_step_diff` near `0`).

**Read the `=== Timing ===` block:**
- `conditional step` vs `unconditional step`: if the conditional step is more than ~20% slower, the line is flagged and the breakdown (conditional batch build incl. base-model rollouts for the continuation band, mask-aware slicing) shows where the time goes.
- `projection`: steps per epoch (5000 // 6 = 833), hours per epoch, and hours for 6 epochs. If `<= 1.65 h/epoch` → `N_EPOCHS=6` (~9.5–10 h); if more → `N_EPOCHS=5`.

---

## Step 7: Launch fine-tune (`cond_ft_v1`, ~9–10 hours)

```bash
export N_EPOCHS=6   # set to 5 if Step 6 estimates > 1.65 h/epoch

mkdir -p logs
tmux new-session -d -s cond_ft "
python train.py \
    --cond-finetune \
    --init-ckpt \"$CKPT_BASE\" \
    --init-disc-ckpt \"$FULL_CKPT_DISC\" \
    --cond-cache \"$CACHE_DIR\" \
    --data-root \"$DATA_2D\" \
    --output-dir \"$OUT_DIR\" \
    --run-tag \"$RUN_TAG\" \
    --eval-sources \"$EVAL_SOURCES\" \
    --eval-gt64 \"$CSF_GT64\" \
    --n-epochs $N_EPOCHS \
    --batch-size 6 \
    --save-every 1 \
    --eval-every 2 \
    --bench-every 2 \
    --log-every 50 \
    --do-sample False \
    --resume False \
    $UNET_FAST_FLAG \
    2>&1 | tee logs/${RUN_TAG}.log
"
tmux attach -t cond_ft
```

*(Alternative without `tmux`: wrap the same `python train.py ...` command in `nohup ... > logs/${RUN_TAG}.log 2>&1 &`.)*

### Resume command (if interrupted)

```bash
python train.py \
    --cond-finetune \
    --init-ckpt "$CKPT_BASE" \
    --init-disc-ckpt "$FULL_CKPT_DISC" \
    --cond-cache "$CACHE_DIR" \
    --data-root "$DATA_2D" \
    --output-dir "$OUT_DIR" \
    --run-tag "$RUN_TAG" \
    --eval-sources "$EVAL_SOURCES" \
    --eval-gt64 "$CSF_GT64" \
    --n-epochs $N_EPOCHS \
    --batch-size 6 \
    --save-every 1 \
    --eval-every 2 \
    --bench-every 2 \
    --log-every 50 \
    --do-sample False \
    --resume True \
    $UNET_FAST_FLAG \
    2>&1 | tee -a logs/${RUN_TAG}.log
```

### What the log should look like in the first 30 minutes (~300–350 steps)

1. **Startup (first 30 seconds):**
   - `[cond] Data disjointness check PASS: ...`
   - `[cond] Loaded base checkpoint; 41 new conditioning parameters left at init ...`
   - `[cond] Loaded critic state from ...`
   - `[cond] Settings match the base run saved in ...` (if it prints `WARNING: settings differ`, stop and check each listed key: the fine-tune should run under the base run's prior, rollout and critic settings)
   - `[cond] Optimizer G param groups: base=...M (lr=3.75e-05, wd=0.01), encoder=0.258M (lr=1.50e-04, wd=0.0), injections=0.333M (lr=1.50e-04, wd=0.0), input_cond=0.003M (lr=1.50e-04, wd=0.0)`
   - `[cond] LR schedule: cosine over 6 epochs (... steps, warmup 100 steps)`
   - `[cond] Step-0 U baseline: S_V=... (real 0.2828, +x.x%), gain=...` (about 1 min; cached in `bench_baseline.json` so a resume compares against the same numbers)
   - `lambda_div` is 0 for the fine-tune (forced, with a message, if set higher); `dc_anchor` stays on.
2. **Every 50 steps (`[step 50]`, `[step 100]`, ..., `[step 300]`):**
   - `peak`: steady below `30–34 GB` (no monotonic climb).
   - `D`: roughly `0.6–1.5` (healthy equilibrium; NOT collapsing to `< 0.02`).
   - `given`: starts around `1.2–1.8` at step 50 and trends steadily downward toward `< 0.7–1.0` by step 300.
   - `vtie`: stays small (`0.001–0.05`, confirming unconditional velocity stays anchored to the base model).
   - `cont`: starts around `0.8–1.5` and trends downward.
   - `grad(...)`: all four groups (`base`, `encoder`, `injections`, `input_cond`) finite and non-zero (`> 0`) from step 50 onward.
3. **At epoch 2, 4, 6 (`[bench e02]`, `[bench e04]`, `[bench e06]` + `$OUT_DIR/$RUN_TAG/cfm/p3D/bench.csv`):**
   - `T1z_cont_d1` climbing toward `> 0.50`;
   - `T2_cont_d1 / d2 / d4` climbing past D-Flow (`0.74 / 0.70 / 0.56`);
   - `U S_V moved x.x% of real from step 0`: small, well under the 5% limit; `U_gain >= 0.90`.
   - Early stop triggers automatically if copying (`T2_repr > 0.75` & `T2_cont_d1 < 0.25` twice in a row), if unconditional `S_V` moves more than 5% of real `S_V` from its step-0 value (`--cond-stop-sv-points`, paired: the same 20 noise/c draws at step 0 and at every check), or if `U_gain < 0.70` (`--cond-stop-min-gain`). The rule is relative to the starting checkpoint, so E100 (+8.86% at the start) is usable as a fallback.

---

## Step 8: Full 6-task benchmark after training (~5–8 min)

Evaluates all 30 sources × 2 seeds on `T1z`, `T1x`, `T2`, `T3`, `T4` plus 20 fixed-`c` unconditional cubes (`U`), saving every task in `generate_baseline.py` format (`bl_cond_<task>_<run-tag>`) plus `summary.md` and `summary.json`.

```bash
python tools/bench_cond.py \
    --ckpt "$OUT_DIR/$RUN_TAG/cfm/p3D/ckpt_ema.pth" \
    --run-tag "$RUN_TAG" \
    --model-tag "unet_base_${RUN_TAG}" \
    --sources "$EVAL_SOURCES" \
    --gt64 "$CSF_GT64" \
    --out-root "$CSF_OUT" \
    --n-src 30 \
    --seeds-per-src 2 \
    --steps 4 \
    --batch 4 \
    $UNET_FAST_FLAG
```

Starting noise is identical to `generate_baseline.py` / D-Flow (`bl_inpaint_real_*`): seed `seed + 200_000 + (source * 5 + s)`, drawn with a generator on the GPU (`generate_experiments.noise`, or the built-in copy of it if that module is not on `PYTHONPATH`). This pairs with the baseline sets made with 5 seeds per source (the default).

**Expected time:** ~5–8 min (320 total `64^3` volumes at ~0.3 s/vol + Minkowski metrics).  
**PASS / Gate criteria (from 11 Dec design):**
- `T2` continuation above D-Flow (`0.74 / 0.70 / 0.56` at `d = 1 / 2 / 4`);
- `T1z` / `T1x` continuation at `d = 1` above `0.50`;
- generated-part `interface_ratio <= 1.15`;
- `U` `S_V` and `gain` within `3%` of the base checkpoint (`E90`: `0.2884` / `0.972`);
- no leak: `hidden_truth_agree` comparable to `seed_to_seed_agree`.

---

## Optional (after evaluating Step 8, not run tonight): Conditional ReFlow block

If Step 8 passes the gates and you want to straighten trajectories into 8-call midpoint-4 / 4-call Euler:

```bash
python train.py \
    --cond-finetune \
    --cond-reflow \
    --cond-reflow-teacher unroll \
    --use-reflow-cycle True \
    --adv-epochs 0 \
    --reflow-epochs 4 \
    --num-cycles 1 \
    --init-ckpt "$OUT_DIR/$RUN_TAG/cfm/p3D/ckpt_epoch_0006.pth" \
    --cond-cache "$CACHE_DIR" \
    --data-root "$DATA_2D" \
    --output-dir "$OUT_DIR" \
    --run-tag "${RUN_TAG}_reflow" \
    --resume False \
    $UNET_FAST_FLAG
```
