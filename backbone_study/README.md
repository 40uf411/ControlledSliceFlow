# Backbone study: runbook

Three generator backbones trained and sampled under one protocol. Only the
backbone changes. The prior, the critic, the losses, the Euler-8 unroll, the
schedule and the midpoint-4 sampler stay the same. DiT is added later if time
allows.

**Schedule:** every arm, A included, trains 100 epochs straight in `train.py`: 5 cycles
of 10 adversarial + 10 reflow epochs (`PROTOCOL` in `arms.py`). There is no separate
`reflow.py` step. The old base E100 (E90 + a standalone `reflow.py` run) is therefore not
an arm; it stays as a reference card.

**Training fixes (30 Oct 2026), applied to every arm by `PROTOCOL`:**
- DC anchor in projection form: only the output's response to c is held; texture and
  natural porosity spread are free (the old anchor flattened 4^3-block porosity).
- Lazy R1/R2 scaled by `r1_every`. `train_command.py` converts the base run's gammas
  (5 -> 1.25), so the effective strength is unchanged.
- Cosine LR over the 50 adversarial epochs (it ended at ~45% before); LR fast-forward on
  resume counts adversarial steps only.
- ReFlow: buffer endpoints from the training integrator (Euler-8, the outputs the critic
  trained) instead of midpoint-64; 1024 pairs generated at batch 16 in bf16; re-pairing
  only within a prior mode, with the share of moved pairs logged; EMA decay 0.99 during
  reflow; student initialised from the teacher; 50-step warmup; half the regression times
  drawn from the sampler's query times.
- Evaluation every 5 epochs; no critic weight gradients in the generator step.
- `gan_loss` switch: `nonsat` (as before) or `rpgan` (what the paper describes).
- Velocity smoothness (`lambda_smooth` 0.4) stays on.

None of this is in the old E100, so the reproduction check against the old E90 no longer
applies. Instead, check for code drift by running one adversarial epoch with the old
settings (`--dc_anchor_mode legacy --reflow_teacher ode --lr_schedule_epochs 90`), and
compare its loss curves with epoch 1 of the old run in Comet.

| Arm | `--backbone` | Whole-volume operations | Training |
|---|---|---|---|
| A base U-Net | `unet_base` | GroupNorm(48), global attention in the middle block | new run (same network as the old E100) |
| B modified base | `unet_local` | none | new run |
| B + padding (optional) | `unet_local --bb_padding_mode replicate` | none | new run, isolates the effect of padding on the faces |
| C ConvNeXt V2 U-Net | `convnext_v2` | GRN | new run |

The arms are defined once, in `arms.py`. Run `python backbone_study/arms.py` to print
the parameter counts and the `train.py` flags. Parameter counts:

| Arm | Parameters | / A | GroupNorm / attention / GRN layers | zero-padded convs |
|---|---|---|---|---|
| A_unet_base | 26.38 M | 1.000 | 46 / 1 / 0 | 52 |
| B_unet_local | 26.24 M | 0.994 | 0 / 0 / 0 | 52 |
| B_unet_local_pad | 26.24 M | 0.994 | 0 / 0 / 0 | 0 |
| C_convnext_v2 | 24.62 M | 0.933 | 0 / 0 / 38 | 43 |

C: width 48 at full resolution (as A), widths doubling per level (48, 96, 192, 384),
ConvNeXt-T depths (3, 3, 9, 3) in the encoder, mirrored in the decoder, plus 2 bottleneck
blocks. Its 7^3 depthwise convolutions are computed by FFT (`cnx_dw_impl fft`, the same
operation as the zero-padded Conv3d; outputs and gradients tested equal). On the A100
(MIG 3g.40gb, torch 2.3.1, cuDNN 8.9.2) a training step of C took 47.5 s with PyTorch's
direct depthwise kernel, 118 s through cuDNN (channels-last) and 17.0 s by FFT, against
6.5 s for A (`bench_speed.py`, 4 Nov 2026).

## Files

| File | What it does |
|---|---|
| `flow_matching/models/backbones.py` | The three backbones, `build_flow`, and `load_flow_from_checkpoint`, which reads the backbone from any checkpoint. A old checkpoint without a backbone field loads as A. |
| `train.py` | Takes `--backbone` and the `bb_*` / `cnx_*` fields. Writes `backbone.json` next to the bare `ckpt*.pth`, and `train_cost.jsonl`: wall time and peak GPU memory per epoch and phase. |
| `reflow.py`, `sample_3d.py`, `sample_conditioned.py`, `inpaint_guidance.py` | Build the model from the checkpoint's backbone. |
| `backbone_study/train_command.py` | Prints the `train.py` command for an arm: the base run's saved settings, the study schedule, the arm's backbone. |
| `backbone_study/gx_load_model.py` | Drop-in `load_model` for `generate_experiments.py`, so that `generate_baseline.py` samples any arm. |
| `backbone_study/gx_backbone.py` | `--gx-module` for `generate_baseline.py`: `generate_experiments.py` with that `load_model`, no edit needed. |
| `backbone_study/export_weights.py` | One epoch's trained and EMA weights + `backbone.json`, from `ckpt_epoch_XXXX.pth`. |
| `backbone_study/sample_epoch.sh` | Model-card sets for every arm at one epoch, fast and quality sampler. |
| `backbone_study/analyze_epoch.sh` | BLM + BLF + BLC on those sets (no permeability) and a side-by-side card. |
| `backbone_study/forward.py` | `--forward` adapter and factories for the toolkit's `cost_benchmark.py`. |
| `backbone_study/erf.py` | Effective receptive field per network call, plus the noise-swap reach of the full sampler. |
| `backbone_study/bench_speed.py` | GPU speed check: which kernel the depthwise 3D convolution gets and its time (kernel 7/5/3, contiguous vs channels-last), and one training-like generator step per arm. Run it before a long training run. |
| `backbone_study/compare.py` | Side-by-side table and figures: cost, training cost, receptive field, quality. |
| `backbone_study/test_backbones.py` | CPU checks: A's keys match E100, every arm runs forward and backward at several sizes, B builds at any width, checkpoints round-trip, parameter budget is within ±10%. |
| `flow_matching/training_utils.py`, `backbone_study/test_training_utils.py` | The anchor (projection and legacy), within-mode reassignment, reflow time sampling, LR length; and their CPU checks. |

## 0. Once per machine

```bash
python backbone_study/test_backbones.py          # or: python -m pytest backbone_study -q
python backbone_study/test_training_utils.py
```

In `generate_experiments.py`, or your `generate_experiments_base.py`, replace the whole
`def load_model(T, ckpt, device): ...` with:

```python
from backbone_study.gx_load_model import load_model
```

## 1. Train A, B and C, one material at a time

```bash
python backbone_study/train_command.py --base-ckpt <base run>/ckpt_epoch_0090.pth \
    --arm A_unet_base --output-dir outputs_bb/unet_base --exp carbonate_unet_base
python backbone_study/train_command.py --base-ckpt <base run>/ckpt_epoch_0090.pth \
    --arm B_unet_local --output-dir outputs_bb/unet_local --exp carbonate_unet_local
python backbone_study/train_command.py --base-ckpt <base run>/ckpt_epoch_0090.pth \
    --arm C_convnext_v2 --output-dir outputs_bb/convnext_v2 --exp carbonate_convnext_v2
```

Each command prints a `train.py` command with the base run's saved settings, the study
schedule and the arm's backbone. Check it against the base run's log, then run it. Use
`--shell powershell` on Windows. Point `--base-ckpt` at a full checkpoint of the base run
for *that* material, so `sigma_dc`, losses, batch and data root are the ones that material
was trained with.

- The 64³ batch size is the base run's. If C does not fit in 40 GB at that batch, keep
  the batch and leave gradient checkpointing on (`unet_use_checkpoint True`, the
  default; it also covers the ConvNeXt blocks). Changing the batch changes the protocol.
- Keep `seed` and `n_epochs` as printed for every arm. `n_epochs` sets the length of the
  cosine LR schedule (it steps on adversarial steps only, 50 epochs' worth in the cycle).
- `train_cost.jsonl` in the output folder is the training-cost record.
- Resuming after a crash now fast-forwards the LR schedule by the adversarial steps
  taken. Before, it also counted reflow steps, so a resumed run sat ahead of an
  uninterrupted one on the schedule.

### Which weights are "E100"

At the end of the run, `ckpt.pth` holds the trained weights at epoch 100 and
`ckpt_ema.pth` the EMA (`backbone.json` sits next to both). **Compare the trained
weights (`ckpt.pth`).** That is the model the last reflow block trained, and the same
choice as the old E100 (`reflow_final.pth`, also trained weights).

The EMA is exported too (`ckpt_ema.pth`). During reflow blocks it decays at 0.99
(`reflow_ema_decay`), so it follows the block closely (about 170 steps per reflow epoch);
the trained weights stay the comparison, for continuity with the old E100.

Export the weights of a given epoch from its full checkpoint, so a later resume cannot
overwrite them (writes `ckpt.pth`, `ckpt_ema.pth`, `backbone.json`, `export.json`):

```bash
python backbone_study/export_weights.py --ckpt <out>/cfm/p3D/ckpt_epoch_0100.pth --dest <out>/cfm/p3D/export_e100
```

### Reproducing the old E100 (not part of the study)

`train_command.py --stage reflow` prints the standalone `reflow.py` command from the old
run's reflow settings (see its docstring). Use it only to rebuild the old E100.

## 2. Sample and evaluate, as for the base model

The baseline runbook (`generation/RUNBOOK_baseline.md`) applies unchanged. Only the
checkpoint and the tag change:

```bash
python generate_baseline.py --ckpt outputs_bb/convnext_v2/e100/ckpt.pth \
    --model-tag convnext_v2_s100 --gt64 $CSF_GT64 --gt128 $CSF_GT128 --out-root $CSF_OUT
.\configs\framework\run_pipelines.ps1 -Model convnext_v2_s100 -Only BL
python scripts/baseline_card.py --reports $CSF_OUT/reports/convnext_v2_s100/baseline \
    --sets $CSF_OUT/carbonate/convnext_v2_s100/baseline --label convnext_v2_s100 \
    --out $CSF_OUT/reports/convnext_v2_s100/baseline/card \
    --compare $CSF_OUT/reports/unet_base_s100/baseline/card/card.json \
              $CSF_OUT/reports/unet_base_e100/baseline/card/card.json   # old E100, reference
```

This gives every arm the same model card, inpainting, tiling, large-volume and C(r) sets.
Model tags end in `_s100` (100 epochs straight), so they never collide with the old
`unet_base_e100` folders.

### Model-card sets only, every arm, two samplers

`sample_epoch.sh` exports one epoch of each arm and runs the model track of
`generate_baseline.py` (150 × 64³, same noise and c per volume index in every set) with
midpoint-4 (8 network calls) and midpoint-64 (128 calls). It loads the helpers through
`backbone_study.gx_backbone`, so `generate_experiments.py` needs no edit. Run from the
repo root, with `generate_baseline.py` and `generate_experiments.py` next to `train.py`:

```bash
export CSF_OUT=/path/to/csf_out
bash backbone_study/sample_epoch.sh                       # epoch 60, all arms
RUN_C=outputs_bb/convnext_v2_fft/cfm/p3D bash backbone_study/sample_epoch.sh
EPOCH=100 WEIGHTS=ckpt_ema.pth bash backbone_study/sample_epoch.sh
```

Sets land in `$CSF_OUT/<material>/<arm>_e60_<mid4|mid64>/baseline/bl_uncond64/`, which is
where the BL stage of `run_pipelines.ps1 -Model <tag>` reads them.

Analysis of those sets without permeability (stages BLM, BLF, BLC, then one card with every
tag side by side), from the analysis_toolkit folder:

```bash
export CSF_OUT=... CSF_GT64=... CSF_PAPER=...     # CSF_PAPER optional
bash <repo>/backbone_study/analyze_epoch.sh
```

## 3. Cost (no training needed)

Run from the repo root (`$TOOLKIT` = the analysis_toolkit folder):

```bash
for arm in A B C; do
  python $TOOLKIT/scripts/cost_benchmark.py --factory backbone_study.forward:arm_$arm \
    --forward backbone_study.forward:forward_tx \
    --sizes 64 128 256 --dtype bfloat16 --label $arm --out runs/cost_$arm.json
done
```

The factories build each arm exactly as `arms.py` defines it. A 256³ out-of-memory is
recorded and the sweep carries on.

## 4. Receptive field (trained checkpoints)

```bash
python backbone_study/erf.py --ckpt outputs_bb/<arm>/e100/ckpt.pth --label <arm> --out runs/erf_<arm>_<material>.json
```

Defaults: 64³ and 128³, centre and face voxel, 8 samples for the gradient, 32 pairs for
the swap test. The script reads `sigma_dc` from the checkpoint. The gradient pass runs in
float32. Add `--grad-checkpoint` if 128³ does not fit.

## 5. Compare

A study file per material (relative paths resolve from the file's folder):

```json
{"material": "carbonate",
 "arms": [
  {"label": "A base U-Net", "cost": "runs/cost_A.json", "erf": "runs/erf_unet_base_carbonate.json",
   "train_cost": "outputs_bb/unet_base/cfm/p3D/train_cost.jsonl", "card": "reports/unet_base_s100/baseline/card/card.json"},
  {"label": "B modified base", "cost": "runs/cost_B.json", "erf": "runs/erf_unet_local_carbonate.json",
   "train_cost": "outputs_bb/unet_local/cfm/p3D/train_cost.jsonl", "card": "reports/unet_local_s100/baseline/card/card.json"},
  {"label": "C ConvNeXt V2", "cost": "runs/cost_C.json", "erf": "runs/erf_convnext_v2_carbonate.json",
   "train_cost": "outputs_bb/convnext_v2/cfm/p3D/train_cost.jsonl", "card": "reports/convnext_v2_s100/baseline/card/card.json"}]}
```

```bash
python backbone_study/compare.py study_carbonate.json --out reports/backbones/carbonate
```

Output: `summary.md` (one table per aspect: inference cost, training cost, receptive
field, model-card quality next to the real reference) and figures:
- `fig_cost.png`: ms per call and memory vs cube side;
- `fig_train_cost.png`: training time and memory per epoch, by phase;
- `fig_erf_radius.png`: ERF radius per network call;
- `fig_erf_profile.png`: gradient against distance; a whole-volume layer shows as a floor;
- `fig_swap.png`: how far a noise change travels;
- `fig_erf_maps.png`: the gradient maps.

## What each measure means

- **ERF r90**: the radius that holds 90% of |∂v/∂x| for one output voxel, at the
  sampler's network calls. The theoretical receptive field exceeds the volume for every
  arm (about 400 voxels for the base U-Net's conv path alone), so only this effective
  measure separates the arms.
- **ERF far floor**: the median |∂v/∂x| beyond 0.4 × the side, over its maximum. GroupNorm, global attention and GRN couple every voxel to the whole volume and
  leave a floor; B should decay instead. This floor is the network-level form of the
  negative porosity coupling seen in inpainting.
- **Swap reach**: the distance at which changing the noise in one half stops changing
  the other half (below 10% or 5% of the change inside the swapped half), through the
  full 8-call sampler. A short reach with a large ERF means the sample is decided early;
  a reach that matches the ERF means the network's view is the limit.
- **Face voxel**: the same ERF at a voxel one slice from a face. With zero padding, the
  gradient mass bunches against the face. Compare B with B + padding.
