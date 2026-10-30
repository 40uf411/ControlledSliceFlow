# ConditionalSliceFlow

ConditionalSliceFlow reconstructs three-dimensional microstructure volumes from sets of two-dimensional training images. A time-conditioned 3D U-Net learns a velocity field that transports a Gaussian volume into a material volume. Because paired 3D ground truth is not required, generated volumes are supervised through a plane- and time-conditioned 2D discriminator applied to slices in the `xy`, `xz`, and `yz` directions.

## Citation

If you use this work, please cite:

> Ali Aouf, Eric Laloy, and Christophe De Vleeschouwer. *ControlledSliceFlow: Controllable Three-Dimensional Microstructures from Two-Dimensional Images*. 2026.

LaTeX:

```latex
\cite{aouf2026controlledsliceflow}
```

BibTeX:

```bibtex
@misc{aouf2026controlledsliceflow,
  author = {Aouf, Ali and Laloy, Eric and De Vleeschouwer, Christophe},
  title  = {{ControlledSliceFlow}: Controllable Three-Dimensional
            Microstructures from Two-Dimensional Images},
  year   = {2026},
  note   = {Manuscript}
}
```

The project also adds a low-frequency **DC latent** to the noise. A scalar DC value controls global mean intensity/porosity, while a smooth spatial DC field provides local porosity control:

\[
x_0 = \epsilon + c, \qquad \epsilon \sim \mathcal N(0,I), \qquad
\frac{dx}{dt}=v_\theta(x,t), \quad t\in[0,1].
\]

Here, `c` is not passed through a separate conditioning encoder. It is added directly to the source volume and the learned flow transports both its texture and low-frequency content.

![Adversarial ConditionalSliceFlow training](<assets/schema - adv.png>)

## What is in this repository?

| Path | Purpose |
|---|---|
| `train.py` | Main adversarial training program, optional alternating ReFlow, evaluation, checkpointing, and final sampling. |
| `reflow.py` | Standalone ReFlow stage starting from an adversarial checkpoint. Includes optional global source–endpoint reassignment. |
| `sample_3d.py` | Unconditional 3D sampling from a trained checkpoint using the DC-decomposed prior. |
| `make_c_fields.py` | Builds spatial conditioning fields such as ramps, blobs, tubes, bands, and stress tests. |
| `sample_conditioned.py` | Samples volumes from those fields and measures local controllability and ODE stability. |
| `inpaint_guidance.py` | Completes a partially known 3D volume with soft seam guidance and optional refinement. |
| `flow_matching/models/` | The time-conditioned U-Net and neural-network utilities. |
| `flow_matching/discriminator.py` | The plane/time-conditioned 2D discriminator, adversarial losses, regularizers, and oriented slice extraction. |
| `flow_matching/solver.py` | ODE solver wrapper used by midpoint sampling. |
| `flow_matching/datasets/` | 2D plane, pseudo-3D, volume, and toy datasets. `train.py` uses `image_datasets_p3D_ad.py`. |
| `flow_matching/eval.py` | General 2D/mid-slice morphology evaluation. |
| `flow_matching/eval_3D.py` | Lightweight 3D-volume evaluation using porosity, patch SWD, and two-point correlation. |
| `archive/` | Older experiments and utilities retained for provenance; they are not the supported entry points. |
| `assets/` | Training/ReFlow diagrams and an example flow animation used in this README. |

## Method overview

### Stage 1: adversarial slice training

For each generator batch, `train.py`:

1. draws `x0 = eps + c`, with `c` selected from an unconditional/scalar/spatial mixture;
2. unrolls the 3D U-Net with explicit Euler steps;
3. extracts several slices from all three orientations;
4. compares terminal generated slices with clean real 2D crops using a conditional discriminator;
5. optionally supervises intermediate states against correspondingly noised real crops;
6. applies optional feature, binarization, porosity, diversity, DC-anchor, smoothness, and straightness losses;
7. updates an exponential-moving-average (EMA) generator used for evaluation and later sampling.

The discriminator sees the slice, time, and plane ID. Thus the generator learns a 3D field whose directional 2D marginals resemble the supplied real images.

### Stage 2: ReFlow

ReFlow uses the EMA generator to create `(x0, x1)` pairs, then fits the velocity on the analytic straight interpolation

\[
x_t=(1-t)x_0+tx_1, \qquad
\mathcal L_{\mathrm{ReFlow}}=\lVert v_\theta(x_t,t)-(x_1-x_0)\rVert_2^2.
\]

This encourages straighter trajectories and can reduce the number of integration steps needed at inference. The optional Hungarian reassignment finds a lower-cost one-to-one coupling between the complete source and endpoint sets before regression.

![ReFlow stage](<assets/schema - reflow.png>)

An example noise-to-volume trajectory is included below:

![Example flow trajectory](assets/preview_test.gif)

## Installation

Python 3.10 or newer and a CUDA-capable PyTorch installation are recommended. Install PyTorch for the CUDA version on your system first, then install the repository requirements:

```bash
pip install -r requirements.txt
```

`porespy` supplies the structural-descriptor evaluation in `train.py`. The final three packages in `requirements.txt` are only needed by the archived rendering tools and may be omitted for training-only environments.

Run commands from the repository root so that `flow_matching` can be imported.

PowerShell example:

```powershell
$env:SAMPLER_TRAIN_MODULE = "train"
$env:REFLOW_TRAIN_MODULE = "train"
```

Bash example:

```bash
export SAMPLER_TRAIN_MODULE=train
export REFLOW_TRAIN_MODULE=train
```

## Data layout

The active training dataset is a directory of real 2D images grouped by orientation:

```text
data_root/
├── xy/
│   ├── image_000.png
│   └── ...
├── xz/
│   ├── image_000.png
│   └── ...
└── yz/
    ├── image_000.png
    └── ...
```

Supported extensions are `.png`, `.jpg`, and `.jpeg`. Images are opened as one-channel grayscale, optionally cropped/resized/flipped, converted to `[0,1]`, then normalized to `[-1,1]`.

`synthetic_length` does not synthesize images. It sets the virtual number of samples per epoch; each access selects an orientation and a random source image. With `choose_orientation="random"`, the three folders are sampled uniformly rather than in proportion to their file counts.

Although the dataset factory contains MNIST/CIFAR/CelebA paths, the active discriminator expects plane IDs `0..2`. The three-folder plane dataset is therefore the supported configuration for `train.py`.

## Training

The CLI is generated from `ScriptArguments` by Hugging Face's `HfArgumentParser`. Argument names retain underscores.

```bash
python train.py \
  --data_root /path/to/material_2d \
  --dataset p3D \
  --output_dir outputs \
  --exp carbonate_run_01 \
  --n_epochs 90 \
  --batch_size 6 \
  --volume_size 64
```

For PowerShell, replace `\` line continuations with backticks. Use `python train.py --help` for the parser's exact accepted syntax, especially for booleans and tuples.

Outputs are written below `OUTPUT_DIR/cfm/DATASET/`, independently of `exp`. Full checkpoints contain model, EMA, discriminator, optimizer states, arguments, input shape, epoch, and step. `ckpt.pth` and `ckpt_ema.pth` contain bare generator state dictionaries.

### Training parameters: run and data

| Parameter (default) | Meaning and impact |
|---|---|
| `do_train=True` | Runs optimization. Set false to skip directly to final sampling from an existing output directory. |
| `do_sample=True` | After training, loads `ckpt_ema.pth` when available and writes nine final volume previews. Disable to end after checkpointing. |
| `dataset="p3D"` | Dataset label and output subdirectory. Any non-built-in name uses the three-plane folder loader. |
| `data_root=.../carbonate_dataset` | Root containing `xy`, `xz`, and `yz`. It is machine-specific and must normally be changed. |
| `synthetic_length=5000` | Virtual samples per epoch. Larger values give more optimizer updates per epoch and longer epochs; they do not add unique files. |
| `crop_size=64` | Random square crop before resizing. Must not exceed source-image dimensions. `None` disables cropping. |
| `image_size=None` | Optional resize after cropping. The discriminator's real slice size should match `volume_size`; normally use `None` with `crop_size=volume_size`. |
| `horizontal_flip=True` | Randomly mirrors real crops. Adds augmentation but is unsuitable when left/right orientation carries physical meaning. |
| `choose_orientation="random"` | `random` samples plane folders stochastically; `cycle` rotates through `xy/xz/yz`. It matters in virtual-length mode. |
| `num_workers=4` | DataLoader worker processes. More may improve throughput but consume RAM and can be troublesome on some Windows setups. |
| `batch_size=6` | Number of generated volumes per adversarial step. This is a major VRAM control and also affects the reliability of batch-spread losses. |
| `n_epochs=90` | Number of adversarial epochs when alternating ReFlow is off. With cycling on, total epochs instead equal `num_cycles * (adv_epochs + reflow_epochs)`. |
| `seed=42` | Seeds Python, NumPy, and PyTorch for reproducibility. DataLoader/GPU kernels may still have nondeterministic behavior. |
| `output_dir="outputs"` | Base output directory; actual run path is `output_dir/cfm/dataset`. |
| `exp="paper_5_carbonate"` | Comet experiment name only; changing it does not separate local output paths. |
| `volume_size=64` | Side length of generated cubic volumes. Cost and activation memory rise very rapidly with this value. |
| `k_slices=30` | Legacy pseudo-3D dataset option. It is declared but **unused** by the active `Plane2DDataset` training path. |
| `min_gap=2` | Legacy minimum spacing between pseudo-3D slices. Also **unused** by the active training path. |

### Training parameters: rollout and optimization

| Parameter (default) | Meaning and impact |
|---|---|
| `train_policy="fm_unrolled"` | Descriptive legacy switch; the current trainer always uses the unrolled policy and does not branch on this value. |
| `unroll_steps=8` | Number of differentiable Euler steps used during adversarial training. More steps better resolve the path but multiply compute and graph memory. |
| `unroll_dt=0.125` | Euler step size. Keep `unroll_steps * unroll_dt = 1` so the terminal state is at `t=1`. |
| `loss_frac=0.0` | Fraction of eligible nonterminal states retained for intermediate adversarial supervision. `0` gives terminal-only training. |
| `detach_every=0` | Detaches the state graph every N rollout steps to save memory. `0` preserves full backpropagation through the trajectory; positive values shorten gradient reach. |
| `learning_rate=1.5e-4` | AdamW learning rate for the 3D generator. Higher is faster but less stable. |
| `disc_learning_rate=2.5e-5` | AdamW learning rate for the discriminator. The lower default implements a generator-faster TTUR balance. |
| `use_amp=True` | Uses bfloat16 autocast and gradient scaling on CUDA. Reduces memory and often improves speed; it has no effect on CPU. |
| `grad_clip_G=5.0` | Maximum generator gradient norm. Lower values suppress spikes but may slow learning. |
| `grad_clip_D=5.0` | Maximum discriminator gradient norm. |
| `warmup_epochs=5` | Linearly warms both learning rates from 10% before the main schedule. Helps avoid unstable early updates. |
| `lr_schedule="cosine"` | `cosine` uses warmup followed by cosine decay to `1e-6`; `none` keeps a constant LR. Both schedules step only in adversarial epochs. |
| `lr_schedule_epochs=0` | Cosine length in adversarial epochs. `0` = every adversarial epoch of the plan (`num_cycles * adv_epochs` with the reflow cycle, else `n_epochs`). Before 30 Oct 2026 the length was `n_epochs` even with the cycle, so the LR ended near 45% of its peak. A resumed run fast-forwards the schedule by the adversarial steps already taken. |

### Training parameters: adversarial losses and slice sampling

The generator objective is the weighted sum of terminal/intermediate adversarial loss, feature matching, binarization, mean intensity, diversity, DC anchoring, velocity smoothness, and straightness. Zero weights disable their terms.

| Parameter (default) | Meaning and impact |
|---|---|
| `gan_loss="nonsat"` | `nonsat`: independent logistic losses for D and G (every run up to Oct 2026). `rpgan`: relativistic pairing (R3GAN), each fake slice scored against a real slice of the same plane; terminal loss only. |
| `r1_gamma=1.25` | R1 penalty weight on gradients of the discriminator with respect to clean real terminal slices, per step. More regularizes D but costs an extra backward pass. |
| `r2_gamma=1.25` | Corresponding input-gradient penalty on generated terminal slices. |
| `r1_every=4` | Applies both R1 and R2 every N global steps. `0` disables both. Larger values reduce overhead. |
| `r_lazy_scale=True` | Multiplies the lazy R1/R2 penalty by `r1_every`, so the gammas are per-step strengths. Runs before 30 Oct 2026 used gamma 5 without this scaling, an effective 1.25: the defaults keep that strength. |
| `n_critic=1` | Discriminator updates per generator batch, reusing the same prepared real/fake slices. More can strengthen D and increase runtime. |
| `lambda_adv_terminal=1.0` | Weight of clean `t=1` adversarial supervision for both G and D. This is the main realism objective. |
| `lambda_adv_inter=0.0` | Weight of time-conditioned intermediate adversarial supervision. Requires `loss_frac > 0`; raising it constrains the path as well as the endpoint. |
| `lambda_fm=0.0` | Weight for discriminator feature matching. It affects training only when `use_fm=True`. |
| `lambda_bin=0.0` | Pushes terminal values toward binary endpoints for binary data. Leave at zero for grayscale/multiphase material. |
| `lambda_por=0.0` | Matches overall real/fake mean intensity on terminal slices. It controls the population mean, not between-volume spread. |
| `use_fm=False` | Enables terminal feature matching. It can stabilize texture learning but adds discriminator forwards and memory. |
| `fm_per_layer=True` | When feature matching is enabled, sums distances at all available discriminator layers; false uses the final feature vector. |
| `fm_l1=True` | Retained configuration field, but the implementation always uses L1 feature distance; changing this flag currently has no effect. |
| `adv_slices_per_sample=12` | Approximate total slices per volume. The code uses `max(1, value // 3)` per plane, so nonmultiples of three are rounded down to `3 * floor(value/3)`. More slices improve coverage and increase D cost. |
| `adv_slice_strategy="stratified"` | Slice locations: `random`, fixed `uniform`, or randomized `stratified`. Stratification gives broad coverage without identical slices every step. |
| `adv_t_min=0.6` | Earliest post-update time eligible for intermediate supervision. Has no effect when `loss_frac=0`. |

### Training parameters: model capacity

| Parameter (default) | Meaning and impact |
|---|---|
| `disc_base_channels=64` | Width of the first discriminator stage. Higher improves capacity and raises memory/compute. |
| `disc_channel_multipliers=(1,2,4,8)` | Relative discriminator widths by resolution stage. It also controls discriminator depth through the tuple length. |
| `disc_timestep_embedding_dim=128` | Initial sinusoidal time-embedding width. |
| `disc_timestep_model_dim=128` | Learned time-conditioning width used by discriminator blocks. |
| `disc_plane_embedding_dim=128` | Embedding width for `xy/xz/yz` plane identity. |
| `disc_cond_hidden_dim=256` | Hidden width used to combine time and plane conditions. |
| `disc_dropout=0.0` | Discriminator dropout. Raising it regularizes D but can weaken fine-detail discrimination. |
| `disc_use_sn=True` | Applies spectral normalization to discriminator layers, usually improving adversarial stability at some compute cost. |
| `unet_num_channels=48` | Base width of the 3D U-Net. This strongly affects VRAM, speed, and checkpoint compatibility. |
| `unet_num_res_blocks=2` | Residual blocks per U-Net level. More adds capacity and compute. |
| `unet_use_checkpoint=True` | Enables gradient checkpointing in the U-Net, trading extra recomputation for lower training memory. |

### Training parameters: EMA, logging, evaluation, and resume

| Parameter (default) | Meaning and impact |
|---|---|
| `ema_decay=0.999` | EMA retention factor. Values nearer one are smoother but respond more slowly to recent improvements. |
| `ema_start_step=500` | Global step after which EMA updates begin. Before this, the EMA remains the initialization copy. |
| `resume=True` | Loads the numerically latest `ckpt_epoch_*.pth` under the output path, including optimizer/discriminator state. If none exists, training starts fresh. |
| `eval_every=5` | Evaluation/figure cadence in epochs (midpoint sampling and PoreSpy descriptors). `0` disables epoch evaluation. No effect on training. |
| `save_every=5` | Full checkpoint cadence in epochs. `0` disables periodic full checkpoints, though final bare weights are still saved. |
| `grad_log_every=0` | Logs per-loss generator gradient magnitudes every N steps. `0` disables this costly diagnostic. |
| `flow_log_every=200` | Runs trajectory diagnostics every N steps. `0` disables them; each run requires several extra rollouts. |
| `flow_diag_seeds=4` | Number of independent trajectories used for terminal per-voxel variance diagnostics; code enforces at least two. |
| `flow_diag_spectrum_low_k=8` | Upper radial-frequency bin included in the diagnostic low-frequency power. |
| `flow_diag_spectrum_high_k=16` | Lower bin used for diagnostic high-frequency power. Tune both to the spatial scales of interest. |
| `pv_n_volumes=2` | Volumes used in the per-voxel monotonicity/straightness figure each epoch. |
| `pv_n_voxels=3000` | Random voxel traces plotted per selected volume. More produces a denser, heavier figure. |
| `sampler_ode_method="midpoint"` | ODE method passed to `torchdiffeq` during evaluation and final sampling. Check method support before changing it. |
| `sampler_ode_steps=64` | Number of ODE intervals from 0 to 1. Midpoint uses roughly two U-Net evaluations per interval; more steps improve numerical accuracy at proportional cost. |
| `eval_num_real_samples=64` | Maximum real crops fetched for preview/statistical evaluation. |
| `eval_num_fake_volumes=8` | Generated volumes used by intensity and structural evaluation. More reduces sampling noise and increases cost. |
| `eval_bin_threshold=0.0` | Threshold in model space for binary structural descriptors; `0` is the midpoint of normalized `[-1,1]` data. |
| `eval_descriptors=True` | Enables chord length, lineal path, pore size, and two-point-correlation comparisons when PoreSpy is installed. |

### Training parameters: trajectory regularization and DC conditioning

| Parameter (default) | Meaning and impact |
|---|---|
| `lambda_smooth=0.4` | On. Penalizes mean squared changes between consecutive velocities of the training unroll. Higher values smooth the learned path but can overconstrain texture transport. |
| `lambda_straight=0.0` | Penalizes deviation of each step velocity from the detached endpoint displacement. It directly encourages straight trajectories. |
| `sigma_dc=0.14` | Standard deviation of scalar/spatial DC offsets. `0` restores a plain IID Gaussian prior; larger values broaden requested porosity/intensity and may leave the training distribution. |
| `lambda_div=0.0` | Matches batch standard deviation of per-volume terminal means to `sigma_target`. Requires batches of at least two and can be noisy with small batches. |
| `sigma_target=0.0936` | Desired cross-volume standard deviation in raw model-output space, used only when `lambda_div>0`. Estimate it consistently from the target material. |
| `lambda_dc_anchor=0.15` | Makes local/global terminal means respond to the injected DC field. It prevents the generator from ignoring `c`. |
| `dc_anchor_mode="projection"` | `projection`: the centred output is split into a part along `c` and a remainder; only the gain along `c` is held at `dc_anchor_target`, between volumes and within volumes (`dc_anchor_pool` blocks). Texture and natural porosity spread are not penalised, and batches with `c = 0` are unconstrained. `legacy`: the anchor before 30 Oct 2026, which penalised every deviation of the block means from `c` (towards a uniform output in `none` batches). |
| `dc_anchor_target=1.0` | Output response per unit of `c`, in raw output units, held by the anchor. |
| `div_warmup_steps=500` | Linear ramp duration for diversity and DC-anchor weights. `0` applies their full weights immediately. |
| `spatial_dc=True` | Enables a batch-level mixture of no DC, scalar DC, and spatial DC. False always selects scalar mode, subject to `sigma_dc`. |
| `mix_none=0.4` | Relative chance of plain IID noise, retaining unconditional sharpness. |
| `mix_scalar=0.3` | Relative chance of a constant per-volume DC field, teaching global porosity control. |
| `mix_spatial=0.3` | Relative chance of a smooth spatial field, teaching local porosity control. The three weights are normalized and need not sum to one, but must have a positive total. |
| `spatial_corr_len_min=4.0` | Minimum Gaussian smoothing sigma, in voxels, for random spatial fields. Smaller fields vary more rapidly. |
| `spatial_corr_len_max=10.0` | Maximum spatial-field smoothing sigma. It should be at least the minimum. |
| `dc_anchor_pool=4` | 3D average-pooling kernel used by the local anchor. Larger values constrain coarser local means; `1` or `spatial_dc=False` uses the global scalar path. |

### Training parameters: optional alternating ReFlow

| Parameter (default) | Meaning and impact |
|---|---|
| `use_reflow_cycle=False` | Enables alternating adversarial and ReFlow blocks inside `train.py`. False runs `n_epochs` adversarial epochs only. |
| `adv_epochs=10` | Adversarial epochs per cycle. |
| `reflow_epochs=10` | ReFlow regression epochs per cycle. |
| `reflow_buffer_refresh_epochs=5` | Regenerates endpoints from the current EMA every N ReFlow epochs. Frequent refreshes track the changing model but add sampling. |
| `reflow_teacher="unroll"` | Integrator for the buffer endpoints. `unroll`: the training Euler unroll (`unroll_steps` calls), the outputs the critic trained. `ode`: midpoint with `sampler_ode_steps` (2 calls per step), the behaviour before 30 Oct 2026. |
| `reflow_gen_batch=16` | Batch size for generating the buffer (inference only). |
| `reflow_gen_amp=True` | bf16 autocast while generating the buffer. |
| `reflow_ema_decay=0.99` | EMA decay during ReFlow blocks. With 0.999 the EMA still carried about two thirds of its pre-block weights at the end of a 420-step block, so the refresh teacher and the EMA after the block lagged. |
| `reflow_init_from_ema=True` | At the start of each ReFlow block the student is set to the teacher (the EMA). |
| `reflow_warmup_steps=50` | Linear warmup of the fresh ReFlow optimizer at the start of each block. |
| `reflow_t_grid_frac=0.5` | Share of regression times drawn from the times the few-step sampler queries (`k * unroll_dt`); the rest uniform. |
| `num_cycles=3` | Number of adversarial/ReFlow block pairs. |
| `reflow_buffer_size=1024` | Number of `(x0,x1)` pairs (about 2 GiB on disk at 64^3). Larger buffers diversify regression but consume disk/RAM and make assignment quadratic in pair count. |
| `reflow_lr=1.5e-4` | Learning rate of the fresh AdamW optimizer used during each ReFlow block. |
| `reflow_batch_size=6` | ReFlow regression batch size; reduce on OOM. |
| `reflow_t_eps=1e-4` | Uniform regression times are drawn from `[eps, 1-eps]`. |
| `reflow_save_every=2` | Declared in the shared arguments. Standalone `reflow.py` uses it; the integrated cycle instead checkpoints through the general `save_every` cadence. |
| `reflow_reassign_pairs=True` | Uses a minimum-cost one-to-one source–endpoint assignment before regression. It preserves both marginals while shortening pair distances. Logged: cost ratio and the share of pairs that changed partner, per prior mode. |
| `reflow_reassign_within_mode=True` | Re-pairs only within one prior mode (none / scalar / spatial), so an `x0` with a spatial `c` pattern keeps an endpoint generated with one. |
| `reflow_assignment_device="auto"` | Device for pairwise full-volume distance blocks: `auto`, `cpu`, `cuda`, or a CUDA index. The final Hungarian solver runs on the CPU matrix. |
| `reflow_assignment_batch=8` | Block width for distance computation. Lower reduces accelerator memory; it does not reduce the full `N x N` CPU cost matrix or quadratic work. |

## Standalone ReFlow

Use standalone ReFlow when adversarial training is complete and you want a separately controlled straightening stage:

```bash
REFLOW_TRAIN_MODULE=train python reflow.py \
  --reflow_ckpt outputs/cfm/p3D/ckpt_epoch_0090.pth \
  --dataset p3D \
  --output_dir outputs \
  --reflow_epochs 10 \
  --reflow_buffer_size 256 \
  --exp p3d_reflow
```

On PowerShell, set `$env:REFLOW_TRAIN_MODULE="train"` first. The standalone script inherits **all** `train.py` parameters above because `ReflowArguments` extends `ScriptArguments`. In particular, pass architecture and prior settings that match the checkpoint; the saved argument dictionary is read but is not automatically applied, apart from checkpoint `input_shape`.

Standalone-only or overridden parameters are:

| Parameter (default) | Meaning and impact |
|---|---|
| `reflow_ckpt=""` | Required path to a full or bare generator checkpoint. A full checkpoint is preferable because it carries EMA weights and shape. |
| `reflow_init_from_ema=True` | Initializes the trainable model from EMA weights. False starts it from raw generator weights; the frozen target and tracked EMA still start from EMA when present. |
| `reflow_buffer_dir="reflow_buffer"` | Subdirectory under `output_dir/cfm/dataset` for disk-backed pair shards. Refreshing replaces the generated pair files. |
| `reflow_save_every=2` | Writes a rich ReFlow checkpoint every N ReFlow epochs; `0` keeps only final bare weights. |
| `reflow_reassign_pairs=True` | Enables complete-buffer Hungarian reassignment. Disable for standard self-generated ReFlow pairs. |
| `reflow_assignment_device="auto"` | Device used to calculate distance blocks. CPU avoids GPU pressure but is slower. |
| `reflow_assignment_batch=8` | Pairwise distance block size and main temporary-memory control. |

Outputs include `reflow_ckpt_epoch_*.pth`, `reflow_ckpt_ema.pth`, `reflow_final.pth`, `reflow_final_ema.pth`, buffer shards, trajectory diagnostics, and volume figures.

## Unconditional 3D sampling

Edit the `CONFIG` block in `sample_3d.py`, then run:

```bash
SAMPLER_TRAIN_MODULE=train python sample_3d.py
```

For a full checkpoint, EMA is preferred and saved architecture/shape values are used where implemented. For a bare state dictionary, the script infers input channels from the first convolution and relies on the configured volume size and architecture.

| Setting (current default) | Meaning and impact |
|---|---|
| `CKPT_PATH=...ckpt_epoch_0050.pth` | Full checkpoint or bare state dictionary to load. Must exist. |
| `OUTPUT_DIR="sample_outputs"` | Destination for arrays and previews. |
| `N_SAMPLES=150` | Total volumes. Directly determines output-array size and total runtime. |
| `VOLUME_SIZE=64` | Fallback cube side when checkpoint shape is absent. Must match training for bare weights. |
| `IN_CHANNELS=1` | Fallback channel count; normally inferred from weights. |
| `SAMPLER_ODE_METHOD="midpoint"` | Integration method. Midpoint gives two model evaluations per step and is more accurate than Euler at equal step count. |
| `SAMPLER_ODE_STEPS=16` | ODE intervals. More improves convergence but raises runtime linearly. |
| `OVERRIDE_SAMPLER_FROM_CONFIG=True` | True forces method/steps above; false lets full-checkpoint arguments take precedence. |
| `UNET_NUM_CHANNELS=48` | Fallback base U-Net width. Must exactly match the checkpoint. Full-checkpoint arguments override it. |
| `UNET_NUM_RES_BLOCKS=2` | Fallback residual blocks per level; also must match. |
| `BATCH_SIZE=8` | Initial sampling batch and primary VRAM control. |
| `AUTO_BATCH=True` | On CUDA OOM, halves the batch and retries. It does not recover from non-memory errors. |
| `MIN_BATCH_SIZE=1` | Smallest automatic retry batch. |
| `USE_AMP=True` | Uses CUDA bfloat16 autocast to reduce memory. |
| `SEED=42` | Reproduces initial noise and DC draws. |
| `SAVE_NPY=True` | Saves all samples to `generated_volumes.npy` and DC values to `dc_latent_c.npy`. |
| `N_PNG_PREVIEWS=3` | Number of samples with raw and normalized three-plane previews; `0` disables them. |
| `SAVE_MIDSLICE_PNG=True` | Saves a normalized central-XY grid over all generated samples. Large `N_SAMPLES` can produce a very large image. |
| `TRAIN_MODULE` | Module providing the model and sampler. In this checkout set environment variable `SAMPLER_TRAIN_MODULE=train`. |
| `SIGMA_DC=0.12` | Standard deviation of per-volume scalar offsets. `None` reads the checkpoint value; `0` disables random offsets. Match training/deployment calibration. |
| `MEAN_DC=0.15` | Mean scalar offset. Nonzero values shift all requested global intensities. Note: when `SIGMA_DC<=0`, the current code records this value but does **not** add it to `x_init`. |

## Spatially conditioned sampling

This workflow first builds low-frequency fields, then samples with `x0 = eps + c(x)`:

```bash
python make_c_fields.py
SAMPLER_TRAIN_MODULE=train python sample_conditioned.py
```

### `make_c_fields.py` parameters

| Setting (current default) | Meaning and impact |
|---|---|
| `OUTPUT_DIR="c_fields"` | Writes `c_*.npy`, previews, and `manifest.csv` here. |
| `VOLUME_SIZE=64` | Field side length. It must match the sampler/checkpoint volume shape. |
| `IN_CHANNELS=1` | Informational legacy setting. The current builders do not read it and always save one channel with shape `(1,D,H,W)`. |
| `C_MEAN_OFFSET=-0.147` | Background DC offset corresponding to the calibrated material mean. Poor calibration shifts every conditioned result. |
| `C_DELTA=0.15` | Feature deviation around the background. Larger values increase requested contrast but risk off-manifold outputs. |
| `FEATURE_SIGN="both"` | Emits positive, negative, or both feature directions. Accepted values are `"+1"`, `"-1"`, and `"both"`. |
| `EMIT_OPPOSITE=True` | Adds `_inv` fields reflected through `C_MEAN_OFFSET`, useful for testing response symmetry. |
| `SMOOTH_SIGMA=5.0` | Gaussian smoothing sigma in voxels for most fields. Higher values create gentler, larger-scale transitions. |
| `RENORM_LOCALIZED=True` | Restores localized features to `C_DELTA` after smoothing, preventing blur from shrinking their amplitude. |
| `EMIT_STRUCTURED=True` | Generates uniform, axial ramp, half-split, and random-smooth families. |
| `EMIT_LOCALIZED=True` | Generates signed blobs, tubes, bands, and paired blobs. |
| `EMIT_SWEEPS=True` | Generates radius sweeps to estimate the smallest controllable feature scale. |
| `EMIT_OFF_VOCAB=True` | Generates intentionally extreme tests. These probe model limits and are not normal production conditions. |
| `TUBE_RADII_SWEEP=[.06,.10,.15,.20]` | Tube Gaussian radii as fractions of the unit cube. Larger values affect broader regions. |
| `BLOB_RADII_SWEEP=[.10,.15,.20,.28]` | Blob Gaussian radii as fractions of the unit cube. |
| `RANDOM_SMOOTH_SIGMA=10.0` | Correlation scale for the random field before standardization/clipping. |
| `OFF_VOCAB_EXTREME=0.8` | Magnitude added/subtracted for extreme uniform requests. Large values may destabilize or be ignored by the learned prior. |
| `SEED=0` | Controls the random-smooth template. |

Positive/negative only indicate the direction of the model-space offset. Confirm which direction represents more pore for the normalization and phase convention of a particular dataset.

### `sample_conditioned.py` parameters

| Setting (current default) | Meaning and impact |
|---|---|
| `CKPT_PATH=.../ckpt_ema.pth` | Checkpoint used for all templates. |
| `C_FIELDS_DIR="c_fields"` | Directory scanned for `c_*.npy`. |
| `OUTPUT_DIR="conditioned_outputs"` | Destination for volumes, three-plane views, local checks, flow traces, and summary CSV. |
| `N_PER_TEMPLATE=4` | Samples per conditioning field. More better exposes stochastic variation. |
| `VOLUME_SIZE=64`, `IN_CHANNELS=1` | Fallback shape for bare checkpoints. Fields with mismatched spatial shape are skipped. |
| `UNET_NUM_CHANNELS=48`, `UNET_NUM_RES_BLOCKS=2` | Fallback checkpoint architecture; full-checkpoint arguments override them. |
| `SAMPLER_ODE_METHOD="midpoint"`, `SAMPLER_ODE_STEPS=64` | Deployment integrator. More steps increase accuracy and cost. |
| `OVERRIDE_SAMPLER_FROM_CONFIG=False` | False uses saved sampler settings from a full checkpoint; true forces local settings. |
| `RECORD_FLOW=True` | Saves one trajectory CSV/plot per template and checks for non-finite states. This adds a separate diagnostic rollout. |
| `FLOW_STEPS=64` | Midpoint steps in that diagnostic rollout. Match the deployment sampler for comparable traces. |
| `LOCAL_CHECK_SIGMA=6.0` | Blur used when correlating prescribed `c` with achieved local intensity. Larger values judge coarser control. |
| `BATCH_SIZE=4` | Initial batch; the script halves it automatically on CUDA OOM down to one. |
| `USE_AMP=True` | Enables bfloat16 sampling on CUDA. |
| `SEED=1234` | Base reproducibility seed. A template-name-derived term creates a distinct stream per template; Python hash randomization can vary that term between processes unless `PYTHONHASHSEED` is fixed. |
| `TRAIN_MODULE` | Set `SAMPLER_TRAIN_MODULE=train` in this checkout. |

Each template produces `<name>_volumes.npy`, a three-plane image, a local-control image, optional flow CSV/plot, and a row in `sample_summary.csv`.

## Guided inpainting / volume continuation

`inpaint_guidance.py` preserves known voxels along a time-dependent noisy-to-clean interpolant while the flow generates the unknown region. A cosine mask band avoids a hard statistical boundary. Optional SDEdit-style refinement re-noises and regenerates the seam.

```bash
SAMPLER_TRAIN_MODULE=train python inpaint_guidance.py
```

Input files are `.npy` cubes in `GT_DIR`, either `(D,H,W)` or `(1,D,H,W)`.

| Setting (current default) | Meaning and impact |
|---|---|
| `CKPT_PATH=...ckpt_epoch_0060.pth` | Full or bare checkpoint. EMA is preferred when present. |
| `GT_DIR=...carbonate_inpainting_dataset` | Folder of known reference cubes; the default is machine-specific. |
| `OUTPUT_DIR="inpaint_out"` | Destination for generated arrays, per-sample slices, and assessment CSV. |
| `N_SAMPLES=16` | Maximum number of sorted GT files to process. |
| `MASK_MODE="slab_z"` | Known geometry: `slab_z` keeps initial z slices, `half` keeps half the z depth, and `corner` keeps the union of three face slabs. |
| `OVERLAP=21` | Fully known slab depth for `slab_z`/`corner`. It is ignored by `half`, which uses `D/2`. |
| `SEAM_BLEND_BAND=6` | Cosine transition width after the known region. `0` is hard replacement; wider bands reduce seams but negotiate more voxels instead of preserving them exactly. |
| `VOLUME_SIZE=64`, `IN_CHANNELS=1` | Fallback shape for bare checkpoints. Every GT cube must match it. |
| `UNET_NUM_CHANNELS=48`, `UNET_NUM_RES_BLOCKS=2` | Fallback U-Net architecture. |
| `SAMPLER_ODE_METHOD="midpoint"`, `SAMPLER_ODE_STEPS=64` | Guided integration scheme and resolution. Euler is used for any method name other than `midpoint` in this script. |
| `OVERRIDE_SAMPLER_FROM_CONFIG=True` | True forces local integration settings; false accepts those in a full checkpoint. |
| `SIGMA_DC=0.12` | Random scalar-DC spread used only when `MATCH_DC_TO_KNOWN=False`. `None` reads the checkpoint value. |
| `RESAMPLE_JUMPS=0` | Reserved RePaint setting; it is declared but currently **unused**. Refinement is controlled by `REFINE_ROUNDS`. |
| `S2_MAX_R=32` | Maximum lag used for the final one-dimensional two-point-correlation comparison. |
| `SEAM_BAND=8` | Half-width around the seam used by continuity metrics. It does not change generation. |
| `BATCH_SIZE=4` | Initial inpainting batch; automatically halved on CUDA OOM. |
| `USE_AMP=True` | Enables CUDA bfloat16 autocast. |
| `SEED=20240607` | Controls source and refinement noise. |
| `TRAIN_MODULE` | Set `SAMPLER_TRAIN_MODULE=train` in this checkout. |
| `GT_TO_MODEL="minus1_1_from_gtrange"` | Maps each GT cube to model space. Alternatives are `unit_from_gtrange` and `none`. This must match training normalization. |
| `GT_LO=None`, `GT_HI=None` | Range endpoints for that mapping. `None` uses each cube's own min/max; fixed dataset-wide values preserve absolute inter-cube intensity differences. |
| `MATCH_DC_TO_KNOWN=True` | Conditions generated mean intensity on the known region's deviation from the corpus mean. Usually improves porosity continuity. |
| `REFINE_ROUNDS=1` | Number of re-noise/re-integrate seam refinements. `0` disables; more rounds increase cost and can drift. |
| `REFINE_T0=0.65` | Time to which the previous result is re-noised. Higher retains more of the result; lower regenerates more aggressively. |
| `CORPUS_MEAN=None` | Natural model-space output mean. `None` estimates it from the loaded GT set; an unconditional-model estimate is preferable when available. |
| `SPATIAL_C=True` | Uses the blurred local known structure as a spatial DC field. False uses one scalar offset per cube. Requires `MATCH_DC_TO_KNOWN=True` to matter. |
| `SPATIAL_C_BLUR=8.0` | Gaussian sigma for extracting low-frequency structure from the known region. |
| `SPATIAL_C_DECAY=16.0` | Voxel length over which the extrapolated field relaxes toward the corpus mean in the unknown region. Larger values propagate known porosity farther. |

The assessment reports known-region MAE, seam two-point-correlation MSE, porosity jump across the seam, population spread, and generated-vs-GT two-point-correlation MSE.

## Evaluation helpers

The two evaluation modules are libraries rather than command-line programs.

`flow_matching/eval.py` evaluates 2D images or middle slices and can save histogram/curve plots and JSON. Its `EvalConfig` parameters are:

| Parameter | Meaning |
|---|---|
| `seed=0` | Random patch sampling seed. |
| `threshold=0.5` | Binarization threshold; change to `0.0` for model outputs normalized to `[-1,1]`. |
| `max_patches=5000` | Upper number of real/generated patches used by sliced Wasserstein distance. More is steadier and slower. |
| `patch_size=16` | Square patch side. Larger patches measure longer-range structure and require more data/memory. |

`flow_matching/eval_3D.py` accepts `(B,1,D,H,W)` or scalar-volume arrays and evaluates central slices plus 3D porosity. Its `EvalConfig` uses `seed=0`, `threshold=0.0` (or `None` for automatic binarization), `patch_size=16`, and `max_patches=2048`, with the same effects described above.

## Output conventions and checkpoint compatibility

- Volumes use `(B,C,D,H,W)`; saved conditioning fields use `(C,D,H,W)`.
- Array axes are `(z,y,x)`. `xy` slices fix z, `xz` slices fix y, and `yz` slices fix x.
- Training images and normal model outputs use approximately `[-1,1]`.
- Full checkpoints are the safest interchange format because they include `input_shape` and arguments. Bare state dictionaries require manually matching U-Net width, block count, channels, and volume size.
- Prefer EMA weights for evaluation and deployment; raw weights are useful for debugging training responsiveness.
- A midpoint step evaluates the U-Net twice. Thus 64 midpoint steps are about 128 neural-function evaluations.

## Archived experiments

The `archive/` directory records exploratory work and may contain stale filenames, paths, device assumptions, or APIs. Use it as research provenance rather than the primary interface:

| File | Historical purpose |
|---|---|
| `train.py` | Earlier adversarial trainer superseded by root `train.py`. |
| `distill.py` | Few-step student distillation against a high-step teacher. |
| `nfe_sweep.py` | Quality-versus-number-of-function-evaluations sweep. |
| `sampling_test.py`, `sampling_test_v2.py`, `tes_controllability.py` | DC-offset sensitivity and empirical calibration experiments. |
| `cfields_*export*.py` | Conditioned sampling and NumPy/legacy-VTK export for ParaView. |
| `animate_flow_3d.py`, `preview_render.py`, `render_utils.py` | 3D flow rendering and animation utilities. |
| `inflate_2d_to_3d.py` | Inflates 2D convolution kernels into a 3D checkpoint. |
| `train_reflow_2d.py`, `plot_comparison_2d.py` | Toy 2D flow/ReFlow experiments. |
| `sample.py`, `tmp.py` | Older one-off sampling and visualization scripts. |

## Practical tuning guide

- If training runs out of memory, reduce `batch_size`, then `adv_slices_per_sample`, or enable/keep `unet_use_checkpoint`; reducing `volume_size` changes the task itself.
- If the discriminator dominates, lower `disc_learning_rate`, reduce `n_critic`, increase regularization, or reduce discriminator width. If samples remain weak while D scores separate immediately, the same signs often apply.
- If all volumes have nearly identical porosity, verify `sigma_dc>0`, keep a modest `lambda_dc_anchor`, and measure `sigma_target` before enabling `lambda_div`.
- If conditioning fields are ignored, first test larger smooth features within a modest `C_DELTA`. Very sharp or extreme fields can be outside the learned material manifold.
- If samples change noticeably when increasing `sampler_ode_steps`, the current solver is under-resolved. If they do not, fewer steps may be sufficient; `archive/nfe_sweep.py` was built to test this.
- Keep training and sampling priors consistent. A model trained with scalar/spatial DC variation should be sampled with the intended DC distribution, and ReFlow buffers should use the same prior.
