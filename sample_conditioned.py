# =====================================================================
# cfields_sample.py  --  Spatially-conditioned sampling with flow diagnostics.
#
# For each c-field template: x0 = eps + c(x), run the midpoint ODE, save volumes.
# Adds two things over the basic sampler:
#
#   1) FLOW-TRAJECTORY METRICS. Re-runs the ODE step-by-step recording, per step:
#        - velocity norm  ||v_t||           (should be finite, smooth)
#        - state norm     ||x_t||
#        - step delta     ||x_{t+1}-x_t||
#      and flags non-finite / blow-up. This is how you SEE whether an off-vocab
#      c (extreme offset, pore-free void) destabilizes the trajectory vs the
#      prior just smoothly overriding it. Saved as <name>_flow.csv + a plot.
#
#   2) THREE-PLANE MIDSLICES (XY/XZ/YZ) per sample, not just XY, for a fuller
#      view of anisotropic features (a tube along x looks different per plane).
#
# Imports UNetModel + rollout_ode_midpoint from the training module. The flow
# metrics use a SEPARATE manual midpoint loop (so it can record intermediates)
# that mirrors the trainer's sampler; the saved volumes still come from the
# trainer's own rollout for fidelity.
#
# Edit CONFIG, then:  python cfields_sample.py
# =====================================================================

from __future__ import annotations

import os
import csv
import importlib
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

try:
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    _HAS_PLT = True
except Exception:
    _HAS_PLT = False

# =====================================================================
# CONFIG
# =====================================================================
CKPT_PATH = "outputs/cfm/final_mp-illite/ckpt_ema.pth"
C_FIELDS_DIR = "c_fields"
OUTPUT_DIR = "conditioned_outputs"

N_PER_TEMPLATE = 4
VOLUME_SIZE = 64
IN_CHANNELS = 1
UNET_NUM_CHANNELS = 48
UNET_NUM_RES_BLOCKS = 2
SAMPLER_ODE_METHOD = "midpoint"
SAMPLER_ODE_STEPS = 64
OVERRIDE_SAMPLER_FROM_CONFIG = False

RECORD_FLOW = True           # record + plot trajectory metrics (1 sample/template)
FLOW_STEPS = 64              # steps for the diagnostic loop (match sampler)
LOCAL_CHECK_SIGMA = 6.0      # smoothing for the prescribed-c vs achieved-local figure

BATCH_SIZE = 4
USE_AMP = True
SEED = 1234
TRAIN_MODULE = os.environ.get("SAMPLER_TRAIN_MODULE", "train")


# =====================================================================
T = importlib.import_module(TRAIN_MODULE)
UNetModel = T.UNetModel
rollout_ode_midpoint = T.rollout_ode_midpoint


def _extract_state_dict(obj):
    if isinstance(obj, dict) and ("ema_state_dict" in obj or "model_state_dict" in obj
                                  or "state_dict" in obj):
        sa = obj.get("args"); sh = obj.get("input_shape")
        if obj.get("ema_state_dict") is not None:
            return obj["ema_state_dict"], "EMA", sh, sa
        if obj.get("model_state_dict") is not None:
            return obj["model_state_dict"], "model", sh, sa
        return obj["state_dict"], "state_dict", sh, sa
    return obj, "bare", None, None


def build_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device("cuda:1")
    obj = torch.load(CKPT_PATH, map_location="cpu")
    sd, tag, shape, sa = _extract_state_dict(obj)
    print(f"Loaded weights [{tag}] from {Path(CKPT_PATH).name}")
    input_shape = tuple(shape) if shape is not None else (IN_CHANNELS, VOLUME_SIZE, VOLUME_SIZE, VOLUME_SIZE)
    method, steps = SAMPLER_ODE_METHOD, SAMPLER_ODE_STEPS
    nch, nrb = UNET_NUM_CHANNELS, UNET_NUM_RES_BLOCKS
    if sa is not None:
        if not OVERRIDE_SAMPLER_FROM_CONFIG:
            method = sa.get("sampler_ode_method", method); steps = int(sa.get("sampler_ode_steps", steps))
        nch = int(sa.get("unet_num_channels", nch)); nrb = int(sa.get("unet_num_res_blocks", nrb))
    sargs = SimpleNamespace(sampler_ode_method=method, sampler_ode_steps=steps)
    flow = UNetModel(input_shape, num_channels=nch, num_res_blocks=nrb, num_classes=1,
                     class_cond=False, dims=3, attention_resolutions="999999",
                     use_checkpoint=False, use_fp16=False, dropout=0.0).to(device)
    flow.load_state_dict(sd, strict=True); flow.eval()
    print(f"Model: ch={nch}, res_blocks={nrb}, shape={input_shape}, sampler={method}-{steps}")
    return flow, sargs, input_shape, device


@torch.no_grad()
def rollout(flow, sargs, x0, device):
    amp = (torch.autocast(device_type="cuda", dtype=torch.bfloat16)
           if (USE_AMP and device.type == "cuda") else nullcontext())
    with amp:
        return rollout_ode_midpoint(sargs, flow, x0).float().cpu()


@torch.no_grad()
def flow_trace(flow, x0, device, steps):
    """Manual midpoint integration recording per-step metrics. Mirrors the
    trainer's midpoint sampler. Returns a list of dicts."""
    amp = (torch.autocast(device_type="cuda", dtype=torch.bfloat16)
           if (USE_AMP and device.type == "cuda") else nullcontext())
    x = x0.clone()
    dt = 1.0 / steps
    rec = []
    with amp:
        for k in range(steps):
            t0 = torch.full((x.shape[0],), k * dt, device=device, dtype=torch.float32)
            v0 = flow(t=t0, x=x, y=None)
            x_mid = x + 0.5 * dt * v0
            t_mid = torch.full((x.shape[0],), (k + 0.5) * dt, device=device, dtype=torch.float32)
            v_mid = flow(t=t_mid, x=x_mid, y=None)
            x_next = x + dt * v_mid
            step = x_next - x
            rec.append({
                "step": k,
                "t": k * dt,
                "v_norm": float(v0.float().norm().item()),
                "x_norm": float(x.float().norm().item()),
                "step_norm": float(step.float().norm().item()),
                "x_mean": float(x.float().mean().item()),
                "finite": bool(torch.isfinite(x_next).all().item()),
            })
            x = x_next
    return rec, x


def _save_flow(rec, path_csv, path_png, name):
    with open(path_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rec[0].keys())); w.writeheader(); w.writerows(rec)
    broke = [r["step"] for r in rec if not r["finite"]]
    if _HAS_PLT:
        steps = [r["step"] for r in rec]
        fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
        ax[0].plot(steps, [r["v_norm"] for r in rec]); ax[0].set_title("||v||"); ax[0].set_xlabel("step")
        ax[1].plot(steps, [r["step_norm"] for r in rec]); ax[1].set_title("||?x|| per step"); ax[1].set_xlabel("step")
        ax[2].plot(steps, [r["x_mean"] for r in rec]); ax[2].set_title("x mean"); ax[2].set_xlabel("step")
        for a in ax:
            a.grid(alpha=0.3)
        title = f"flow: {name}" + ("  [NON-FINITE @ steps " + str(broke) + "]" if broke else "")
        fig.suptitle(title); fig.tight_layout()
        fig.savefig(path_png, dpi=110); plt.close(fig)
    return broke


@torch.no_grad()
def sample_cfield(flow, sargs, input_shape, device, c_field, n, seed):
    c = torch.from_numpy(c_field).to(device, dtype=torch.float32)
    out = torch.empty((n, *input_shape), dtype=torch.float32)
    g = torch.Generator(device=device).manual_seed(seed)
    i, bs = 0, BATCH_SIZE
    while i < n:
        b = min(bs, n - i)
        eps = torch.randn((b, *input_shape), generator=g, device=device)
        x0 = eps + c.unsqueeze(0)
        try:
            out[i:i + b] = rollout(flow, sargs, x0, device); i += b
            if device.type == "cuda":
                torch.cuda.empty_cache()
        except RuntimeError as e:
            if "out of memory" in str(e).lower() and device.type == "cuda" and bs > 1:
                torch.cuda.empty_cache(); bs = max(1, bs // 2); print(f"    [OOM] bs->{bs}"); continue
            raise
    return out


def three_plane_grid(vols, path, name):
    """For each sample, show XY/XZ/YZ mid-planes (rows=samples, cols=planes)."""
    if not _HAS_PLT:
        return
    n = vols.shape[0]; D, H, W = vols.shape[2], vols.shape[3], vols.shape[4]
    fig, ax = plt.subplots(n, 3, figsize=(7.5, 2.5 * n))
    if n == 1:
        ax = ax[None, :]
    for i in range(n):
        v = vols[i, 0].numpy()
        ax[i, 0].imshow(v[D // 2], cmap="gray"); ax[i, 0].set_ylabel(f"#{i}")
        ax[i, 1].imshow(v[:, H // 2], cmap="gray")
        ax[i, 2].imshow(v[:, :, W // 2], cmap="gray")
        if i == 0:
            ax[i, 0].set_title("XY mid"); ax[i, 1].set_title("XZ mid"); ax[i, 2].set_title("YZ mid")
        for j in range(3):
            ax[i, j].set_xticks([]); ax[i, j].set_yticks([])
    fig.suptitle(f"{name}: three-plane mid-slices")
    fig.tight_layout(); fig.savefig(path, dpi=110, bbox_inches="tight"); plt.close(fig)


def _smooth3d(vol, sigma):
    try:
        from scipy.ndimage import gaussian_filter
        return gaussian_filter(vol, sigma=sigma, mode="nearest")
    except Exception:
        return vol


def local_check(vols, c_field, path, name, sigma):
    """Prescribed c vs achieved LOCAL porosity, all three planes. Top row =
    prescribed c (the FIELD, so you can see the template); bottom row = the
    blurred local intensity of one generated volume. Title carries the corr.
    This is the visual that shows whether the model honored local DC and where."""
    if not _HAS_PLT:
        return None
    vol = vols[0, 0].numpy()
    c = c_field[0]
    local = _smooth3d(vol, sigma)
    c_s = _smooth3d(c, sigma)
    cs, ls = c_s.reshape(-1), local.reshape(-1)
    step = max(1, cs.size // 20000)
    cc = (float("nan") if (cs.std() < 1e-9 or ls.std() < 1e-9)
          else float(np.corrcoef(cs[::step], ls[::step])[0, 1]))
    D, H, W = vol.shape
    fig, ax = plt.subplots(2, 3, figsize=(11, 6.5))
    panels = [(c[D // 2], local[D // 2], "XY"),
              (c[:, H // 2], local[:, H // 2], "XZ"),
              (c[:, :, W // 2], local[:, :, W // 2], "YZ")]
    for j, (cimg, limg, ttl) in enumerate(panels):
        ax[0, j].imshow(cimg, cmap="coolwarm"); ax[0, j].set_title(f"prescribed c  {ttl}")
        ax[1, j].imshow(limg, cmap="gray"); ax[1, j].set_title(f"achieved local  {ttl}")
        for r in (0, 1):
            ax[r, j].set_xticks([]); ax[r, j].set_yticks([])
    fig.suptitle(f"{name}: prescribed c vs achieved local intensity  (corr={cc:.3f})")
    fig.tight_layout(); fig.savefig(path, dpi=110, bbox_inches="tight"); plt.close(fig)
    return cc


def main():
    torch.manual_seed(SEED); np.random.seed(SEED)
    out = Path(OUTPUT_DIR); out.mkdir(parents=True, exist_ok=True)
    flowdir = out / "flow"; flowdir.mkdir(exist_ok=True)
    flow, sargs, input_shape, device = build_model()
    print(f"Device: {device}\n")

    files = sorted(Path(C_FIELDS_DIR).glob("c_*.npy"))
    assert files, f"no c_*.npy in {C_FIELDS_DIR} (run cfields_make.py first)"
    print(f"{len(files)} templates\n")

    summary = []
    for f in files:
        name = f.stem[2:] if f.stem.startswith("c_") else f.stem
        c_field = np.load(f).astype(np.float32)
        if c_field.shape[1:] != tuple(input_shape[1:]):
            print(f"  SKIP {name}: shape {c_field.shape}"); continue

        # flow diagnostic on a single sample (cheap, 1 trajectory)
        broke = []
        if RECORD_FLOW:
            c_t = torch.from_numpy(c_field).to(device)
            eps = torch.randn((1, *input_shape), device=device)
            rec, _ = flow_trace(flow, eps + c_t.unsqueeze(0), device, FLOW_STEPS)
            broke = _save_flow(rec, flowdir / f"{name}_flow.csv",
                               flowdir / f"{name}_flow.png", name)

        vols = sample_cfield(flow, sargs, input_shape, device, c_field,
                             N_PER_TEMPLATE, seed=SEED + abs(hash(name)) % 100000)
        np.save(out / f"{name}_volumes.npy", vols.numpy())
        three_plane_grid(vols, out / f"{name}_3plane.png", name)
        cc = local_check(vols, c_field, out / f"{name}_localcheck.png", name, LOCAL_CHECK_SIGMA)

        gmean = float(vols.reshape(N_PER_TEMPLATE, -1).mean())
        flag = f"  FLOW-BROKE@{broke}" if broke else ""
        ccs = f"  local-corr={cc:.3f}" if (cc is not None and not np.isnan(cc)) else ""
        print(f"  [{name}] out_mean={gmean:+.4f}{ccs}{flag}")
        summary.append({"template": name, "out_mean": gmean,
                        "flow_broke": bool(broke), "broke_steps": broke})

    with open(out / "sample_summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["template", "out_mean", "flow_broke", "broke_steps"])
        w.writeheader()
        for s in summary:
            w.writerow(s)
    nbroke = sum(s["flow_broke"] for s in summary)
    print(f"\nDone. Volumes + 3-plane figs + flow traces in {out}/")
    print(f"Flow stability: {nbroke}/{len(summary)} templates had a non-finite step.")
    if nbroke:
        print("  -> off-vocab c destabilized the ODE for those; inspect flow/*.png.")
    else:
        print("  -> trajectory stayed finite everywhere (prior overrides c smoothly,")
        print("     it does not break the integrator). Inspect flow/*.png for ||v|| spikes.")


if __name__ == "__main__":
    main()
