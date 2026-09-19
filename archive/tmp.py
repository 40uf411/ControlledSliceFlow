#!/usr/bin/env python3
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from flow_matching.datasets.image_datasets_p3D_ad import get_image_dataset, get_train_transform

data_root = "/export/home/aaouf/workspace/images/boom_clay_2D_dataset"
out_path = "real_timestep_progression.png"

crop_size = 64
image_size = None
horizontal_flip = False
choose_orientation = "random"
unroll_steps = 8
unroll_dt = 0.125

dataset = get_image_dataset(
    "p3D",
    root=Path(data_root),
    train=True,
    transform=get_train_transform(
        horizontal_flip=horizontal_flip,
        image_size=image_size,
        crop_size=crop_size,
    ),
    synthetic_length=5000,
    choose_orientation=choose_orientation,
)

img, _ = dataset[0]          # [C,H,W], expected normalized like training data
img = img.unsqueeze(0)       # [1,C,H,W]

times = torch.tensor([i * unroll_dt for i in range(unroll_steps + 1)])
noise = torch.randn_like(img)

panels = []
for t in times:
    xt = (1.0 - t) * noise + t * img
    panels.append(xt[0].detach().cpu())

fig, axes = plt.subplots(1, len(panels), figsize=(2.0 * len(panels), 2.4))
fig.suptitle("Real image corrupted across flow-matching timesteps", fontsize=12)

for ax, panel, t in zip(axes, panels, times):
    x = panel.numpy()
    x = x[0] if x.shape[0] == 1 else np.transpose(x, (1, 2, 0))

    ax.imshow(x, cmap="gray", vmin=-1.0, vmax=1.0)
    ax.set_title(f"t={float(t):.3f}", fontsize=9)
    ax.axis("off")

plt.tight_layout()
plt.savefig(out_path, dpi=150, bbox_inches="tight")
plt.close()

print(f"saved: {out_path}")
