# image_datasets_p3D.py
#
# 2D plane dataset for adversarial training of a 3D generator.
#
# Returns:
#   image:    [C, H, W]
#   plane_id: int in {0,1,2} corresponding to {"xy","xz","yz"}
#
# Expected folder structure:
#   root/
#     xy/
#       *.png / *.jpg / *.jpeg
#     xz/
#       *.png / *.jpg / *.jpeg
#     yz/
#       *.png / *.jpg / *.jpeg
#
# Notes:
# - This dataset is intended for the discriminator's REAL samples.
# - The generator still produces 3D volumes; fake 2D slices are extracted from them separately.
# - Transforms should output tensors of shape [C, image_size, image_size].

from __future__ import annotations

import random
from collections.abc import Callable
from pathlib import Path
from typing import Literal

from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision.datasets import CIFAR10, MNIST, CelebA, FashionMNIST
from torchvision.transforms import InterpolationMode
from torchvision.transforms.v2 import (
    Compose,
    Normalize,
    RandomHorizontalFlip,
    Resize,
    ToDtype,
    ToImage,
    RandomCrop,
    CenterCrop,
)
from torchvision.utils import save_image


Orientation = Literal["xy", "xz", "yz"]


class Plane2DDataset(Dataset):
    """
    Real 2D plane dataset for adversarial training.

    Each sample is a single 2D crop plus its plane id:
      0 -> xy
      1 -> xz
      2 -> yz
    """

    ORIENTS: tuple[Orientation, ...] = ("xy", "xz", "yz")
    ORIENT_TO_ID = {"xy": 0, "xz": 1, "yz": 2}

    def __init__(
        self,
        root: Path,
        transform: Callable | None,
        synthetic_length: int | None = None,
        choose_orientation: Literal["random", "cycle"] = "random",
        seed: int = 0,
        per_orient_roots: dict[Orientation, Path] | None = None,
        file_suffixes: tuple[str, ...] = (".png", ".jpg", ".jpeg"),
    ):
        self.root = Path(root)
        self.transform = transform
        self.choose_orientation = choose_orientation
        self.rng = random.Random(seed)
        self._cycle_idx = 0

        if self.transform is None:
            raise ValueError("transform must be provided and must return a torch.Tensor [C,H,W].")
        if self.choose_orientation not in ("random", "cycle"):
            raise ValueError("choose_orientation must be 'random' or 'cycle'.")

        # Resolve per-orientation roots
        if per_orient_roots is None:
            per_orient_roots = {o: self.root / o for o in self.ORIENTS}
        self.per_orient_roots = {o: Path(p) for o, p in per_orient_roots.items()}

        # Collect files
        self.samples_by_orient: dict[Orientation, list[Path]] = {}
        self.flat_samples: list[tuple[Path, int]] = []

        for o in self.ORIENTS:
            r = self.per_orient_roots[o]
            if not r.is_dir():
                raise FileNotFoundError(f"Orientation folder not found: {r}")

            files = sorted([p for p in r.iterdir() if p.suffix.lower() in file_suffixes])
            if not files:
                raise ValueError(f"No image files found in {r} (suffixes={file_suffixes}).")

            self.samples_by_orient[o] = files
            pid = self.ORIENT_TO_ID[o]
            for f in files:
                self.flat_samples.append((f, pid))

        if synthetic_length is None:
            self._length = len(self.flat_samples)
        else:
            self._length = int(synthetic_length)
            if self._length <= 0:
                raise ValueError("synthetic_length must be > 0.")

        self.classes = ["xy", "xz", "yz"]
        self.targets = [pid for _, pid in self.flat_samples]

    def __len__(self) -> int:
        return self._length

    def _choose_orientation(self) -> Orientation:
        if self.choose_orientation == "cycle":
            o = self.ORIENTS[self._cycle_idx % len(self.ORIENTS)]
            self._cycle_idx += 1
            return o
        return self.ORIENTS[self.rng.randrange(len(self.ORIENTS))]

    def _load_image(self, path: Path) -> torch.Tensor:
        img = Image.open(path).convert("L")
        x = self.transform(img)
        if not isinstance(x, torch.Tensor):
            raise TypeError("transform must return a torch.Tensor.")
        if x.ndim != 3:
            raise ValueError(f"Expected transformed image shape [C,H,W], got {tuple(x.shape)}")
        return x

    def __getitem__(self, idx: int):
        # Synthetic online sampling mode: choose a plane first, then choose a random image from that plane
        if self._length != len(self.flat_samples):
            orient = self._choose_orientation()
            plane_id = self.ORIENT_TO_ID[orient]
            path = self.samples_by_orient[orient][self.rng.randrange(len(self.samples_by_orient[orient]))]
            image = self._load_image(path)
            return image, plane_id

        # Standard finite dataset mode
        path, plane_id = self.flat_samples[idx]
        image = self._load_image(path)
        return image, plane_id


def get_image_dataset(
    dataset_name: str,
    root: str | Path | None = None,
    train: bool = True,
    transform: Callable | None = None,
    synthetic_length: int | None = None,
    choose_orientation: Literal["random", "cycle"] = "random",
) -> Dataset:
    """
    Dataset factory.

    For plane datasets, expects:
        root/xy/*.png, root/xz/*.png, root/yz/*.png

    Returns:
        (image, label) for classic datasets
        (image, plane_id) for plane dataset
    """
    default_root = Path(__file__).parents[2] / "data"
    root_path = Path(root) if root is not None else default_root

    if dataset_name == "mnist":
        return MNIST(root_path, train, transform, download=True)
    if dataset_name == "fashion_mnist":
        return FashionMNIST(root_path, train, transform, download=True)
    if dataset_name == "cifar10":
        return CIFAR10(root_path, train, transform, download=True)
    if dataset_name == "celeba":
        return CelebA(root_path, train, transform, download=True)

    # Treat every non-classic dataset as a 3-plane 2D dataset
    seed = 0 if train else 123
    data_root = Path(root) if root else Path("/export/home/aaouf/workspace/images/p3D")

    return Plane2DDataset(
        root=data_root,
        transform=transform,
        synthetic_length=synthetic_length,
        choose_orientation=choose_orientation,
        seed=seed,
    )


def get_train_transform(
    horizontal_flip: bool = False,
    normalize: bool = True,
    image_size: int | None = None,
    crop_size: int | None = None,
) -> Callable:
    """
    Train transform.

    Recommended:
      - crop_size=64, image_size=None   -> true 64x64 crops
      - crop_size=256, image_size=64    -> crop 256 then downsample to 64
    """
    transform_list = []

    if crop_size is not None:
        transform_list.append(RandomCrop((crop_size, crop_size)))

    if image_size is not None:
        transform_list.append(
            Resize((image_size, image_size), interpolation=InterpolationMode.BICUBIC, antialias=True)
        )

    transform_list.extend(
        [
            ToImage(),
            ToDtype(torch.float32, scale=True),  # [0,1]
        ]
    )

    if horizontal_flip:
        transform_list.append(RandomHorizontalFlip())

    if normalize:
        transform_list.append(Normalize((0.5,), (0.5,)))  # [-1,1]

    return Compose(transform_list)


def get_test_transform(
    normalize: bool = True,
    image_size: int | None = None,
    crop_size: int | None = None,
) -> Callable:
    """
    Test/preview transform.
    """
    transform_list = []

    if crop_size is not None:
        transform_list.append(CenterCrop((crop_size, crop_size)))

    if image_size is not None:
        transform_list.append(
            Resize((image_size, image_size), interpolation=InterpolationMode.BICUBIC, antialias=True)
        )

    transform_list.extend(
        [
            ToImage(),
            ToDtype(torch.float32, scale=True),
        ]
    )

    if normalize:
        transform_list.append(Normalize((0.5,), (0.5,)))

    return Compose(transform_list)


def save_real_grid(
    output_path: str | Path,
    dataset_name: str,
    root: str | Path | None = None,
    grid_size: int = 25,
    image_size: int | None = None,
    crop_size: int | None = None,
) -> Path:
    """
    Save a grid of real 2D crops for visual comparison.
    """
    n_samples = grid_size * grid_size
    transform = get_test_transform(image_size=image_size, crop_size=crop_size)

    dataset = get_image_dataset(
        dataset_name,
        root=root,
        train=True,
        transform=transform,
        synthetic_length=n_samples,
        choose_orientation="random",
    )

    images = []
    for i in range(n_samples):
        img, plane_id = dataset[i]
        images.append(img)

    batch = torch.stack(images, dim=0)

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_image(batch, output_path, nrow=grid_size, normalize=True)
    return output_path


if __name__ == "__main__":
    default_output = Path(__file__).parents[2] / "outputs" / "cfm" / "p3D" / "real_grid.png"
    saved_path = save_real_grid(
        output_path=default_output,
        dataset_name="p3D",
        root="/export/home/aaouf/workspace/images/p3D",
        grid_size=10,
        image_size=None,   # keep None if crop_size is already the target size
        crop_size=64,
    )
    print(f"Saved grid to {saved_path}")