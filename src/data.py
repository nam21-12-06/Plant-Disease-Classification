"""Dataset loading, fast C++ JPEG decoding, GPU batch augmentation, and DataLoaders."""

from __future__ import annotations

from collections import defaultdict
import math
import os
from pathlib import Path
import random
import re
from typing import Literal

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.io import ImageReadMode, decode_image

from src.config import (
    CLASS_NAMES,
    DEFAULT_BATCH_SIZE,
    DEFAULT_NUM_WORKERS,
    DEFAULT_SEED,
    IMG_SIZE,
    ModelSpec,
    TEST_IMAGES_DIR,
    TRAIN_DIR,
    VALID_DIR,
    infer_test_image_label,
)


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
_AUG_SUFFIX_RE = re.compile(r"_(?:\d+deg|flip\w*|new\w*).*$", re.IGNORECASE)


def extract_source_group_id(image_path: str | Path, class_name: str) -> str:
    """Return a canonical group ID linking augmented variants to their source image."""
    stem = Path(image_path).stem
    base_stem = _AUG_SUFFIX_RE.sub("", stem)
    return f"{class_name}::{base_stem}"


def build_transform(spec: ModelSpec, is_train: bool = False) -> transforms.Compose:
    """Build PIL preprocessing transform (used for single-image inference and Grad-CAM)."""
    ops: list[object] = [transforms.Resize(IMG_SIZE)]
    if is_train:
        ops.extend([
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=7),
        ])
    ops.extend([
        transforms.ToTensor(),
        transforms.Normalize(mean=spec.mean, std=spec.std),
    ])
    return transforms.Compose(ops)


def gpu_augment_batch(images: torch.Tensor, max_deg: float = 7.0) -> torch.Tensor:
    """Apply per-image random horizontal flip and rotation on a float32 batch tensor."""
    batch_size = images.shape[0]
    flip_mask = torch.rand((batch_size, 1, 1, 1), device=images.device) < 0.5
    images = torch.where(flip_mask, torch.flip(images, dims=[3]), images)

    max_rad = max_deg * (math.pi / 180.0)
    angles = (torch.rand(batch_size, device=images.device) * 2.0 - 1.0) * max_rad
    cos_a = torch.cos(angles)
    sin_a = torch.sin(angles)
    zeros = torch.zeros_like(angles)
    theta = torch.stack([cos_a, -sin_a, zeros, sin_a, cos_a, zeros], dim=1).view(batch_size, 2, 3)
    grid = F.affine_grid(theta, images.size(), align_corners=False)
    return F.grid_sample(images, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


class FastUint8LeafDataset(Dataset):
    """High-throughput dataset returning uint8 (3, H, W) tensors decoded via C++ libjpeg."""

    def __init__(self, samples: list[tuple[Path, int]]) -> None:
        self.samples = [(str(path), label) for path, label in samples]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        path, label = self.samples[index]
        img = decode_image(path, mode=ImageReadMode.RGB)
        # Resize only when needed (rare in this dataset -- most images are already 256x256).
        # Use float32 for CPU interpolate compatibility (Windows does not support float16 on CPU).
        if img.shape[1] != IMG_SIZE[0] or img.shape[2] != IMG_SIZE[1]:
            img = torch.nn.functional.interpolate(
                img.unsqueeze(0).float(),
                size=IMG_SIZE,
                mode="bilinear",
                align_corners=False,
            ).squeeze(0).to(torch.uint8)
        return img, label


def _scan_class_directory(root_dir: Path) -> list[tuple[Path, int]]:
    """Scan a class-structured directory quickly using os.scandir."""
    if not root_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {root_dir}")

    class_to_idx = {name: idx for idx, name in enumerate(CLASS_NAMES)}
    samples: list[tuple[Path, int]] = []

    with os.scandir(root_dir) as cls_entries:
        cls_dirs = sorted((e for e in cls_entries if e.is_dir()), key=lambda e: e.name)

    for cls_entry in cls_dirs:
        if cls_entry.name not in class_to_idx:
            raise ValueError(f"Unexpected class directory '{cls_entry.name}' in {root_dir}")
        label = class_to_idx[cls_entry.name]
        with os.scandir(cls_entry.path) as file_entries:
            files = sorted(
                (
                    Path(e.path)
                    for e in file_entries
                    if e.is_file() and os.path.splitext(e.name)[1].lower() in IMAGE_EXTENSIONS
                ),
                key=lambda p: p.name,
            )
        for file_path in files:
            samples.append((file_path, label))

    return samples


def load_split_samples(
    split_mode: Literal["official", "grouped"] = "grouped",
    val_ratio: float = 0.2,
    seed: int = DEFAULT_SEED,
) -> tuple[list[tuple[Path, int]], list[tuple[Path, int]], dict[str, int]]:
    """Load train and validation sample lists under official or leak-free grouped split."""
    official_train = _scan_class_directory(TRAIN_DIR)
    official_valid = _scan_class_directory(VALID_DIR)

    if split_mode == "official":
        stats = {
            "train_images": len(official_train),
            "val_images": len(official_valid),
            "train_groups": len({extract_source_group_id(p, CLASS_NAMES[y]) for p, y in official_train}),
            "val_groups": len({extract_source_group_id(p, CLASS_NAMES[y]) for p, y in official_valid}),
        }
        return official_train, official_valid, stats

    if split_mode != "grouped":
        raise ValueError(f"Unsupported split_mode '{split_mode}'. Use 'official' or 'grouped'.")

    rng = random.Random(seed)
    by_class_group: dict[int, dict[str, list[tuple[Path, int]]]] = defaultdict(lambda: defaultdict(list))

    for path, label in official_train + official_valid:
        group_id = extract_source_group_id(path, CLASS_NAMES[label])
        by_class_group[label][group_id].append((path, label))

    train_samples: list[tuple[Path, int]] = []
    val_samples: list[tuple[Path, int]] = []
    train_groups = 0
    val_groups = 0

    for label in sorted(by_class_group.keys()):
        groups = sorted(by_class_group[label].keys())
        rng.shuffle(groups)
        n_val = max(1, int(round(len(groups) * val_ratio)))
        val_group_set = set(groups[:n_val])

        for g in groups:
            items = by_class_group[label][g]
            if g in val_group_set:
                val_samples.extend(items)
                val_groups += 1
            else:
                train_samples.extend(items)
                train_groups += 1

    stats = {
        "train_images": len(train_samples),
        "val_images": len(val_samples),
        "train_groups": train_groups,
        "val_groups": val_groups,
    }
    return train_samples, val_samples, stats


def load_test_samples(test_dir: Path = TEST_IMAGES_DIR) -> list[tuple[Path, int]]:
    """Load the 33 unseen test images with labels parsed from filenames."""
    if not test_dir.exists():
        raise FileNotFoundError(f"Test images directory not found: {test_dir}")

    class_to_idx = {name: idx for idx, name in enumerate(CLASS_NAMES)}
    samples: list[tuple[Path, int]] = []
    for path in sorted(test_dir.iterdir()):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            label_name = infer_test_image_label(path.name)
            samples.append((path, class_to_idx[label_name]))
    return samples


def prepare_batch_on_device(
    images: torch.Tensor,
    mean_tensor: torch.Tensor,
    std_tensor: torch.Tensor,
    device: torch.device,
    is_train: bool = False,
) -> torch.Tensor:
    """Move uint8 batch to device, scale to [0, 1], optionally augment on GPU, and normalize."""
    x = images.to(device, non_blocking=True).float().div_(255.0)
    if is_train:
        x = gpu_augment_batch(x)
    x = (x - mean_tensor) / std_tensor
    if device.type == "cuda":
        x = x.contiguous(memory_format=torch.channels_last)
    return x


def make_norm_tensors(
    spec: ModelSpec,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Create broadcastable mean and std tensors on the target device."""
    mean_t = torch.tensor(spec.mean, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    std_t = torch.tensor(spec.std, dtype=torch.float32, device=device).view(1, 3, 1, 1)
    return mean_t, std_t


def create_dataloaders(
    spec: ModelSpec,
    split_mode: Literal["official", "grouped"] = "grouped",
    batch_size: int = DEFAULT_BATCH_SIZE,
    num_workers: int = DEFAULT_NUM_WORKERS,
    val_ratio: float = 0.2,
    seed: int = DEFAULT_SEED,
) -> tuple[DataLoader, DataLoader, dict[str, int]]:
    """Create fast uint8 training and validation DataLoaders."""
    del spec  # Normalization and GPU augmentation happen after H2D transfer.
    train_samples, val_samples, stats = load_split_samples(
        split_mode=split_mode,
        val_ratio=val_ratio,
        seed=seed,
    )

    train_ds = FastUint8LeafDataset(train_samples)
    val_ds = FastUint8LeafDataset(val_samples)

    pin_memory = torch.cuda.is_available()
    # persistent_workers keeps alive between epochs (avoids spawn overhead each epoch).
    # prefetch_factor=2 is the minimum; reduces RAM vs default=4 especially on Windows.
    # With num_workers=0 (single process) prefetch_factor must be None.
    persistent = num_workers > 0
    prefetch = 2 if num_workers > 0 else None

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        pin_memory_device="cuda:0" if pin_memory else "",
        persistent_workers=persistent,
        prefetch_factor=prefetch,
        drop_last=True,  # Avoid a tiny last batch that wastes GPU cycles.
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        pin_memory_device="cuda:0" if pin_memory else "",
        persistent_workers=persistent,
        prefetch_factor=prefetch,
    )
    return train_loader, val_loader, stats
