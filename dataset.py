"""
dataset.py
Chest X-Ray Pneumonia Classification — Dataset & DataLoader setup
"""

import os
from pathlib import Path

import numpy as np
from PIL import Image

import torch
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms


# ─────────────────────────────────────────────
# 1.  CONSTANTS
# ─────────────────────────────────────────────

# ImageNet statistics — safe default when using pretrained backbones
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

IMAGE_SIZE    = 224   # Input resolution expected by most pretrained models
BATCH_SIZE    = 32
NUM_WORKERS   = 4     # Increase if your machine has more CPU cores


# ─────────────────────────────────────────────
# 2.  TRANSFORMS
# ─────────────────────────────────────────────

def get_transforms(split: str) -> transforms.Compose:
    """
    Return the correct transform pipeline for each dataset split.

    Training  → augmentation  + preprocessing
    Val/Test  → preprocessing only (deterministic — no randomness)

    Args:
        split: one of 'train', 'val', 'test'

    Returns:
        A torchvision Compose transform pipeline.
    """
    if split == "train":
        return transforms.Compose([
            # --- Resize to model input ---
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),

            # --- Geometry: simulate natural patient/scanner variation ---
            transforms.RandomHorizontalFlip(),               # Chest X-rays are ~symmetric
            transforms.RandomRotation(degrees=10),           # Slight patient tilt (keep ≤15°)
            transforms.RandomAffine(
                degrees=0,
                translate=(0.05, 0.05),                      # Small shifts — off-centre scans
            ),

            # --- Pixel-level: simulate equipment & exposure variation ---
            transforms.ColorJitter(
                brightness=0.2,                              # Different exposure levels
                contrast=0.2,                                # Different machine contrast
            ),

            # --- Convert PIL → Tensor and normalise ---
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])

    else:  # 'val' or 'test'
        return transforms.Compose([
            transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ])


# ─────────────────────────────────────────────
# 3.  DATASET STATISTICS (optional utility)
# ─────────────────────────────────────────────

def compute_dataset_stats(data_dir: str, split: str = "train") -> tuple:
    """
    Compute per-channel mean and std from the training set.
    Use this if you want dataset-specific normalisation instead of ImageNet stats.

    Args:
        data_dir: root directory containing train/, val/, test/ subfolders
        split:    which split to compute stats from (should always be 'train')

    Returns:
        (mean, std) — each a list of 3 floats (R, G, B channels)

    Example:
        mean, std = compute_dataset_stats("data/", split="train")
    """
    # Load images without normalisation
    raw_transforms = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),   # Scales pixels to [0, 1]
    ])

    dataset = datasets.ImageFolder(
        root=os.path.join(data_dir, split),
        transform=raw_transforms,
    )

    loader = DataLoader(dataset, batch_size=64, shuffle=False, num_workers=NUM_WORKERS)

    mean = torch.zeros(3)
    std  = torch.zeros(3)
    n_samples = 0

    for images, _ in loader:
        # images shape: (batch, channels, H, W)
        batch_size = images.size(0)
        images = images.view(batch_size, 3, -1)           # Flatten H×W
        mean += images.mean(dim=2).sum(dim=0)
        std  += images.std(dim=2).sum(dim=0)
        n_samples += batch_size

    mean /= n_samples
    std  /= n_samples

    print(f"Computed mean: {mean.tolist()}")
    print(f"Computed std:  {std.tolist()}")
    return mean.tolist(), std.tolist()


# ─────────────────────────────────────────────
# 4.  DATASET LOADER
# ─────────────────────────────────────────────

def get_dataset(data_dir: str, split: str) -> datasets.ImageFolder:
    """
    Load a split of the X-ray dataset as a PyTorch ImageFolder dataset.

    Expects the following directory structure:
        data_dir/
            train/
                NORMAL/
                PNEUMONIA/
            val/
                NORMAL/
                PNEUMONIA/
            test/
                NORMAL/
                PNEUMONIA/

    Args:
        data_dir: root path to the dataset folder
        split:    'train', 'val', or 'test'

    Returns:
        ImageFolder dataset with the appropriate transforms applied.
    """
    split_path = Path(data_dir) / split

    if not split_path.exists():
        raise FileNotFoundError(
            f"Split folder not found: {split_path}\n"
            f"Make sure your data is structured as: {data_dir}/train/, val/, test/"
        )

    dataset = datasets.ImageFolder(
        root=str(split_path),
        transform=get_transforms(split),
    )

    print(f"[{split.upper()}] {len(dataset)} images | "
          f"Classes: {dataset.classes} | "
          f"Class-to-index: {dataset.class_to_idx}")

    return dataset


# ─────────────────────────────────────────────
# 5.  DATALOADER FACTORY
# ─────────────────────────────────────────────

def get_dataloader(
    data_dir: str,
    split: str,
    batch_size: int = BATCH_SIZE,
    num_workers: int = NUM_WORKERS,
) -> DataLoader:
    """
    Build a DataLoader for the given split.

    Args:
        data_dir:    root path to the dataset
        split:       'train', 'val', or 'test'
        batch_size:  number of images per batch
        num_workers: parallel workers for data loading

    Returns:
        A configured PyTorch DataLoader.
    """
    dataset = get_dataset(data_dir, split)
    shuffle = (split == "train")   # Only shuffle training data

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),   # Faster GPU transfer
        persistent_workers=True,   # ← add this
        prefetch_factor=4,         # ← and this (prefetch 4 batches per worker)
    )

    return loader


# ─────────────────────────────────────────────
# 6.  CONVENIENCE: get all three splits at once
# ─────────────────────────────────────────────

def get_all_dataloaders(
    data_dir: str,
    batch_size: int = BATCH_SIZE,
    num_workers: int = NUM_WORKERS,
) -> dict:
    """
    Load train, val, and test DataLoaders in one call.

    Args:
        data_dir:    root path to the dataset
        batch_size:  number of images per batch
        num_workers: parallel workers for data loading

    Returns:
        Dictionary with keys 'train', 'val', 'test' mapping to DataLoaders.

    Example:
        loaders = get_all_dataloaders("data/")
        for images, labels in loaders['train']:
            ...
    """
    return {
        split: get_dataloader(data_dir, split, batch_size, num_workers)
        for split in ["train", "val", "test"]
    }


# ─────────────────────────────────────────────
# 7.  QUICK SANITY CHECK
# ─────────────────────────────────────────────

def inspect_batch(data_dir: str, split: str = "train") -> None:
    """
    Load one batch and print shape/label info — use this to verify
    everything is wired up correctly before training.

    Args:
        data_dir: root path to the dataset
        split:    which split to inspect
    """
    loader = get_dataloader(data_dir, split, batch_size=8, num_workers=0)
    images, labels = next(iter(loader))

    print(f"\n── Batch Inspection ({split}) ──────────────────")
    print(f"  Image tensor shape : {images.shape}")   # (B, 3, 224, 224)
    print(f"  Labels             : {labels.tolist()}")
    print(f"  Pixel min / max    : {images.min():.3f} / {images.max():.3f}")
    print(f"  Dtype              : {images.dtype}")
    print("────────────────────────────────────────────────\n")


# ─────────────────────────────────────────────
# 8.  ENTRY POINT  (run directly for testing)
# ─────────────────────────────────────────────

if __name__ == "__main__":
    # ── Update this path to point at your dataset root ──
    DATA_DIR = "./Dataset/"

    # Load all three splits
    loaders = get_all_dataloaders(DATA_DIR)

    # Inspect a training batch
    inspect_batch(DATA_DIR, split="train")

    # Optional: compute your own dataset statistics
    # mean, std = compute_dataset_stats(DATA_DIR, split="train")
