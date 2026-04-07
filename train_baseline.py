"""
train_baseline.py
Train a randomly initialised ResNet-18 (no pretrained weights) using the
same CONFIG and pipeline as main training, for comparison with transfer learning.

Run:
    python train_baseline.py
"""

import os
import numpy as np

from train import train_phase, CONFIG
from dataset import get_all_dataloaders
from model import build_model


def train_baseline(config: dict = CONFIG) -> None:
    print("Loading datasets...")
    loaders = get_all_dataloaders(
        data_dir=config["data_dir"],
        batch_size=config["batch_size"],
        num_workers=config["num_workers"],
    )

    # Randomly initialised backbone — no ImageNet weights
    model, device = build_model(freeze_backbone=False, pretrained=False)

    shared = dict(
        model               = model,
        loaders             = loaders,
        device              = device,
        checkpoint_dir      = config["checkpoint_dir"],
        early_stop_patience = config["early_stop_patience"],
        lr_patience         = config["lr_patience"],
        lr_factor           = config["lr_factor"],
    )

    # Single phase — no head warm-up needed since there are no pretrained features
    total_epochs = config["phase1_epochs"] + config["phase2_epochs"]
    _, history = train_phase(
        **shared,
        num_epochs   = total_epochs,
        lr           = config["phase1_lr"],   # Same starting LR as transfer learning phase 1
        best_val_acc = 0.0,
        phase_name   = "Baseline (random init)",
    )

    out_path = os.path.join(config["checkpoint_dir"], "history_baseline.npy")
    np.save(out_path, history)
    print(f"Baseline history saved -> {out_path}")


if __name__ == "__main__":
    train_baseline()
