"""
train.py
Chest X-Ray Pneumonia Classification — Training Loop
"""

import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau

from dataset import get_all_dataloaders
from model import build_model


# ─────────────────────────────────────────────
# 1.  HYPERPARAMETERS
# ─────────────────────────────────────────────

CONFIG = {
    "data_dir":        "./Dataset/",
    "checkpoint_dir":  "./checkpoints/",
    "batch_size":      32,
    "num_workers":     4,

    # Phase 1 — train head only (backbone frozen)
    "phase1_epochs":   10,
    "phase1_lr":       1e-3,

    # Phase 2 — fine-tune full network (backbone unfrozen)
    "phase2_epochs":   10,
    "phase2_lr":       1e-5,

    # Scheduler: reduce LR when val loss plateaus
    "lr_patience":     3,
    "lr_factor":       0.5,

    # Early stopping: stop if val loss doesn't improve for this many epochs
    "early_stop_patience": 6,
}


# ─────────────────────────────────────────────
# 2.  ONE EPOCH OF TRAINING
# ─────────────────────────────────────────────

def run_epoch(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    phase: str,
) -> tuple[float, float]:
    """
    Run one full pass over a DataLoader.

    Args:
        model:     The neural network.
        loader:    DataLoader for this split.
        criterion: Loss function.
        optimizer: Optimizer (None during validation/test — no weight updates).
        device:    Compute device.
        phase:     'train' or 'val' — controls dropout/batchnorm behaviour.

    Returns:
        (avg_loss, accuracy) for this epoch.
    """
    is_train = (phase == "train")
    model.train() if is_train else model.eval()

    running_loss    = 0.0
    correct         = 0
    total           = 0

    # Disable gradient computation during validation to save memory
    ctx = torch.enable_grad() if is_train else torch.no_grad()

    with ctx:
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            if is_train:
                optimizer.zero_grad()

            logits = model(images)                  # Forward pass
            loss   = criterion(logits, labels)      # Compute loss

            if is_train:
                loss.backward()                     # Backprop
                optimizer.step()                    # Update weights

            # ── Accumulate metrics ────────────────────────────────────
            running_loss += loss.item() * images.size(0)   # Unnormalise
            preds         = logits.argmax(dim=1)
            correct      += (preds == labels).sum().item()
            total        += labels.size(0)

    avg_loss = running_loss / total
    accuracy = correct / total
    return avg_loss, accuracy


# ─────────────────────────────────────────────
# 3.  TRAINING PHASE
# ─────────────────────────────────────────────

def train_phase(
    model: nn.Module,
    loaders: dict,
    device: torch.device,
    num_epochs: int,
    lr: float,
    checkpoint_dir: str,
    best_val_acc: float,
    early_stop_patience: int,
    lr_patience: int,
    lr_factor: float,
    phase_name: str,
) -> tuple[float, dict]:
    """
    Train for a fixed number of epochs with early stopping and LR scheduling.

    Args:
        model:               The model to train.
        loaders:             Dict with 'train' and 'val' DataLoaders.
        device:              Compute device.
        num_epochs:          Maximum epochs for this phase.
        lr:                  Initial learning rate.
        checkpoint_dir:      Where to save the best model weights.
        best_val_acc:        Best validation accuracy so far (for checkpointing).
        early_stop_patience: Stop if val loss doesn't improve for this many epochs.
        lr_patience:         Epochs before reducing LR.
        lr_factor:           Factor to multiply LR by when reducing.
        phase_name:          Label for printed output ('Phase 1' / 'Phase 2').

    Returns:
        (best_val_acc, history) where history contains per-epoch loss and accuracy.
    """
    criterion  = nn.CrossEntropyLoss()
    optimizer  = Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr)
    scheduler  = ReduceLROnPlateau(optimizer, mode="min", patience=lr_patience, factor=lr_factor)

    Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
    checkpoint_path = os.path.join(checkpoint_dir, "best_model.pth")

    best_val_loss    = float("inf")
    epochs_no_improve = 0

    # Initialise history lists
    train_losses, val_losses = [], []
    train_accs,   val_accs   = [], []

    print(f"\n{'═'*55}")
    print(f"  {phase_name}  |  lr={lr}  |  max_epochs={num_epochs}")
    print(f"{'═'*55}")

    for epoch in range(1, num_epochs + 1):
        t0 = time.time()

        train_loss, train_acc = run_epoch(model, loaders["train"], criterion, optimizer, device, "train")
        val_loss,   val_acc   = run_epoch(model, loaders["val"],   criterion, None,      device, "val")

        scheduler.step(val_loss)
        elapsed = time.time() - t0

        # Record metrics for this epoch
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        train_accs.append(train_acc)
        val_accs.append(val_acc)

        print(
            f"Epoch {epoch:>3}/{num_epochs} | "
            f"Train loss: {train_loss:.4f}  acc: {train_acc:.4f} | "
            f"Val loss: {val_loss:.4f}  acc: {val_acc:.4f} | "
            f"{elapsed:.1f}s"
        )

        # ── Save best model ───────────────────────────────────────────
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), checkpoint_path)
            print(f"  ✓ New best val acc: {best_val_acc:.4f} — checkpoint saved.")

        # ── Early stopping (based on val loss) ───────────────────────
        if val_loss < best_val_loss:
            best_val_loss     = val_loss
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= early_stop_patience:
                print(f"  Early stopping triggered after {epoch} epochs.")
                break

    history = {
        "train_loss": train_losses,
        "val_loss":   val_losses,
        "train_acc":  train_accs,
        "val_acc":    val_accs,
    }
    return best_val_acc, history


# ─────────────────────────────────────────────
# 4.  MAIN TRAINING ENTRY POINT
# ─────────────────────────────────────────────

def train(config: dict = CONFIG) -> None:
    """
    Full two-phase training pipeline:
      Phase 1 — Backbone frozen, only head trained (fast convergence).
      Phase 2 — Full network fine-tuned at a lower learning rate.

    Args:
        config: Hyperparameter dictionary (see CONFIG at top of file).
    """
    # ── Data ─────────────────────────────────────────────────────────
    print("Loading datasets...")
    loaders = get_all_dataloaders(
        data_dir=config["data_dir"],
        batch_size=config["batch_size"],
        num_workers=config["num_workers"],
    )

    # ── Model ────────────────────────────────────────────────────────
    model, device = build_model(freeze_backbone=True)

    shared = dict(
        model               = model,
        loaders             = loaders,
        device              = device,
        checkpoint_dir      = config["checkpoint_dir"],
        early_stop_patience = config["early_stop_patience"],
        lr_patience         = config["lr_patience"],
        lr_factor           = config["lr_factor"],
    )

    # ── Phase 1: head only ───────────────────────────────────────────
    best_val_acc, history1 = train_phase(
        **shared,
        num_epochs = config["phase1_epochs"],
        lr         = config["phase1_lr"],
        best_val_acc = 0.0,
        phase_name = "Phase 1 — Head Only",
    )

    # ── Phase 2: full fine-tune ──────────────────────────────────────
    model.unfreeze_backbone()
    best_val_acc, history2 = train_phase(
        **shared,
        num_epochs = config["phase2_epochs"],
        lr         = config["phase2_lr"],
        best_val_acc = best_val_acc,   # Carry over best from phase 1
        phase_name = "Phase 2 — Full Fine-Tune",
    )

    # ── Save combined history ─────────────────────────────────────────
    combined_history = {
        "train_loss": history1["train_loss"] + history2["train_loss"],
        "val_loss":   history1["val_loss"]   + history2["val_loss"],
        "train_acc":  history1["train_acc"]  + history2["train_acc"],
        "val_acc":    history1["val_acc"]    + history2["val_acc"],
    }
    np.save(os.path.join(config["checkpoint_dir"], "history.npy"), combined_history)
    print(f"Training history saved → {config['checkpoint_dir']}history.npy")

    print(f"\nTraining complete. Best val accuracy: {best_val_acc:.4f}")
    print(f"Best model saved to: {config['checkpoint_dir']}best_model.pth")


# ─────────────────────────────────────────────
# 5.  ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    train()
