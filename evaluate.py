"""
evaluate.py
Chest X-Ray Pneumonia Classification — Evaluation on Test Set
"""

import os
from pathlib import Path

import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

from dataset import get_dataloader
from model import build_model


# ─────────────────────────────────────────────
# 1.  RUN INFERENCE
# ─────────────────────────────────────────────

def get_predictions(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
) -> tuple[list[int], list[int]]:
    """
    Run the model over a DataLoader and collect all predictions and ground truth labels.

    Args:
        model:  Trained model.
        loader: DataLoader for the split to evaluate.
        device: Compute device.

    Returns:
        (all_preds, all_labels) — flat lists of integer class indices.
    """
    model.eval()
    all_preds  = []
    all_labels = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            logits = model(images)
            preds  = logits.argmax(dim=1).cpu().tolist()
            all_preds.extend(preds)
            all_labels.extend(labels.tolist())

    return all_preds, all_labels


# ─────────────────────────────────────────────
# 2.  COMPUTE & PRINT METRICS
# ─────────────────────────────────────────────

def print_metrics(
    all_labels: list[int],
    all_preds: list[int],
    class_names: list[str],
) -> dict:
    """
    Compute and print accuracy, precision, recall, F1, and confusion matrix.

    Args:
        all_labels:  Ground truth class indices.
        all_preds:   Predicted class indices.
        class_names: Human-readable class names in index order.

    Returns:
        Dictionary of all computed metrics.
    """
    acc       = accuracy_score(all_labels, all_preds)
    precision = precision_score(all_labels, all_preds, average="binary", pos_label=1)
    recall    = recall_score(all_labels, all_preds, average="binary", pos_label=1)
    f1        = f1_score(all_labels, all_preds, average="binary", pos_label=1)
    cm        = confusion_matrix(all_labels, all_preds)

    # ── Confusion matrix components ───────────────────────────────────
    # Rows = actual class, Columns = predicted class
    # [[TN, FP],
    #  [FN, TP]]
    tn, fp, fn, tp = cm.ravel()

    print("\n" + "═" * 55)
    print("  TEST SET EVALUATION RESULTS")
    print("═" * 55)
    print(f"  Accuracy  : {acc:.4f}  ({acc*100:.1f}%)")
    print(f"  Precision : {precision:.4f}")
    print(f"  Recall    : {recall:.4f}")
    print(f"  F1 Score  : {f1:.4f}")
    print("─" * 55)
    print("  Confusion Matrix:")
    print(f"                  Predicted")
    print(f"                  {class_names[0]:<12} {class_names[1]:<12}")
    print(f"  Actual {class_names[0]:<8}  {tn:<12} {fp:<12}  (TN, FP)")
    print(f"  Actual {class_names[1]:<8}  {fn:<12} {tp:<12}  (FN, TP)")
    print("─" * 55)
    print(f"  TP={tp}  TN={tn}  FP={fp}  FN={fn}")
    print("─" * 55)
    print("\n  Per-class breakdown:")
    print(classification_report(all_labels, all_preds, target_names=class_names))
    print("═" * 55)

    return {
        "accuracy":  acc,
        "precision": precision,
        "recall":    recall,
        "f1":        f1,
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
    }


# ─────────────────────────────────────────────
# 3.  MAIN EVALUATION ENTRY POINT
# ─────────────────────────────────────────────

def evaluate(
    checkpoint_path: str = "./checkpoints/best_model.pth",
    data_dir: str        = "./Dataset/",
    split: str           = "test",
    batch_size: int      = 32,
    num_workers: int     = 4,
) -> dict:
    """
    Load the best saved checkpoint and evaluate it on the test set.

    Args:
        checkpoint_path: Path to the saved model weights (.pth file).
        data_dir:        Root path to the dataset.
        split:           Which split to evaluate ('test' by default).
        batch_size:      Batch size for inference.
        num_workers:     DataLoader workers.

    Returns:
        Dictionary of evaluation metrics.
    """
    # ── Validate checkpoint exists ────────────────────────────────────
    if not Path(checkpoint_path).exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}\n"
            f"Run train.py first to generate a saved model."
        )

    # ── Build model and load weights ─────────────────────────────────
    model, device = build_model(freeze_backbone=False)   # All layers active for inference
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    print(f"Loaded checkpoint: {checkpoint_path}")

    # ── Load test data ────────────────────────────────────────────────
    loader = get_dataloader(data_dir, split, batch_size=batch_size, num_workers=num_workers)
    class_names = loader.dataset.classes   # ['NORMAL', 'PNEUMONIA']

    # ── Run inference ─────────────────────────────────────────────────
    all_preds, all_labels = get_predictions(model, loader, device)

    # ── Compute and print metrics ─────────────────────────────────────
    metrics = print_metrics(all_labels, all_preds, class_names)

    return metrics


# ─────────────────────────────────────────────
# 4.  ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    evaluate()
