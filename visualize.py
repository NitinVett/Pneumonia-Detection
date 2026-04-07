"""
visualize.py
Chest X-Ray Pneumonia Classification — Report Figures

Generates and saves 4 publication-ready plots:
  1. Training & Validation Loss curves
  2. Training & Validation Accuracy curves
  3. Dataset class distribution (train / val / test)
  4. Confusion matrix on the test set
  5. Test-set metrics bar chart (Accuracy, Precision, Recall, F1)

Run:
    python visualize.py
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")           # Headless — no display required
import matplotlib.pyplot as plt
from pathlib import Path

import torch
from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

from dataset import get_dataloader
from model import build_model


# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────

CHECKPOINT   = "./checkpoints/best_model.pth"
HISTORY_FILE          = "./checkpoints/history.npy"
HISTORY_BASELINE_FILE = "./checkpoints/history_baseline.npy"
DATA_DIR     = "./Dataset/"
OUT_DIR      = "./report_figures/"
PHASE1_EPOCHS = 10          # Vertical divider in training curves

STYLE_COLORS = {
    "train":  "#2196F3",    # Blue
    "val":    "#F44336",    # Red
    "normal": "#4CAF50",    # Green
    "pneumo": "#FF5722",    # Deep orange
    "tp":     "#4CAF50",
    "tn":     "#2196F3",
    "fp":     "#FF9800",
    "fn":     "#F44336",
}

Path(OUT_DIR).mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def savefig(name: str) -> None:
    path = os.path.join(OUT_DIR, name)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved -> {path}")


def phase_divider(ax, n_phase1: int, n_total: int) -> None:
    """Draw a vertical dashed line between Phase 1 and Phase 2."""
    if n_phase1 < n_total:
        ax.axvline(x=n_phase1 + 0.5, color="gray", linestyle="--",
                   linewidth=1.2, label="Phase 1 / Phase 2")


# ─────────────────────────────────────────────
# 1.  TRAINING CURVES
# ─────────────────────────────────────────────

def plot_training_curves(history: dict) -> None:
    print("Plotting training curves…")
    n   = len(history["train_loss"])
    eps = list(range(1, n + 1))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Training History", fontsize=15, fontweight="bold")

    # ── Loss ──────────────────────────────────
    ax = axes[0]
    ax.plot(eps, history["train_loss"], color=STYLE_COLORS["train"],
            marker="o", markersize=4, label="Train Loss")
    ax.plot(eps, history["val_loss"],   color=STYLE_COLORS["val"],
            marker="s", markersize=4, label="Val Loss")
    phase_divider(ax, PHASE1_EPOCHS, n)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.set_title("Loss per Epoch")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Annotate Phase labels
    ax.text(PHASE1_EPOCHS / 2, ax.get_ylim()[1] * 0.98,
            "Phase 1\n(head only)", ha="center", va="top",
            fontsize=8, color="gray")
    ax.text((PHASE1_EPOCHS + n) / 2, ax.get_ylim()[1] * 0.98,
            "Phase 2\n(fine-tune)", ha="center", va="top",
            fontsize=8, color="gray")

    # ── Accuracy ──────────────────────────────
    ax = axes[1]
    ax.plot(eps, [v * 100 for v in history["train_acc"]],
            color=STYLE_COLORS["train"], marker="o", markersize=4, label="Train Acc")
    ax.plot(eps, [v * 100 for v in history["val_acc"]],
            color=STYLE_COLORS["val"],   marker="s", markersize=4, label="Val Acc")
    phase_divider(ax, PHASE1_EPOCHS, n)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Accuracy per Epoch")
    ax.set_ylim(50, 101)
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Best val acc annotation
    best_epoch = int(np.argmax(history["val_acc"])) + 1
    best_acc   = max(history["val_acc"]) * 100
    ax.annotate(f"Best: {best_acc:.1f}%\n(ep {best_epoch})",
                xy=(best_epoch, best_acc),
                xytext=(best_epoch + 1, best_acc - 5),
                arrowprops=dict(arrowstyle="->", color="black"),
                fontsize=8)

    plt.tight_layout()
    savefig("01_training_curves.png")


# ─────────────────────────────────────────────
# 2.  DATASET DISTRIBUTION
# ─────────────────────────────────────────────

def plot_dataset_distribution(data_dir: str) -> None:
    print("Plotting dataset distribution…")

    counts = {}
    for split in ["train", "val", "test"]:
        for cls in ["NORMAL", "PNEUMONIA"]:
            p = Path(data_dir) / split / cls
            counts[(split, cls)] = len(list(p.iterdir())) if p.exists() else 0

    splits    = ["train", "val", "test"]
    normal    = [counts[(s, "NORMAL")]    for s in splits]
    pneumonia = [counts[(s, "PNEUMONIA")] for s in splits]
    x         = np.arange(len(splits))
    width     = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    bars_n = ax.bar(x - width / 2, normal,    width, label="NORMAL",
                    color=STYLE_COLORS["normal"], edgecolor="white")
    bars_p = ax.bar(x + width / 2, pneumonia, width, label="PNEUMONIA",
                    color=STYLE_COLORS["pneumo"], edgecolor="white")

    # Value labels on bars
    for bar in list(bars_n) + list(bars_p):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 20,
                str(int(h)), ha="center", va="bottom", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels([s.capitalize() for s in splits])
    ax.set_ylabel("Number of Images")
    ax.set_title("Dataset Class Distribution", fontsize=13, fontweight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    savefig("02_dataset_distribution.png")


# ─────────────────────────────────────────────
# 3.  CONFUSION MATRIX
# ─────────────────────────────────────────────

def get_test_predictions(checkpoint: str, data_dir: str):
    model, device = build_model(freeze_backbone=False)
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    model.eval()

    loader      = get_dataloader(data_dir, "test", batch_size=32, num_workers=4)
    class_names = loader.dataset.classes

    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            preds  = model(images).argmax(dim=1).cpu().tolist()
            all_preds.extend(preds)
            all_labels.extend(labels.tolist())

    return all_labels, all_preds, class_names


def plot_confusion_matrix(labels, preds, class_names) -> dict:
    print("Plotting confusion matrix…")

    cm = confusion_matrix(labels, preds)
    tn, fp, fn, tp = cm.ravel()

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest",
                   cmap=plt.cm.Blues)                   # type: ignore[attr-defined]
    plt.colorbar(im, ax=ax)

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(class_names, fontsize=11)
    ax.set_yticklabels(class_names, fontsize=11)
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("True Label", fontsize=11)
    ax.set_title("Confusion Matrix — Test Set", fontsize=13, fontweight="bold")

    thresh = cm.max() / 2.0
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]),
                    ha="center", va="center", fontsize=16, fontweight="bold",
                    color="white" if cm[i, j] > thresh else "black")

    plt.tight_layout()
    savefig("03_confusion_matrix.png")

    return {
        "accuracy":  accuracy_score(labels, preds),
        "precision": precision_score(labels, preds, average="binary", pos_label=1),
        "recall":    recall_score(labels, preds,    average="binary", pos_label=1),
        "f1":        f1_score(labels, preds,        average="binary", pos_label=1),
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
    }


# ─────────────────────────────────────────────
# 4.  METRICS BAR CHART
# ─────────────────────────────────────────────

def plot_metrics(metrics: dict) -> None:
    print("Plotting metrics summary…")

    names  = ["Accuracy", "Precision", "Recall", "F1 Score"]
    values = [metrics["accuracy"], metrics["precision"],
              metrics["recall"],   metrics["f1"]]
    colors = ["#2196F3", "#9C27B0", "#FF9800", "#4CAF50"]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(names, [v * 100 for v in values],
                  color=colors, edgecolor="white", width=0.5)

    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.5,
                f"{val*100:.2f}%",
                ha="center", va="bottom", fontsize=11, fontweight="bold")

    ax.set_ylim(0, 110)
    ax.set_ylabel("Score (%)")
    ax.set_title("Test Set Performance Metrics", fontsize=13, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    savefig("04_metrics_summary.png")


# ─────────────────────────────────────────────
# 5.  TRANSFER LEARNING vs BASELINE COMPARISON
# ─────────────────────────────────────────────

def plot_comparison(history_tl: dict, history_bl: dict) -> None:
    print("Plotting transfer learning vs baseline comparison...")

    n_tl = len(history_tl["val_acc"])
    n_bl = len(history_bl["val_acc"])
    eps_tl = list(range(1, n_tl + 1))
    eps_bl = list(range(1, n_bl + 1))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Transfer Learning vs Random Initialisation", fontsize=15, fontweight="bold")

    # ── Validation Accuracy ───────────────────
    ax = axes[0]
    ax.plot(eps_tl, [v * 100 for v in history_tl["val_acc"]],
            color=STYLE_COLORS["train"], marker="o", markersize=4,
            label=f"Transfer Learning (best {max(history_tl['val_acc'])*100:.1f}%)")
    ax.plot(eps_bl, [v * 100 for v in history_bl["val_acc"]],
            color=STYLE_COLORS["val"], marker="s", markersize=4, linestyle="--",
            label=f"Random Init (best {max(history_bl['val_acc'])*100:.1f}%)")
    ax.axvline(x=PHASE1_EPOCHS + 0.5, color="gray", linestyle=":", linewidth=1.2,
               label="TL: Phase 1 / Phase 2")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation Accuracy (%)")
    ax.set_title("Validation Accuracy")
    ax.set_ylim(50, 101)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # ── Validation Loss ───────────────────────
    ax = axes[1]
    ax.plot(eps_tl, history_tl["val_loss"],
            color=STYLE_COLORS["train"], marker="o", markersize=4,
            label="Transfer Learning")
    ax.plot(eps_bl, history_bl["val_loss"],
            color=STYLE_COLORS["val"], marker="s", markersize=4, linestyle="--",
            label="Random Init")
    ax.axvline(x=PHASE1_EPOCHS + 0.5, color="gray", linestyle=":", linewidth=1.2,
               label="TL: Phase 1 / Phase 2")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation Loss")
    ax.set_title("Validation Loss")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    savefig("05_transfer_vs_baseline.png")


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────

def main():
    print("=" * 50)
    print("  Generating report figures")
    print("=" * 50)

    # 1. Training curves
    history = np.load(HISTORY_FILE, allow_pickle=True).item()
    plot_training_curves(history)

    # 2. Dataset distribution
    plot_dataset_distribution(DATA_DIR)

    # 3 & 4. Confusion matrix + metrics (requires model + test data)
    labels, preds, class_names = get_test_predictions(CHECKPOINT, DATA_DIR)
    metrics = plot_confusion_matrix(labels, preds, class_names)
    plot_metrics(metrics)

    # 5. Transfer learning vs baseline comparison
    history_bl = np.load(HISTORY_BASELINE_FILE, allow_pickle=True).item()
    plot_comparison(history, history_bl)

    print("\n  All figures saved to:", OUT_DIR)
    print("  Metrics:")
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"    {k:<12}: {v:.4f}")
        else:
            print(f"    {k:<12}: {v}")
    print("=" * 50)


if __name__ == "__main__":
    main()
