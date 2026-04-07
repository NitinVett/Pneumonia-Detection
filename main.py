"""
main.py
Chest X-Ray Pneumonia Classification — Full Pipeline Entry Point

Usage:
    python main.py            # Train then evaluate
    python main.py --eval     # Evaluate only (requires existing checkpoint)
"""

import argparse

from train import train, CONFIG
from evaluate import evaluate


def main():
    parser = argparse.ArgumentParser(description="Pneumonia Detection Pipeline")
    parser.add_argument(
        "--eval-only",
        action="store_true",
        help="Skip training and run evaluation on an existing checkpoint.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="./checkpoints/best_model.pth",
        help="Path to model checkpoint (used with --eval-only).",
    )
    args = parser.parse_args()

    if args.eval_only:
        print("── Evaluation Only Mode ─────────────────────────────────")
        evaluate(checkpoint_path=args.checkpoint, data_dir=CONFIG["data_dir"])
    else:
        print("── Full Pipeline: Train → Evaluate ──────────────────────")

        # Step 1: Train
        train(CONFIG)

        # Step 2: Evaluate best saved checkpoint on test set
        print("\n── Evaluating best checkpoint on test set ───────────────")
        evaluate(checkpoint_path="./checkpoints/best_model.pth", data_dir=CONFIG["data_dir"])


if __name__ == "__main__":
    main()
