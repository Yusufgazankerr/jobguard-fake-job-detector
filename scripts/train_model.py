import sys
from pathlib import Path

# Add src/ to Python path so `jobguard` can be imported
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
sys.path.append(str(SRC_DIR))

import argparse

from jobguard.train_pipeline import train_and_evaluate


def parse_args() -> argparse.Namespace:
    """
    Parse command-line arguments for training.
    """
    parser = argparse.ArgumentParser(
        description="Train a fake job posting classifier."
    )
    parser.add_argument(
        "--model",
        type=str,
        default="sgd",
        choices=["logreg", "linear_svm", "sgd"],
        help="Which model to train: 'logreg', 'linear_svm', "
             "or 'sgd' (default: sgd).",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    print(f"[INFO] Starting training for model: {args.model}")
    metrics = train_and_evaluate(args.model)

    print("\n[INFO] Training finished.")
    print("[INFO] Final metrics (class 1 - fraudulent):")
    for k, v in metrics.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
