import sys
from pathlib import Path
import argparse

# Add src/ to Python path so `jobguard` can be imported
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
sys.path.append(str(SRC_DIR))

from jobguard.inference import classify_job_posting  # noqa: E402


def parse_args() -> argparse.Namespace:
    """
    Parse command-line arguments for predicting a single job posting.
    """
    parser = argparse.ArgumentParser(
        description="Predict whether a job posting is real or fraudulent."
    )

    parser.add_argument(
        "--model",
        type=str,
        default="sgd",
        choices=["logreg", "linear_svm", "sgd"],
        help="Which trained model to use: 'logreg', 'linear_svm', or 'sgd' (default: sgd).",
    )

    parser.add_argument(
        "--title",
        type=str,
        required=True,
        help="Job title.",
    )

    parser.add_argument(
        "--description",
        type=str,
        required=True,
        help="Main job description text.",
    )

    parser.add_argument(
        "--company_profile",
        type=str,
        default="",
        help="Company profile text (optional).",
    )

    parser.add_argument(
        "--requirements",
        type=str,
        default="",
        help="Requirements text (optional).",
    )

    parser.add_argument(
        "--benefits",
        type=str,
        default="",
        help="Benefits text (optional).",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    print(f"[INFO] Using model: {args.model}")

    result = classify_job_posting(
        model_name=args.model,
        title=args.title,
        description=args.description,
        company_profile=args.company_profile,
        requirements=args.requirements,
        benefits=args.benefits,
    )

    label = result["label"]
    confidence = result["confidence"]
    confidence_type = result["confidence_type"]

    label_str = "FRAUDULENT" if label == 1 else "REAL"

    print("\n[RESULT]")
    print(f"Predicted label: {label_str} (class {label})")

    if confidence is not None:
        if confidence_type == "probability":
            print(f"Confidence (probability of fraud): {confidence:.4f}")
        else:
            print(f"Confidence (decision score for fraud): {confidence:.4f}")
    else:
        print("Confidence: not available for this model.")

    print(f"\n[INFO] Model used: {result['model_name']}")


if __name__ == "__main__":
    main()
