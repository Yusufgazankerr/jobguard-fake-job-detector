from pathlib import Path
from typing import Dict, Tuple

import joblib
import pandas as pd
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split

from jobguard.config import BASE_DIR
from jobguard.data_loading import load_fake_job_postings
from jobguard.preprocessing import combine_text_columns
from jobguard.models import (
    build_logistic_regression_model,
    build_linear_svm_model,
    build_sgd_model,
)

# Text columns decided to use throughout the project
TEXT_COLS = [
    "title",
    "company_profile",
    "description",
    "requirements",
    "benefits",
]

TARGET_COL = "fraudulent"

# Directory where trained models will be saved
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)


def get_model_by_name(name: str):
    """
    Return a sklearn Pipeline for the given model name.

    Parameters
    ----------
    name : str
        One of: "logreg", "linear_svm", "sgd".

    Returns
    -------
    sklearn.pipeline.Pipeline
        Configured text classification pipeline.
    """
    name = name.lower()

    if name == "logreg":
        return build_logistic_regression_model()
    elif name == "linear_svm":
        return build_linear_svm_model()
    elif name == "sgd":
        return build_sgd_model()
    else:
        raise ValueError(
            f"Unknown model name: {name}. "
            f"Expected one of: 'logreg', 'linear_svm', 'sgd'."
        )


def prepare_data(
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    """
    Load the dataset, combine text columns, and create a train/test split.

    Parameters
    ----------
    test_size : float
        Fraction of the data to use for the test set.
    random_state : int
        Random seed for reproducible splitting.

    Returns
    -------
    X_train, X_test, y_train, y_test : Tuple[pd.Series, pd.Series, pd.Series, pd.Series]
        Train/test split of combined text features and labels.
    """
    # 1) Load raw dataset
    df = load_fake_job_postings()

    # 2) Combine text columns into a single 'combined_text' column
    df = combine_text_columns(df, TEXT_COLS, output_col="combined_text")

    # 3) Separate features and target
    X = df["combined_text"]
    y = df[TARGET_COL]

    # 4) Train/test split with stratification on the target
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    return X_train, X_test, y_train, y_test


def train_and_evaluate(model_name: str) -> Dict[str, float]:
    """
    Train a model by name, evaluate it on a test set, and save the trained model.

    Parameters
    ----------
    model_name : str
        One of "logreg", "linear_svm", "sgd".

    Returns
    -------
    Dict[str, float]
        Dictionary containing precision, recall, f1-score for the fraudulent class.
    """
    # 1) Prepare data
    X_train, X_test, y_train, y_test = prepare_data()

    # 2) Build the requested model
    model = get_model_by_name(model_name)

    print(f"\n[INFO] Training model: {model_name}")
    model.fit(X_train, y_train)

    # 3) Evaluate on test data
    y_pred = model.predict(X_test)

    print("\n[INFO] Classification report:\n")
    print(classification_report(y_test, y_pred, digits=4))

    # 4) Confusion matrix (just printed here; visualization stays in notebooks)
    cm = confusion_matrix(y_test, y_pred)
    print("[INFO] Confusion matrix:")
    print(cm)

    # 5) Compute precision/recall/f1 for the fraudulent class (label 1)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_test, y_pred, labels=[1]
    )

    metrics = {
        "precision_class1": float(precision[0]),
        "recall_class1": float(recall[0]),
        "f1_class1": float(f1[0]),
        "support_class1": int(support[0]),
    }

    print("\n[INFO] Metrics for class 1 (fraudulent):")
    for k, v in metrics.items():
        print(f"  {k}: {v}")

    # 6) Save the trained model to disk (Git-ignored .joblib file)
    model_filename = f"{model_name}_model.joblib"
    model_path = MODELS_DIR / model_filename

    joblib.dump(model, model_path)
    print(f"\n[INFO] Saved trained model to: {model_path}")

    return metrics
