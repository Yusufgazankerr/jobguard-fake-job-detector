from pathlib import Path
from typing import Dict, Optional

import joblib
import pandas as pd

from jobguard.config import BASE_DIR
from jobguard.preprocessing import combine_text_columns

# NOTE: Should match the text columns used in training
TEXT_COLS = [
    "title",
    "company_profile",
    "description",
    "requirements",
    "benefits",
]

# Directory where trained models are stored
MODELS_DIR = BASE_DIR / "models"


def load_trained_model(model_name: str = "sgd"):
    """
    Load a trained model from the models directory.

    Parameters
    ----------
    model_name : str
        Name of the model variant, one of: "logreg", "linear_svm", "sgd".
        The corresponding file is expected to be `<model_name>_model.joblib`.

    Returns
    -------
    sklearn.pipeline.Pipeline
        Loaded pipeline (TF-IDF + classifier).
    """
    model_filename = f"{model_name}_model.joblib"
    model_path = MODELS_DIR / model_filename

    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model file not found at: {model_path}. "
            f"Make sure you have trained the model first using scripts/train_model.py."
        )

    model = joblib.load(model_path)
    return model


def build_single_example(
    title: str,
    description: str,
    company_profile: Optional[str] = "",
    requirements: Optional[str] = "",
    benefits: Optional[str] = "",
) -> pd.Series:
    """
    Build a single combined_text example from raw job posting fields.

    Parameters
    ----------
    title : str
        Job title.
    description : str
        Main job description.
    company_profile : Optional[str]
        Company profile text (optional).
    requirements : Optional[str]
        Requirements text (optional).
    benefits : Optional[str]
        Benefits text (optional).

    Returns
    -------
    pd.Series
        A Series with a single string element containing the combined text.
    """
    # Create a one-row DataFrame with the expected text columns
    df = pd.DataFrame([{
        "title": title or "",
        "company_profile": company_profile or "",
        "description": description or "",
        "requirements": requirements or "",
        "benefits": benefits or "",
    }])

    # Use the same preprocessing as in training to create combined_text
    df = combine_text_columns(df, TEXT_COLS, output_col="combined_text")

    # Return the combined text as a Series of length 1
    return df["combined_text"]


def predict_single_posting(
    model,
    combined_text: pd.Series,
) -> Dict[str, float]:
    """
    Predict the label for a single combined_text example and return
    the prediction plus a confidence score.

    Parameters
    ----------
    model :
        Trained sklearn Pipeline (TF-IDF + classifier).
    combined_text : pd.Series
        Series with a single element: the combined text.

    Returns
    -------
    Dict[str, float]
        Dictionary with:
        - "label": predicted class (0 = real, 1 = fraudulent)
        - "confidence": probability or decision score for class 1
        - "confidence_type": "probability" or "decision_score"
    """
    # Ensure we have a list-like input for sklearn
    texts = combined_text.tolist()

    # Predicted label (0 or 1)
    label = int(model.predict(texts)[0])

    # Try to compute a confidence measure
    confidence = None
    confidence_type = None

    # If the model supports predict_proba, use probability of class 1
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(texts)[0]
        # Assuming binary classification, prob of class '1' is at index 1
        confidence = float(proba[1])
        confidence_type = "probability"
    # Otherwise, if it has decision_function, use that as a score
    elif hasattr(model, "decision_function"):
        score = model.decision_function(texts)[0]
        confidence = float(score)
        confidence_type = "decision_score"

    return {
        "label": label,
        "confidence": confidence,
        "confidence_type": confidence_type,
    }


def classify_job_posting(
    model_name: str,
    title: str,
    description: str,
    company_profile: Optional[str] = "",
    requirements: Optional[str] = "",
    benefits: Optional[str] = "",
) -> Dict[str, float]:
    """
    High-level helper to:
    - load a trained model,
    - build a single example from raw fields,
    - run prediction,
    - return result as a dictionary.

    Parameters
    ----------
    model_name : str
        One of: "logreg", "linear_svm", "sgd".
    title : str
        Job title.
    description : str
        Main job description text.
    company_profile : Optional[str]
        Company profile text.
    requirements : Optional[str]
        Job requirements text.
    benefits : Optional[str]
        Benefits text.

    Returns
    -------
    Dict[str, float]
        Dictionary with prediction result and confidence.
    """
    # 1) Load the model
    model = load_trained_model(model_name)

    # 2) Build a single-row combined_text example
    combined_text = build_single_example(
        title=title,
        description=description,
        company_profile=company_profile,
        requirements=requirements,
        benefits=benefits,
    )

    # 3) Predict
    result = predict_single_posting(model, combined_text)

    # Attach model_name for context
    result["model_name"] = model_name

    return result
