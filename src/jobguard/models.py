from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.svm import LinearSVC


def build_tfidf_vectorizer():
    """
    Create a TF-IDF vectorizer with shared configuration.
    """
    return TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=5,
        max_features=50000,
    )


def build_logistic_regression_model():
    """
    Logistic Regression model optimized for recall.
    """
    return Pipeline([
        ("tfidf", build_tfidf_vectorizer()),
        ("clf", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            n_jobs=-1,
        )),
    ])


def build_linear_svm_model():
    """
    Linear SVM model optimized for precision.
    """
    return Pipeline([
        ("tfidf", build_tfidf_vectorizer()),
        ("clf", LinearSVC(
            class_weight="balanced",
        )),
    ])


def build_sgd_model():
    """
    SGDClassifier model providing a balanced precision–recall trade-off.
    """
    return Pipeline([
        ("tfidf", build_tfidf_vectorizer()),
        ("clf", SGDClassifier(
            loss="log_loss",
            penalty="l2",
            alpha=1e-5,
            max_iter=1000,
            class_weight="balanced",
            n_jobs=-1,
            random_state=42,
        )),
    ])
