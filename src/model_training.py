"""Dataset splitting and Logistic Regression Pipeline training for ReviewSense AI.

This module implements:
- Stratified 80/20 train-test splitting **before** feature extraction.
- A Scikit-learn ``Pipeline`` combining ``TfidfVectorizer`` (from
  ``src/feature_extraction.py``) and ``LogisticRegression``.
- Training strictly on training data (never testing data), with automatic
  class-imbalance handling, reproducible random state, and ``joblib``
  persistence to ``models/sentiment_pipeline.pkl``.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import joblib
import pandas as pd
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from src.feature_extraction import (
    DEFAULT_MAX_DF,
    DEFAULT_MAX_FEATURES,
    DEFAULT_MIN_DF,
    DEFAULT_NGRAM_RANGE,
    create_tfidf_vectorizer,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "sentiment_pipeline.pkl"

DEFAULT_TEST_SIZE = 0.2
DEFAULT_RANDOM_STATE = 42
DEFAULT_MAX_ITER = 1000
REQUIRED_CLASSES = ("Positive", "Negative")


def get_class_distribution(labels: pd.Series) -> Dict[str, Dict[str, float]]:
    """Compute counts and percentage shares for each sentiment class.

    Args:
        labels: Series of sentiment labels.

    Returns:
        Dictionary mapping each class label to ``{"count": int, "percentage": float}``.
    """
    total = int(len(labels))
    counts = labels.value_counts()
    distribution: Dict[str, Dict[str, float]] = {}
    for cls, cnt in counts.items():
        pct = round((int(cnt) / total * 100.0), 2) if total > 0 else 0.0
        distribution[str(cls)] = {"count": int(cnt), "percentage": pct}
    return distribution


def validate_binary_classes(
    labels: pd.Series,
    test_size: float = DEFAULT_TEST_SIZE,
) -> None:
    """Validate that both sentiment classes exist with enough samples for stratified splitting.

    Args:
        labels: Series of binary sentiment labels.
        test_size: Fraction of data reserved for testing (default ``0.2``).

    Raises:
        ValueError: If labels are empty, missing a class, or too small to stratify.
    """
    if labels is None or len(labels) == 0:
        raise ValueError("Cannot split dataset: sentiment label series is empty.")

    present_classes = set(labels.dropna().astype(str).unique())
    missing_classes = [cls for cls in REQUIRED_CLASSES if cls not in present_classes]
    if missing_classes:
        raise ValueError(
            f"Both sentiment classes {list(REQUIRED_CLASSES)} must be present before splitting. "
            f"Missing: {missing_classes}. Present: {sorted(present_classes)}."
        )

    class_counts = labels.value_counts()
    min_class_count = int(class_counts.min())
    min_required_per_class = max(2, int(round(1.0 / test_size)))
    if min_class_count < min_required_per_class:
        raise ValueError(
            f"Insufficient samples for stratified {int((1 - test_size) * 100)}/"
            f"{int(test_size * 100)} split: smallest class has {min_class_count} sample(s), "
            f"need at least {min_required_per_class} per class."
        )


def _print_distribution(title: str, distribution: Dict[str, Dict[str, float]], total: int) -> None:
    """Print formatted class counts and percentages for a dataset split."""
    print(f"\n{title} (n = {total:,}):")
    for cls, stats in distribution.items():
        print(f"  - {cls:<10}: {stats['count']:>7,} ({stats['percentage']:>5.2f}%)")


def split_dataset(
    df: pd.DataFrame,
    text_col: str = "cleaned_review",
    label_col: str = "sentiment",
    test_size: float = DEFAULT_TEST_SIZE,
    random_state: int = DEFAULT_RANDOM_STATE,
    verbose: bool = True,
) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series, Dict[str, Any]]:
    """Split review text and sentiment labels into stratified train/test sets (80/20).

    Always call this function **before** fitting the TF-IDF vectorizer so test
    reviews never leak into vocabulary or IDF statistics.

    Args:
        df: Preprocessed reviews DataFrame containing text and binary sentiment labels.
        text_col: Column containing review text (default ``"cleaned_review"``).
        label_col: Column containing binary sentiment labels (default ``"sentiment"``).
        test_size: Proportion of dataset allocated to testing (default ``0.2`` for 20%).
        random_state: Random seed for reproducibility (default ``42``).
        verbose: When ``True``, prints train/test sizes and class distributions
            before and after splitting.

    Returns:
        Tuple of ``(X_train, X_test, y_train, y_test, split_summary)``.
    """
    if text_col not in df.columns:
        raise KeyError(
            f"Text column '{text_col}' not found in DataFrame. Available: {list(df.columns)}"
        )
    if label_col not in df.columns:
        raise KeyError(
            f"Label column '{label_col}' not found in DataFrame. Available: {list(df.columns)}"
        )
    if not (0.0 < test_size < 1.0):
        raise ValueError(f"test_size must be between 0 and 1, got {test_size}.")

    work = df.dropna(subset=[text_col, label_col]).copy()
    X = work[text_col].astype(str)
    y = work[label_col].astype(str)

    validate_binary_classes(y, test_size=test_size)

    before_dist = get_class_distribution(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    train_dist = get_class_distribution(y_train)
    test_dist = get_class_distribution(y_test)

    split_summary: Dict[str, Any] = {
        "total_samples": int(len(work)),
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "train_ratio": round(len(X_train) / len(work) * 100.0, 2),
        "test_ratio": round(len(X_test) / len(work) * 100.0, 2),
        "random_state": random_state,
        "stratified": True,
        "class_distribution_before": before_dist,
        "class_distribution_train": train_dist,
        "class_distribution_test": test_dist,
    }

    if verbose:
        print("=== Stratified Train/Test Split Summary ===")
        print(
            f"Training Set Size : {split_summary['train_size']:,} "
            f"({split_summary['train_ratio']:.2f}%)"
        )
        print(
            f"Testing Set Size  : {split_summary['test_size']:,} "
            f"({split_summary['test_ratio']:.2f}%)"
        )
        _print_distribution("Class Distribution BEFORE Split", before_dist, split_summary["total_samples"])
        _print_distribution("Class Distribution AFTER Split — Train", train_dist, split_summary["train_size"])
        _print_distribution("Class Distribution AFTER Split — Test", test_dist, split_summary["test_size"])

    return X_train, X_test, y_train, y_test, split_summary


def build_sentiment_pipeline(
    max_features: int = DEFAULT_MAX_FEATURES,
    ngram_range: Tuple[int, int] = DEFAULT_NGRAM_RANGE,
    min_df: Union[int, float] = DEFAULT_MIN_DF,
    max_df: Union[int, float] = DEFAULT_MAX_DF,
    max_iter: int = DEFAULT_MAX_ITER,
    class_weight: Optional[Union[str, Dict[str, float]]] = "balanced",
    C: float = 1.0,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> Pipeline:
    """Create a Scikit-learn ``Pipeline`` combining TF-IDF and Logistic Regression.

    Args:
        max_features: Maximum TF-IDF vocabulary size.
        ngram_range: N-gram range (default ``(1, 2)`` for unigrams and bigrams).
        min_df: Minimum document frequency for TF-IDF terms.
        max_df: Maximum document frequency proportion for TF-IDF terms.
        max_iter: Maximum solver iterations for ``LogisticRegression`` (default ``1000``).
        class_weight: Class weighting strategy (``"balanced"`` handles imbalanced reviews).
        C: Inverse regularization strength for Logistic Regression.
        random_state: Random seed for reproducibility (default ``42``).

    Returns:
        Unfitted ``sklearn.pipeline.Pipeline`` with ``tfidf`` and ``classifier`` steps.
    """
    vectorizer = create_tfidf_vectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        min_df=min_df,
        max_df=max_df,
    )
    classifier = LogisticRegression(
        max_iter=max_iter,
        class_weight=class_weight,
        C=C,
        random_state=random_state,
        solver="lbfgs",
    )
    return Pipeline(
        steps=[
            ("tfidf", vectorizer),
            ("classifier", classifier),
        ]
    )


def train_model(
    X_train: pd.Series,
    y_train: pd.Series,
    max_features: int = DEFAULT_MAX_FEATURES,
    ngram_range: Tuple[int, int] = DEFAULT_NGRAM_RANGE,
    min_df: Union[int, float] = DEFAULT_MIN_DF,
    max_df: Union[int, float] = DEFAULT_MAX_DF,
    max_iter: int = DEFAULT_MAX_ITER,
    class_weight: Optional[Union[str, Dict[str, float]]] = "auto",
    C: float = 1.0,
    random_state: int = DEFAULT_RANDOM_STATE,
    verbose: bool = True,
) -> Tuple[Pipeline, Dict[str, Any]]:
    """Train the TF-IDF + Logistic Regression pipeline strictly on training data.

    Never pass testing data into this function.

    Args:
        X_train: Training review text series.
        y_train: Training binary sentiment labels.
        max_features: Maximum TF-IDF vocabulary size.
        ngram_range: N-gram range for TF-IDF.
        min_df: Minimum document frequency for TF-IDF.
        max_df: Maximum document frequency for TF-IDF.
        max_iter: Maximum iterations for Logistic Regression (default ``1000``).
        class_weight: ``"auto"`` enables ``"balanced"`` automatically when the
            minority class share is below 40%; otherwise pass ``"balanced"`` or ``None``.
        C: Inverse regularization strength for Logistic Regression.
        random_state: Reproducible seed (default ``42``).
        verbose: Print training progress and fitted model metadata.

    Returns:
        Tuple of ``(trained_pipeline, training_info)``.

    Raises:
        ValueError: If training data is empty or missing either sentiment class.
    """
    if X_train is None or y_train is None or len(X_train) == 0 or len(y_train) == 0:
        raise ValueError("Training features and labels cannot be empty.")
    if len(X_train) != len(y_train):
        raise ValueError(
            f"Length mismatch: X_train has {len(X_train)} rows, y_train has {len(y_train)} rows."
        )

    y_series = pd.Series(y_train).astype(str)
    x_series = pd.Series(X_train).fillna("").astype(str)

    present = set(y_series.unique())
    missing = [c for c in REQUIRED_CLASSES if c not in present]
    if missing:
        raise ValueError(
            f"Training labels must contain both classes {list(REQUIRED_CLASSES)}. Missing: {missing}."
        )

    # Determine class_weight automatically if "auto"
    dist = get_class_distribution(y_series)
    minority_pct = min(stats["percentage"] for stats in dist.values())
    resolved_class_weight: Optional[Union[str, Dict[str, float]]]
    if class_weight == "auto":
        resolved_class_weight = "balanced" if minority_pct < 40.0 else None
    else:
        resolved_class_weight = class_weight

    if verbose:
        print("=== Training Sentiment Classification Pipeline ===")
        print(f"Algorithm        : LogisticRegression (max_iter={max_iter}, random_state={random_state})")
        print(f"Training Samples : {len(x_series):,}")
        print(f"Minority Share   : {minority_pct:.2f}% -> class_weight={resolved_class_weight!r}")
        print("Fitting TF-IDF vectorizer and Logistic Regression on training set...")

    pipeline = build_sentiment_pipeline(
        max_features=max_features,
        ngram_range=ngram_range,
        min_df=min_df,
        max_df=max_df,
        max_iter=max_iter,
        class_weight=resolved_class_weight,
        C=C,
        random_state=random_state,
    )

    start_time = time.perf_counter()
    pipeline.fit(x_series, y_series)
    elapsed_sec = time.perf_counter() - start_time

    tfidf_step = pipeline.named_steps["tfidf"]
    clf_step = pipeline.named_steps["classifier"]
    vocab_size = int(len(tfidf_step.vocabulary_))

    training_info: Dict[str, Any] = {
        "algorithm": type(clf_step).__name__,
        "train_samples": int(len(x_series)),
        "vocabulary_size": vocab_size,
        "ngram_range": tfidf_step.ngram_range,
        "max_features": tfidf_step.max_features,
        "max_iter": max_iter,
        "class_weight": resolved_class_weight,
        "random_state": random_state,
        "classes": [str(c) for c in clf_step.classes_],
        "n_iter": [int(i) for i in clf_step.n_iter_],
        "training_time_sec": round(elapsed_sec, 3),
    }

    if verbose:
        print(f"Training Complete in {training_info['training_time_sec']:.3f}s")
        print(f"Vocabulary Size  : {vocab_size:,} TF-IDF features")
        print(f"Classes Learned  : {training_info['classes']}")
        print(f"Solver Iterations: {training_info['n_iter']}")

    return pipeline, training_info


def save_model(
    pipeline: Pipeline,
    path: Union[str, Path] = DEFAULT_MODEL_PATH,
    verbose: bool = True,
) -> Path:
    """Save the complete fitted Scikit-learn pipeline using ``joblib``.

    Args:
        pipeline: Fitted ``sklearn.pipeline.Pipeline`` instance.
        path: Output file path (default ``models/sentiment_pipeline.pkl``).
        verbose: Print save confirmation.

    Returns:
        Path to the saved model artifact.

    Raises:
        TypeError: If ``pipeline`` is not a Scikit-learn ``Pipeline``.
        ValueError: If ``pipeline`` is not fitted yet.
    """
    if not isinstance(pipeline, Pipeline):
        raise TypeError(f"Expected a Scikit-learn Pipeline, got {type(pipeline).__name__}.")

    try:
        check_is_fitted(pipeline)
    except NotFittedError as exc:
        raise ValueError("Cannot save an unfitted pipeline. Call train_model() first.") from exc

    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, dest)

    if verbose:
        size_kb = dest.stat().st_size / 1024.0
        print(f"Saved trained sentiment pipeline to '{dest}' ({size_kb:.1f} KB)")

    return dest


def load_model(
    path: Union[str, Path] = DEFAULT_MODEL_PATH,
) -> Pipeline:
    """Load a saved Scikit-learn sentiment pipeline from disk using ``joblib``.

    Args:
        path: Path to the saved pipeline (default ``models/sentiment_pipeline.pkl``).

    Returns:
        Loaded, fitted ``sklearn.pipeline.Pipeline``.

    Raises:
        FileNotFoundError: If the model file does not exist.
        TypeError: If the loaded object is not a Scikit-learn ``Pipeline``.
    """
    src = Path(path)
    if not src.exists():
        raise FileNotFoundError(
            f"Trained model not found at '{src}'. Run train_model() and save_model() first."
        )

    pipeline = joblib.load(src)
    if not isinstance(pipeline, Pipeline):
        raise TypeError(f"Expected a Scikit-learn Pipeline in '{src}', got {type(pipeline).__name__}.")

    check_is_fitted(pipeline)
    return pipeline
