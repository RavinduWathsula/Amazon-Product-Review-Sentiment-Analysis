"""Reusable Scikit-learn training and evaluation module for ReviewSense AI."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from ml.model_manager import DEFAULT_METRICS_PATH, DEFAULT_PIPELINE_PATH, MODELS_DIR
from ml.preprocessing import prepare_dataframe


@dataclass
class TrainingResult:
    """Real evaluation metrics and artifact paths produced by training."""

    model_path: Path
    metrics_path: Path
    metrics: Dict[str, Any]


def build_pipeline(algorithm: str = "Logistic Regression", max_features: int = 15000) -> Pipeline:
    """Construct a reusable TF-IDF + Scikit-learn classifier pipeline."""
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True,
    )

    if algorithm == "Multinomial Naive Bayes":
        classifier = MultinomialNB(alpha=0.5)
    else:
        classifier = LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            C=1.5,
            random_state=42,
        )

    return Pipeline(
        steps=[
            ("tfidf", vectorizer),
            ("classifier", classifier),
        ]
    )


def train_and_evaluate_model(
    df: pd.DataFrame,
    text_col: Optional[str] = None,
    sentiment_col: Optional[str] = None,
    rating_col: Optional[str] = None,
    algorithm: str = "Logistic Regression",
    test_size: float = 0.2,
    max_features: int = 15000,
    save_dir: Path = MODELS_DIR,
) -> TrainingResult:
    """Train a real Scikit-learn model on labeled reviews and persist metrics."""
    prepared, schema = prepare_dataframe(
        df,
        text_col=text_col,
        sentiment_col=sentiment_col,
        rating_col=rating_col,
    )

    labeled = prepared[
        prepared["clean_text"].str.len().gt(0)
        & prepared["sentiment"].isin(["Positive", "Negative"])
    ].copy()

    if len(labeled) < 20:
        raise ValueError(
            f"At least 20 labeled Positive/Negative reviews are required to train and evaluate "
            f"(found {len(labeled)})."
        )

    class_counts = labeled["sentiment"].value_counts()
    if len(class_counts) < 2 or int(class_counts.min()) < 4:
        raise ValueError(
            "Both 'Positive' and 'Negative' classes must have at least 4 samples each."
        )

    X = labeled["clean_text"]
    y = labeled["sentiment"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=42,
        stratify=y,
    )

    pipeline = build_pipeline(algorithm=algorithm, max_features=max_features)
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    labels_order = ["Negative", "Positive"]

    cm = confusion_matrix(y_test, y_pred, labels=labels_order)
    report_dict = classification_report(
        y_test,
        y_pred,
        labels=labels_order,
        output_dict=True,
        zero_division=0,
    )

    metrics: Dict[str, Any] = {
        "model_name": algorithm,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "total_samples": int(len(labeled)),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "vocabulary_size": int(len(pipeline.named_steps["tfidf"].vocabulary_)),
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(
            precision_score(y_test, y_pred, pos_label="Positive", zero_division=0)
        ),
        "recall": float(
            recall_score(y_test, y_pred, pos_label="Positive", zero_division=0)
        ),
        "f1_score": float(
            f1_score(y_test, y_pred, pos_label="Positive", zero_division=0)
        ),
        "labels": labels_order,
        "confusion_matrix": cm.tolist(),
        "classification_report": report_dict,
        "schema": schema,
    }

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    model_path = save_dir / DEFAULT_PIPELINE_PATH.name
    metrics_path = save_dir / DEFAULT_METRICS_PATH.name

    joblib.dump(pipeline, model_path)
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    return TrainingResult(
        model_path=model_path,
        metrics_path=metrics_path,
        metrics=metrics,
    )
