"""Real-time and batch sentiment prediction utilities for ReviewSense AI.

Loads the saved Scikit-learn ``Pipeline`` from ``models/sentiment_pipeline.pkl``,
applies consistent text preprocessing, and returns real Positive/Negative
predictions alongside ``predict_proba()`` model confidence when supported.
Never hardcodes prediction outcomes.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.model_training import DEFAULT_MODEL_PATH, load_model
from src.text_preprocessing import clean_review_text

CONFIDENCE_DISCLAIMER = (
    "This probability represents the model's estimated confidence for the predicted class, "
    "not a guaranteed measure of correctness."
)


def _resolve_pipeline(
    pipeline: Optional[Pipeline] = None,
    model_path: Union[str, Path] = DEFAULT_MODEL_PATH,
) -> Pipeline:
    """Return a ready Scikit-learn Pipeline, loading from disk if not provided."""
    if pipeline is not None:
        if not hasattr(pipeline, "predict"):
            raise TypeError("Provided model/pipeline does not implement predict().")
        return pipeline
    return load_model(path=model_path)


def _get_model_name(pipeline: Pipeline) -> str:
    if hasattr(pipeline, "steps") and pipeline.steps:
        return type(pipeline.steps[-1][1]).__name__
    return type(pipeline).__name__


def get_prediction_confidence(
    pipeline: Pipeline,
    cleaned_texts: Union[str, Iterable[str]],
) -> List[Dict[str, Any]]:
    """Compute predicted class probabilities using ``predict_proba()`` if supported.

    Note:
        Returned probabilities indicate **model confidence**, not a guaranteed
        measure of real-world correctness.

    Args:
        pipeline: Fitted Scikit-learn ``Pipeline`` (or estimator).
        cleaned_texts: Single cleaned review string or iterable of cleaned strings.

    Returns:
        List of dictionaries (one per review), each containing:
        - ``confidence``: Highest predicted class probability (``float`` or ``None``).
        - ``probabilities``: Mapping of class label -> probability (``dict``).
        - ``supports_proba``: ``bool`` indicating whether ``predict_proba()`` was available.
        - ``confidence_note``: Clear interpretation note for UI/reports.
    """
    texts = [cleaned_texts] if isinstance(cleaned_texts, str) else list(cleaned_texts)
    if not texts:
        return []

    if not hasattr(pipeline, "predict_proba"):
        return [
            {
                "confidence": None,
                "probabilities": {},
                "supports_proba": False,
                "confidence_note": "This classifier does not expose predict_proba() probabilities.",
            }
            for _ in texts
        ]

    try:
        proba_matrix = pipeline.predict_proba(texts)
        classes = getattr(pipeline, "classes_", None)
        if classes is None and hasattr(pipeline, "steps") and pipeline.steps:
            classes = getattr(pipeline.steps[-1][1], "classes_", None)
        class_labels = [str(c) for c in classes] if classes is not None else []
    except Exception:
        return [
            {
                "confidence": None,
                "probabilities": {},
                "supports_proba": False,
                "confidence_note": "Model probability estimation was unavailable for this input.",
            }
            for _ in texts
        ]

    results: List[Dict[str, Any]] = []
    for row in proba_matrix:
        top_prob = float(np.max(row))
        prob_map = (
            {class_labels[i]: float(row[i]) for i in range(len(class_labels))}
            if len(class_labels) == len(row)
            else {}
        )
        results.append(
            {
                "confidence": round(top_prob, 4),
                "probabilities": {k: round(v, 4) for k, v in prob_map.items()},
                "supports_proba": True,
                "confidence_note": CONFIDENCE_DISCLAIMER,
            }
        )
    return results


def predict_sentiment(
    review_text: str,
    pipeline: Optional[Pipeline] = None,
    model_path: Union[str, Path] = DEFAULT_MODEL_PATH,
) -> Dict[str, Any]:
    """Predict Positive or Negative sentiment for a single customer review.

    Args:
        review_text: Raw customer review text.
        pipeline: Optional already-loaded fitted ``Pipeline``. If ``None``,
            loaded from ``model_path`` (default ``models/sentiment_pipeline.pkl``).
        model_path: Path to the saved model artifact when ``pipeline`` is ``None``.

    Returns:
        Structured dictionary with ``sentiment``, ``confidence``, ``probabilities``,
        ``confidence_note``, ``original_review``, ``cleaned_review``, ``model_name``,
        and ``latency_ms``.

    Raises:
        ValueError: If ``review_text`` is empty or becomes empty after text cleaning.
        FileNotFoundError: If the saved model file does not exist.
    """
    if review_text is None or not str(review_text).strip():
        raise ValueError("Review text cannot be empty. Please provide a customer review to analyze.")

    original = str(review_text).strip()
    cleaned = clean_review_text(original)
    if not cleaned:
        raise ValueError(
            "Review text contains no analyzable words after cleaning HTML/special characters."
        )

    active_pipeline = _resolve_pipeline(pipeline=pipeline, model_path=model_path)

    start = time.perf_counter()
    predicted_label = str(active_pipeline.predict([cleaned])[0])
    conf_info = get_prediction_confidence(active_pipeline, [cleaned])[0]
    elapsed_ms = (time.perf_counter() - start) * 1000.0

    return {
        "sentiment": predicted_label,
        "confidence": conf_info["confidence"],
        "probabilities": conf_info["probabilities"],
        "supports_proba": conf_info["supports_proba"],
        "confidence_note": conf_info["confidence_note"],
        "original_review": original,
        "cleaned_review": cleaned,
        "model_name": _get_model_name(active_pipeline),
        "latency_ms": round(elapsed_ms, 2),
    }


def predict_multiple_reviews(
    reviews: Iterable[Any],
    pipeline: Optional[Pipeline] = None,
    model_path: Union[str, Path] = DEFAULT_MODEL_PATH,
    return_dataframe: bool = True,
) -> Union[pd.DataFrame, List[Dict[str, Any]]]:
    """Predict sentiment for a collection of customer reviews in bulk.

    Empty or whitespace-only reviews inside the batch are flagged cleanly rather
    than crashing the entire bulk job.

    Args:
        reviews: Iterable (list, Series, etc.) of raw review texts.
        pipeline: Optional pre-loaded fitted ``Pipeline``.
        model_path: Path to saved model artifact when ``pipeline`` is ``None``.
        return_dataframe: Return a ``pandas.DataFrame`` when ``True`` (default),
            otherwise a list of result dictionaries.

    Returns:
        DataFrame or list of dicts with predicted sentiment, model confidence,
        per-class probabilities, status, and confidence disclaimer.

    Raises:
        ValueError: If ``reviews`` is empty.
        FileNotFoundError: If the saved model file does not exist.
    """
    review_list = list(reviews) if reviews is not None else []
    if len(review_list) == 0:
        raise ValueError("Input review collection is empty; provide at least one review.")

    active_pipeline = _resolve_pipeline(pipeline=pipeline, model_path=model_path)

    originals: List[str] = []
    cleaned_list: List[str] = []
    valid_indices: List[int] = []

    for idx, raw in enumerate(review_list):
        if raw is None or (isinstance(raw, float) and np.isnan(raw)):
            orig = ""
        else:
            orig = str(raw).strip()
        cleaned = clean_review_text(orig)
        originals.append(orig)
        cleaned_list.append(cleaned)
        if cleaned:
            valid_indices.append(idx)

    preds_by_idx: Dict[int, str] = {}
    conf_by_idx: Dict[int, Dict[str, Any]] = {}

    if valid_indices:
        valid_cleaned = [cleaned_list[i] for i in valid_indices]
        batch_preds = active_pipeline.predict(valid_cleaned)
        batch_confs = get_prediction_confidence(active_pipeline, valid_cleaned)
        for pos, orig_idx in enumerate(valid_indices):
            preds_by_idx[orig_idx] = str(batch_preds[pos])
            conf_by_idx[orig_idx] = batch_confs[pos]

    records: List[Dict[str, Any]] = []
    for idx in range(len(review_list)):
        if idx in preds_by_idx:
            conf_info = conf_by_idx[idx]
            probs = conf_info["probabilities"]
            records.append(
                {
                    "original_review": originals[idx],
                    "cleaned_review": cleaned_list[idx],
                    "predicted_sentiment": preds_by_idx[idx],
                    "confidence": conf_info["confidence"],
                    "positive_probability": probs.get("Positive"),
                    "negative_probability": probs.get("Negative"),
                    "status": "ok",
                    "confidence_note": conf_info["confidence_note"],
                }
            )
        else:
            records.append(
                {
                    "original_review": originals[idx],
                    "cleaned_review": "",
                    "predicted_sentiment": None,
                    "confidence": None,
                    "positive_probability": None,
                    "negative_probability": None,
                    "status": "skipped_empty_review",
                    "confidence_note": "Review text was empty or contained no analyzable terms.",
                }
            )

    if return_dataframe:
        return pd.DataFrame(records)
    return records
