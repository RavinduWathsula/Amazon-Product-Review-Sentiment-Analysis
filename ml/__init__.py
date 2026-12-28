"""Reusable Machine Learning package for ReviewSense AI.

All ML preprocessing, training, evaluation, inference, and dataset analytics
live in this package, completely decoupled from the Streamlit UI.
"""

from ml.preprocessing import (
    clean_text,
    detect_columns,
    normalize_sentiment_labels,
    prepare_dataframe,
)
from ml.model_manager import ModelManager, PredictionResult
from ml.trainer import train_and_evaluate_model, TrainingResult
from ml.analytics import (
    load_project_dataset,
    compute_dataset_summary,
    compute_sentiment_trend,
    compute_product_sentiment,
    compute_top_words,
    compute_review_length_patterns,
)

__all__ = [
    "clean_text",
    "detect_columns",
    "normalize_sentiment_labels",
    "prepare_dataframe",
    "ModelManager",
    "PredictionResult",
    "train_and_evaluate_model",
    "TrainingResult",
    "load_project_dataset",
    "compute_dataset_summary",
    "compute_sentiment_trend",
    "compute_product_sentiment",
    "compute_top_words",
    "compute_review_length_patterns",
]
