"""Model loading, persistence, and real-time sentiment inference."""

from __future__ import annotations

import json
import pickle
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

from ml.preprocessing import clean_text

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
DEFAULT_PIPELINE_PATH = MODELS_DIR / "sentiment_pipeline.joblib"
DEFAULT_METRICS_PATH = MODELS_DIR / "metrics.json"


@dataclass
class PredictionResult:
    """Structured output returned by ModelManager.predict_single."""

    sentiment: str
    confidence: Optional[float]
    probabilities: Dict[str, float] = field(default_factory=dict)
    cleaned_text: str = ""
    word_count: int = 0
    char_count: int = 0
    token_count: int = 0
    latency_ms: float = 0.0
    model_name: str = ""
    top_signals: List[Tuple[str, float]] = field(default_factory=list)


def _safe_load_artifact(path: Path) -> Any:
    """Load a joblib or pickle model artifact safely."""
    try:
        return joblib.load(path)
    except Exception:
        with open(path, "rb") as f:
            return pickle.load(f)


def _normalize_predicted_label(raw_label: Any) -> str:
    s = str(raw_label).strip().lower()
    if s in {"positive", "pos", "1", "1.0", "true", "2", "__label__2"}:
        return "Positive"
    if s in {"negative", "neg", "0", "0.0", "-1", "false", "__label__1"}:
        return "Negative"
    return str(raw_label).title()


class ModelManager:
    """Discovers, loads, and serves a real Scikit-learn sentiment model."""

    def __init__(self, models_dir: Path = MODELS_DIR) -> None:
        self.models_dir = Path(models_dir)
        self.pipeline: Any = None
        self.model: Any = None
        self.vectorizer: Any = None
        self.model_path: Optional[Path] = None
        self.vectorizer_path: Optional[Path] = None
        self.metrics: Optional[Dict[str, Any]] = None
        self.load_error: Optional[str] = None
        self.refresh()

    @property
    def is_ready(self) -> bool:
        return self.pipeline is not None or (
            self.model is not None and self.vectorizer is not None
        )

    @property
    def estimator(self) -> Any:
        if self.pipeline is not None:
            if hasattr(self.pipeline, "steps") and self.pipeline.steps:
                return self.pipeline.steps[-1][1]
            return self.pipeline
        return self.model

    @property
    def active_vectorizer(self) -> Any:
        if self.pipeline is not None and hasattr(self.pipeline, "steps"):
            for _, step in self.pipeline.steps:
                if hasattr(step, "transform") and hasattr(step, "get_feature_names_out"):
                    return step
        return self.vectorizer

    @property
    def model_name(self) -> str:
        if not self.is_ready:
            return "Not Loaded"
        est = self.estimator
        return type(est).__name__ if est is not None else "Scikit-learn Pipeline"

    def refresh(self) -> None:
        """Scan models/ and workspace root for existing trained model artifacts."""
        self.pipeline = None
        self.model = None
        self.vectorizer = None
        self.model_path = None
        self.vectorizer_path = None
        self.metrics = None
        self.load_error = None

        # 1. Load saved evaluation metrics if present (supports src/evaluation.py & models/)
        for metrics_candidate in [
            PROJECT_ROOT / "outputs" / "reports" / "evaluation_metrics.json",
            self.models_dir / "metrics.json",
            PROJECT_ROOT / "metrics.json",
        ]:
            if metrics_candidate.exists():
                try:
                    with open(metrics_candidate, "r", encoding="utf-8") as f:
                        self.metrics = json.load(f)
                    break
                except Exception:
                    pass

        # 2. Discover model files
        search_dirs = [self.models_dir, PROJECT_ROOT]
        artifact_files: List[Path] = []
        for directory in search_dirs:
            if directory.exists():
                for ext in ("*.joblib", "*.pkl", "*.pickle"):
                    artifact_files.extend(sorted(directory.glob(ext)))

        if not artifact_files:
            return

        # Prioritize explicit pipeline file first
        prioritized = sorted(
            artifact_files,
            key=lambda p: (
                0 if "pipeline" in p.stem.lower() else
                1 if "model" in p.stem.lower() or "sentiment" in p.stem.lower() else
                2 if "vec" in p.stem.lower() or "tfidf" in p.stem.lower() else 3
            ),
        )

        vec_candidates = [
            p for p in artifact_files
            if any(k in p.stem.lower() for k in ("vec", "tfidf", "count"))
        ]

        for candidate in prioritized:
            if candidate in vec_candidates:
                continue
            try:
                obj = _safe_load_artifact(candidate)
                # Unified sklearn Pipeline (accepts raw text directly)
                if hasattr(obj, "predict") and hasattr(obj, "steps"):
                    self.pipeline = obj
                    self.model_path = candidate
                    return
                # Standalone estimator paired with a vectorizer
                if hasattr(obj, "predict"):
                    self.model = obj
                    self.model_path = candidate
                    for vc in vec_candidates:
                        try:
                            vec = _safe_load_artifact(vc)
                            if hasattr(vec, "transform"):
                                self.vectorizer = vec
                                self.vectorizer_path = vc
                                return
                        except Exception:
                            continue
                    # If model accepts raw strings directly
                    return
            except Exception as exc:
                self.load_error = f"Failed to load {candidate.name}: {exc}"

    def _transform_texts(self, texts: List[str]) -> Any:
        cleaned = [clean_text(t) for t in texts]
        if self.pipeline is not None:
            return cleaned
        if self.vectorizer is not None:
            return self.vectorizer.transform(cleaned)
        return cleaned

    def _predict_internal(self, texts: List[str]) -> Tuple[List[str], List[Optional[float]], List[Dict[str, float]]]:
        if not self.is_ready:
            raise RuntimeError("No trained Scikit-learn sentiment model is currently loaded.")

        features = self._transform_texts(texts)
        predictor = self.pipeline if self.pipeline is not None else self.model

        raw_preds = predictor.predict(features)
        labels = [_normalize_predicted_label(p) for p in raw_preds]

        confidences: List[Optional[float]] = [None] * len(labels)
        prob_dicts: List[Dict[str, float]] = [{} for _ in labels]

        classes = getattr(predictor, "classes_", None)
        if classes is None and hasattr(self.estimator, "classes_"):
            classes = self.estimator.classes_

        if hasattr(predictor, "predict_proba"):
            try:
                probs = predictor.predict_proba(features)
                norm_classes = [_normalize_predicted_label(c) for c in classes] if classes is not None else []
                for idx, row in enumerate(probs):
                    confidences[idx] = float(np.max(row))
                    if len(norm_classes) == len(row):
                        prob_dicts[idx] = {
                            norm_classes[i]: float(row[i]) for i in range(len(row))
                        }
            except Exception:
                pass
        elif hasattr(predictor, "decision_function"):
            try:
                scores = predictor.decision_function(features)
                scores_arr = np.atleast_1d(scores)
                for idx, val in enumerate(scores_arr):
                    margin = float(val) if np.ndim(val) == 0 else float(np.max(val))
                    # Sigmoid approximation for margin-based linear models
                    prob_pos = float(1.0 / (1.0 + np.exp(-margin)))
                    confidences[idx] = max(prob_pos, 1.0 - prob_pos)
                    prob_dicts[idx] = {
                        "Positive": prob_pos,
                        "Negative": 1.0 - prob_pos,
                    }
            except Exception:
                pass

        return labels, confidences, prob_dicts

    def _extract_top_signals(self, cleaned_text: str, top_n: int = 6) -> List[Tuple[str, float]]:
        """Extract top contributing n-grams for linear models + TF-IDF/CountVectorizer."""
        vec = self.active_vectorizer
        est = self.estimator
        if vec is None or est is None or not hasattr(est, "coef_"):
            return []
        try:
            X = vec.transform([cleaned_text])
            coef = est.coef_
            if coef.ndim > 1:
                coef = coef[0]
            feature_names = vec.get_feature_names_out()
            nz_indices = X.nonzero()[1]
            if len(nz_indices) == 0:
                return []

            # Determine sign orientation based on positive class
            classes = getattr(est, "classes_", None)
            flip = 1.0
            if classes is not None and len(classes) == 2:
                if _normalize_predicted_label(classes[1]) != "Positive":
                    flip = -1.0

            contributions = []
            for idx in nz_indices:
                weight = float(X[0, idx] * coef[idx] * flip)
                contributions.append((str(feature_names[idx]), weight))
            contributions.sort(key=lambda item: abs(item[1]), reverse=True)
            return contributions[:top_n]
        except Exception:
            return []

    def predict_single(self, text: str) -> PredictionResult:
        """Predict sentiment for a single review with timing and signal details."""
        start = time.perf_counter()
        cleaned = clean_text(text)
        labels, confidences, prob_dicts = self._predict_internal([text])
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        signals = self._extract_top_signals(cleaned)
        return PredictionResult(
            sentiment=labels[0],
            confidence=confidences[0],
            probabilities=prob_dicts[0],
            cleaned_text=cleaned,
            word_count=len(text.split()),
            char_count=len(text),
            token_count=len(cleaned.split()) if cleaned else 0,
            latency_ms=elapsed_ms,
            model_name=self.model_name,
            top_signals=signals,
        )

    def predict_batch(self, texts: List[str]) -> pd.DataFrame:
        """Predict sentiment for a batch of reviews and return a results DataFrame."""
        labels, confidences, prob_dicts = self._predict_internal(texts)
        rows = []
        for idx, label in enumerate(labels):
            probs = prob_dicts[idx]
            rows.append(
                {
                    "predicted_sentiment": label,
                    "confidence": confidences[idx],
                    "positive_prob": probs.get("Positive"),
                    "negative_prob": probs.get("Negative"),
                }
            )
        return pd.DataFrame(rows)
