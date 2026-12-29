"""TF-IDF feature extraction utilities for ReviewSense AI.

This module configures and manages Scikit-learn's ``TfidfVectorizer`` with
unigram and bigram support while strictly preventing data leakage:
the vectorizer is fitted **only** on training text, and the fitted instance
is reused to transform validation, test, and production review text.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import joblib
import pandas as pd
from scipy.sparse import spmatrix
from sklearn.exceptions import NotFittedError
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.utils.validation import check_is_fitted

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_VECTORIZER_PATH = PROJECT_ROOT / "models" / "tfidf_vectorizer.joblib"

# Reusable default TF-IDF hyperparameters
DEFAULT_MAX_FEATURES = 15000
DEFAULT_NGRAM_RANGE: Tuple[int, int] = (1, 2)
DEFAULT_MIN_DF = 2
DEFAULT_MAX_DF = 0.95


def _validate_text_sequence(texts: Iterable[Any], name: str = "texts") -> List[str]:
    """Validate and normalize an iterable of text items into a list of strings.

    Args:
        texts: Iterable of review strings (e.g., list, Series, or array).
        name: Label used in error messages (e.g., ``"train_texts"``).

    Returns:
        List of cleaned string values (with missing entries converted to ``""``).

    Raises:
        ValueError: If ``texts`` is empty or contains only blank values.
    """
    if texts is None:
        raise ValueError(f"'{name}' cannot be None.")

    if isinstance(texts, pd.Series):
        items = texts.fillna("").astype(str).tolist()
    else:
        items = ["" if t is None or (isinstance(t, float) and pd.isna(t)) else str(t) for t in texts]

    if len(items) == 0:
        raise ValueError(f"'{name}' is empty. At least one review text is required.")

    if not any(item.strip() for item in items):
        raise ValueError(
            f"'{name}' contains only empty or whitespace-only reviews; cannot extract TF-IDF features."
        )

    return items


def create_tfidf_vectorizer(
    max_features: int = DEFAULT_MAX_FEATURES,
    ngram_range: Tuple[int, int] = DEFAULT_NGRAM_RANGE,
    min_df: Union[int, float] = DEFAULT_MIN_DF,
    max_df: Union[int, float] = DEFAULT_MAX_DF,
    sublinear_tf: bool = True,
    stop_words: Optional[Union[str, List[str]]] = None,
) -> TfidfVectorizer:
    """Create a reusable, pipeline-compatible Scikit-learn ``TfidfVectorizer``.

    Args:
        max_features: Maximum vocabulary size kept by term frequency (default ``15000``).
        ngram_range: Lower and upper n-gram boundary (default ``(1, 2)`` for unigrams + bigrams).
        min_df: Minimum document frequency for a term to be included (default ``2``).
        max_df: Maximum document frequency proportion/count (default ``0.95``).
        sublinear_tf: Apply ``1 + log(tf)`` scaling for improved linear model stability.
        stop_words: Optional stop-word list or ``"english"`` (default ``None`` so
            negation words like ``not`` and ``never`` are preserved for sentiment).

    Returns:
        Configured (unfitted) ``TfidfVectorizer`` instance.

    Raises:
        ValueError: If hyperparameters are invalid.
    """
    if max_features is not None and max_features <= 0:
        raise ValueError(f"max_features must be a positive integer, got {max_features}.")
    if (
        not isinstance(ngram_range, tuple)
        or len(ngram_range) != 2
        or ngram_range[0] < 1
        or ngram_range[1] < ngram_range[0]
    ):
        raise ValueError(
            f"ngram_range must be a tuple (min_n, max_n) with 1 <= min_n <= max_n, got {ngram_range}."
        )

    return TfidfVectorizer(
        max_features=max_features,
        ngram_range=ngram_range,
        min_df=min_df,
        max_df=max_df,
        sublinear_tf=sublinear_tf,
        stop_words=stop_words,
        strip_accents="unicode",
    )


def fit_transform_train_features(
    train_texts: Iterable[Any],
    vectorizer: Optional[TfidfVectorizer] = None,
    max_features: int = DEFAULT_MAX_FEATURES,
    ngram_range: Tuple[int, int] = DEFAULT_NGRAM_RANGE,
    min_df: Union[int, float] = DEFAULT_MIN_DF,
    max_df: Union[int, float] = DEFAULT_MAX_DF,
) -> Tuple[spmatrix, TfidfVectorizer]:
    """Fit a TF-IDF vectorizer ONLY on training text and return numerical features.

    Args:
        train_texts: Training review texts (must not include validation/test rows).
        vectorizer: Optional pre-configured ``TfidfVectorizer`` instance. If ``None``,
            one is created with ``create_tfidf_vectorizer()``.
        max_features: Maximum features when creating a new vectorizer.
        ngram_range: N-gram range when creating a new vectorizer.
        min_df: Minimum document frequency when creating a new vectorizer.
        max_df: Maximum document frequency when creating a new vectorizer.

    Returns:
        Tuple of ``(X_train_sparse_matrix, fitted_vectorizer)``.

    Raises:
        ValueError: If training text is empty or produces an empty vocabulary.
    """
    cleaned_train = _validate_text_sequence(train_texts, name="train_texts")
    vec = (
        vectorizer
        if vectorizer is not None
        else create_tfidf_vectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            min_df=min_df,
            max_df=max_df,
        )
    )

    try:
        X_train = vec.fit_transform(cleaned_train)
    except ValueError as exc:
        msg = str(exc).lower()
        if "empty vocabulary" in msg or "no terms remain" in msg:
            raise ValueError(
                "TF-IDF fitting produced an empty vocabulary. Ensure training reviews contain "
                "meaningful words, or lower 'min_df' / adjust 'max_df' for small datasets."
            ) from exc
        raise

    if X_train.shape[1] == 0:
        raise ValueError(
            "TF-IDF matrix has 0 features after fitting. Check preprocessing and min_df/max_df settings."
        )

    return X_train, vec


def transform_text_features(
    texts: Iterable[Any],
    vectorizer: TfidfVectorizer,
    name: str = "texts",
) -> spmatrix:
    """Transform test or unseen review texts using an already-fitted TF-IDF vectorizer.

    Never refits the vectorizer, ensuring zero data leakage between train and test splits.

    Args:
        texts: Unseen or test review texts to vectorize.
        vectorizer: A previously fitted ``TfidfVectorizer``.
        name: Label used in validation error messages.

    Returns:
        Sparse TF-IDF numerical feature matrix with shape ``(n_samples, n_features)``.

    Raises:
        ValueError: If ``vectorizer`` is not fitted or ``texts`` is empty.
    """
    try:
        check_is_fitted(vectorizer, attributes=["vocabulary_", "idf_"])
    except NotFittedError as exc:
        raise ValueError(
            "The provided TfidfVectorizer is not fitted. "
            "Fit it on training text with fit_transform_train_features() before transforming."
        ) from exc

    cleaned = _validate_text_sequence(texts, name=name)
    return vectorizer.transform(cleaned)


def extract_train_test_features(
    train_texts: Iterable[Any],
    test_texts: Iterable[Any],
    vectorizer: Optional[TfidfVectorizer] = None,
    max_features: int = DEFAULT_MAX_FEATURES,
    ngram_range: Tuple[int, int] = DEFAULT_NGRAM_RANGE,
    min_df: Union[int, float] = DEFAULT_MIN_DF,
    max_df: Union[int, float] = DEFAULT_MAX_DF,
) -> Tuple[spmatrix, spmatrix, TfidfVectorizer]:
    """Fit TF-IDF on training text only, then transform test text without data leakage.

    Args:
        train_texts: Training split review texts.
        test_texts: Held-out test split review texts.
        vectorizer: Optional pre-configured ``TfidfVectorizer``.
        max_features: Maximum vocabulary size when creating a new vectorizer.
        ngram_range: N-gram range (default ``(1, 2)`` for unigrams and bigrams).
        min_df: Minimum document frequency.
        max_df: Maximum document frequency.

    Returns:
        Tuple of ``(X_train, X_test, fitted_vectorizer)``.
    """
    X_train, fitted_vec = fit_transform_train_features(
        train_texts=train_texts,
        vectorizer=vectorizer,
        max_features=max_features,
        ngram_range=ngram_range,
        min_df=min_df,
        max_df=max_df,
    )
    X_test = transform_text_features(test_texts, fitted_vec, name="test_texts")
    return X_train, X_test, fitted_vec


def save_vectorizer(
    vectorizer: TfidfVectorizer,
    path: Union[str, Path] = DEFAULT_VECTORIZER_PATH,
) -> Path:
    """Persist a fitted ``TfidfVectorizer`` to disk via ``joblib``."""
    try:
        check_is_fitted(vectorizer, attributes=["vocabulary_", "idf_"])
    except NotFittedError as exc:
        raise ValueError("Cannot save an unfitted TfidfVectorizer.") from exc

    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(vectorizer, dest)
    return dest


def load_vectorizer(
    path: Union[str, Path] = DEFAULT_VECTORIZER_PATH,
) -> TfidfVectorizer:
    """Load a fitted ``TfidfVectorizer`` from disk."""
    src = Path(path)
    if not src.exists():
        raise FileNotFoundError(
            f"Saved TF-IDF vectorizer not found at '{src}'. Train and save the pipeline first."
        )
    vec = joblib.load(src)
    if not isinstance(vec, TfidfVectorizer):
        raise TypeError(f"Expected a TfidfVectorizer in '{src}', got {type(vec).__name__}.")
    check_is_fitted(vec, attributes=["vocabulary_", "idf_"])
    return vec


def get_feature_summary(vectorizer: TfidfVectorizer) -> Dict[str, Any]:
    """Return metadata about a fitted ``TfidfVectorizer``."""
    check_is_fitted(vectorizer, attributes=["vocabulary_", "idf_"])
    feature_names = vectorizer.get_feature_names_out()
    return {
        "vocabulary_size": int(len(feature_names)),
        "ngram_range": vectorizer.ngram_range,
        "max_features": vectorizer.max_features,
        "min_df": vectorizer.min_df,
        "max_df": vectorizer.max_df,
        "sample_features": [str(f) for f in feature_names[:15]],
    }
