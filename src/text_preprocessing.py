"""Text preprocessing and sentiment label preparation for ReviewSense AI.

This module cleans Amazon product reviews, removes missing and duplicate
records, normalizes review text consistently while preserving the original
review text, maps 1–5 star ratings (or validates existing sentiment labels)
for binary classification, and saves processed output to
``data/processed/cleaned_reviews.csv`` without ever modifying raw data.
"""

from __future__ import annotations

import html
import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import pandas as pd

from src.data_loader import validate_review_columns

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PROCESSED_PATH = PROJECT_ROOT / "data" / "processed" / "cleaned_reviews.csv"

# Precompiled regex patterns for fast, consistent text cleaning
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_SPECIAL_CHAR_RE = re.compile(r"[^a-zA-Z0-9\s']")
_APOSTROPHE_EDGE_RE = re.compile(r"(?<!\w)'|'(?!\w)")
_WHITESPACE_RE = re.compile(r"\s+")

# Accepted pre-existing binary sentiment encodings (case-insensitive)
_POSITIVE_TOKENS = frozenset({"positive", "pos", "1", "1.0", "true", "good", "__label__2"})
_NEGATIVE_TOKENS = frozenset({"negative", "neg", "0", "0.0", "-1", "false", "bad", "__label__1"})
_NEUTRAL_TOKENS = frozenset({"neutral", "neu", "mixed", "3", "3.0"})


def normalize_text(text: Any) -> str:
    """Normalize text consistently using Unicode NFKC, lowercasing, and whitespace folding.

    Args:
        text: Raw or partially cleaned text value.

    Returns:
        Normalized lowercase string with single spaces and no leading/trailing whitespace.
    """
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    value = unicodedata.normalize("NFKC", str(text))
    value = value.lower()
    value = _WHITESPACE_RE.sub(" ", value).strip()
    return value


def clean_review_text(text: Any) -> str:
    """Clean a single customer review while preserving sentiment-bearing words.

    Performs HTML entity unescaping, HTML tag removal, URL removal, special
    character cleanup (preserving internal apostrophes like ``don't``), and
    consistent text normalization.

    Args:
        text: Raw review string (or missing value).

    Returns:
        Cleaned and normalized review text string.
    """
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""

    value = html.unescape(str(text))
    value = _HTML_TAG_RE.sub(" ", value)
    value = _URL_RE.sub(" ", value)
    value = normalize_text(value)
    value = _SPECIAL_CHAR_RE.sub(" ", value)
    value = _APOSTROPHE_EDGE_RE.sub(" ", value)
    value = _WHITESPACE_RE.sub(" ", value).strip()
    return value


def remove_missing_reviews(
    df: pd.DataFrame,
    text_col: str,
) -> Tuple[pd.DataFrame, int]:
    """Remove rows where the review text column is missing or blank.

    Args:
        df: Input reviews DataFrame.
        text_col: Name of the review text column.

    Returns:
        Tuple of ``(filtered_df, removed_count)``.

    Raises:
        KeyError: If ``text_col`` does not exist in ``df``.
    """
    if text_col not in df.columns:
        raise KeyError(f"Review text column '{text_col}' not found in DataFrame.")

    initial_count = len(df)
    valid_mask = df[text_col].notna() & df[text_col].astype(str).str.strip().ne("")
    cleaned_df = df.loc[valid_mask].copy()
    removed_count = initial_count - len(cleaned_df)
    return cleaned_df, int(removed_count)


def remove_duplicate_reviews(
    df: pd.DataFrame,
    subset_col: Optional[str] = None,
) -> Tuple[pd.DataFrame, int]:
    """Remove duplicate review records while keeping the first occurrence.

    Args:
        df: Input reviews DataFrame.
        subset_col: Optional column name (such as ``cleaned_review`` or raw
            review text) used to identify duplicate reviews. If ``None``, exact
            full-row duplicates are removed.

    Returns:
        Tuple of ``(deduplicated_df, removed_count)``.
    """
    initial_count = len(df)
    if subset_col is not None:
        if subset_col not in df.columns:
            raise KeyError(f"Deduplication column '{subset_col}' not found in DataFrame.")
        deduped_df = df.drop_duplicates(subset=[subset_col], keep="first").copy()
    else:
        deduped_df = df.drop_duplicates(keep="first").copy()

    removed_count = initial_count - len(deduped_df)
    return deduped_df, int(removed_count)


def create_sentiment_labels(
    df: pd.DataFrame,
    label_col: str,
    output_col: str = "sentiment",
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Create or validate binary Positive/Negative sentiment labels.

    - If ``label_col`` contains numeric 1–5 star ratings:
      * 4 and 5 -> ``"Positive"``
      * 1 and 2 -> ``"Negative"``
      * 3 -> excluded as neutral
    - If ``label_col`` already contains sentiment labels (e.g., Positive/Negative),
      they are validated and standardized without inventing labels.

    Args:
        df: Input reviews DataFrame.
        label_col: Name of the rating or existing sentiment label column.
        output_col: Name of the standardized output sentiment column.

    Returns:
        Tuple of ``(labeled_df, label_stats)``.

    Raises:
        KeyError: If ``label_col`` does not exist in ``df``.
        ValueError: If no valid Positive/Negative labels can be derived.
    """
    if label_col not in df.columns:
        raise KeyError(f"Label column '{label_col}' not found in DataFrame.")

    work = df.copy()
    raw_series = work[label_col]

    # Detect whether the column represents 1–5 star numeric ratings
    numeric_series = pd.to_numeric(raw_series, errors="coerce")
    non_null_count = int(raw_series.notna().sum())
    numeric_valid_count = int(numeric_series.notna().sum())

    is_star_rating = (
        non_null_count > 0
        and numeric_valid_count / non_null_count >= 0.90
        and numeric_series.dropna().between(1, 5).all()
        and numeric_series.dropna().max() > 1
    )

    neutral_excluded = 0
    invalid_excluded = 0

    if is_star_rating:
        label_source = "star_rating"
        neutral_mask = numeric_series == 3
        pos_mask = numeric_series.isin([4, 5])
        neg_mask = numeric_series.isin([1, 2])

        neutral_excluded = int(neutral_mask.sum())
        invalid_excluded = int((~(pos_mask | neg_mask | neutral_mask)).sum())

        work[output_col] = np.where(
            pos_mask,
            "Positive",
            np.where(neg_mask, "Negative", None),
        )
    else:
        label_source = "existing_sentiment_label"

        def _validate_existing(val: Any) -> Optional[str]:
            if pd.isna(val):
                return None
            token = str(val).strip().lower()
            if token in _POSITIVE_TOKENS:
                return "Positive"
            if token in _NEGATIVE_TOKENS:
                return "Negative"
            if token in _NEUTRAL_TOKENS:
                return "__NEUTRAL__"
            return None

        mapped = raw_series.map(_validate_existing)
        neutral_excluded = int((mapped == "__NEUTRAL__").sum())
        invalid_excluded = int(mapped.isna().sum())
        work[output_col] = mapped.where(mapped.isin(["Positive", "Negative"]), None)

    labeled_df = work[work[output_col].isin(["Positive", "Negative"])].copy()

    if labeled_df.empty:
        raise ValueError(
            f"No valid Positive/Negative labels could be derived from column '{label_col}'. "
            "Verify that the column contains 1–5 star ratings or Positive/Negative labels."
        )

    pos_count = int((labeled_df[output_col] == "Positive").sum())
    neg_count = int((labeled_df[output_col] == "Negative").sum())

    stats = {
        "label_source": label_source,
        "neutral_reviews_excluded": neutral_excluded,
        "invalid_labels_excluded": invalid_excluded,
        "positive_count": pos_count,
        "negative_count": neg_count,
    }
    return labeled_df, stats


def preprocess_reviews(
    df: pd.DataFrame,
    text_col: Optional[str] = None,
    label_col: Optional[str] = None,
    output_path: Optional[Union[str, Path]] = DEFAULT_PROCESSED_PATH,
    save: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Run the complete text cleaning and binary sentiment preparation pipeline.

    Preserves the original review text in ``original_review``, writes cleaned
    normalized text to ``cleaned_review``, and standardizes binary labels in
    ``sentiment``. Saves the processed CSV to ``data/processed/cleaned_reviews.csv``
    when ``save=True`` and never overwrites raw datasets.

    Args:
        df: Raw Amazon reviews DataFrame.
        text_col: Optional explicit review text column name (auto-detected if ``None``).
        label_col: Optional explicit rating/sentiment column name (auto-detected if ``None``).
        output_path: Destination CSV path for processed data.
        save: Whether to persist the processed DataFrame to ``output_path``.

    Returns:
        Tuple of ``(processed_df, cleaning_summary)``.
    """
    validated = validate_review_columns(
        df,
        text_col=text_col,
        label_col=label_col,
        require_label=True,
    )
    resolved_text_col = str(validated["text_col"])
    resolved_label_col = str(validated["label_col"])

    original_row_count = int(len(df))

    # 1. Remove missing or blank reviews
    work, missing_removed = remove_missing_reviews(df, text_col=resolved_text_col)

    # 2. Preserve original review text in a dedicated column and clean text
    work["original_review"] = work[resolved_text_col].astype(str).str.strip()
    work["cleaned_review"] = work["original_review"].map(clean_review_text)

    # Drop reviews that became empty after removing HTML/URLs/special chars
    non_empty_clean_mask = work["cleaned_review"].str.len() > 0
    empty_after_clean_removed = int((~non_empty_clean_mask).sum())
    work = work.loc[non_empty_clean_mask].copy()

    # 3. Remove duplicate reviews based on normalized cleaned text
    work, duplicates_removed = remove_duplicate_reviews(work, subset_col="cleaned_review")

    # 4. Create or validate binary Positive/Negative sentiment labels (excluding neutral 3-star)
    work, label_stats = create_sentiment_labels(
        work,
        label_col=resolved_label_col,
        output_col="sentiment",
    )

    work = work.reset_index(drop=True)
    final_row_count = int(len(work))

    saved_path_str: Optional[str] = None
    if save and output_path is not None:
        dest = Path(output_path)
        # Guardrail: never allow writing inside data/raw/
        if "raw" in {part.lower() for part in dest.parts}:
            raise ValueError(
                f"Refusing to write processed output into a raw data directory: '{dest}'."
            )
        dest.parent.mkdir(parents=True, exist_ok=True)
        work.to_csv(dest, index=False, encoding="utf-8")
        saved_path_str = str(dest)

    cleaning_summary: Dict[str, Any] = {
        "original_row_count": original_row_count,
        "missing_reviews_removed": missing_removed,
        "empty_after_cleaning_removed": empty_after_clean_removed,
        "duplicate_reviews_removed": duplicates_removed,
        "neutral_reviews_excluded": label_stats["neutral_reviews_excluded"],
        "invalid_labels_excluded": label_stats["invalid_labels_excluded"],
        "final_row_count": final_row_count,
        "positive_count": label_stats["positive_count"],
        "negative_count": label_stats["negative_count"],
        "label_source": label_stats["label_source"],
        "text_col_used": resolved_text_col,
        "label_col_used": resolved_label_col,
        "output_path": saved_path_str,
    }

    return work, cleaning_summary
