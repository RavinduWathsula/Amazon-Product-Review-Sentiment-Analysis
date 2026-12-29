"""Text preprocessing and dataset schema detection utilities."""

from __future__ import annotations

import html
import re
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd


# Standard English stopwords used for lightweight keyword extraction
# (keeps the package zero-download without requiring NLTK corpora).
STOPWORDS = frozenset(
    {
        "a", "about", "above", "after", "again", "against", "all", "am", "an",
        "and", "any", "are", "aren", "as", "at", "be", "because", "been",
        "before", "being", "below", "between", "both", "but", "by", "can",
        "could", "did", "do", "does", "doing", "don", "down", "during", "each",
        "few", "for", "from", "further", "had", "has", "have", "having", "he",
        "her", "here", "hers", "herself", "him", "himself", "his", "how", "i",
        "if", "in", "into", "is", "it", "its", "itself", "just", "ll", "me",
        "more", "most", "my", "myself", "no", "nor", "not", "now", "of", "off",
        "on", "once", "only", "or", "other", "our", "ours", "ourselves", "out",
        "over", "own", "re", "s", "same", "she", "should", "so", "some", "such",
        "t", "than", "that", "the", "their", "theirs", "them", "themselves",
        "then", "there", "these", "they", "this", "those", "through", "to",
        "too", "under", "until", "up", "ve", "very", "was", "we", "were",
        "what", "when", "where", "which", "while", "who", "whom", "why", "will",
        "with", "would", "you", "your", "yours", "yourself", "yourselves",
        "one", "also", "get", "got", "use", "used", "using", "really", "much",
        "even", "still", "make", "made", "well", "bought", "buy", "product",
        "item", "amazon", "review",
    }
)

TEXT_COLUMN_CANDIDATES = [
    "original_review", "review_text", "reviewtext", "reviews.text", "text", "review",
    "cleaned_review", "content", "body", "comment", "comments", "feedback", "summary",
    "verified_reviews", "review_body", "message",
]

SENTIMENT_COLUMN_CANDIDATES = [
    "sentiment", "label", "target", "polarity", "class", "sentiment_label",
]

RATING_COLUMN_CANDIDATES = [
    "rating", "score", "overall", "reviews.rating", "stars", "star_rating",
]

PRODUCT_COLUMN_CANDIDATES = [
    "product", "product_name", "productid", "asin", "name", "item",
    "category", "product_title", "title", "variation",
]

DATE_COLUMN_CANDIDATES = [
    "date", "review_date", "reviewtime", "reviews.date", "time", "timestamp",
    "created_at", "updated_at",
]

_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_NON_ALPHA_RE = re.compile(r"[^a-zA-Z0-9\s']")
_MULTISPACE_RE = re.compile(r"\s+")


def clean_text(text: object) -> str:
    """Clean a raw customer review while preserving sentiment-bearing words."""
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    value = html.unescape(str(text))
    value = _URL_RE.sub(" ", value)
    value = _HTML_TAG_RE.sub(" ", value)
    value = value.lower()
    value = _NON_ALPHA_RE.sub(" ", value)
    value = _MULTISPACE_RE.sub(" ", value).strip()
    return value


def _match_column(columns: list[str], candidates: list[str]) -> Optional[str]:
    lower_map = {col.strip().lower(): col for col in columns}
    for cand in candidates:
        if cand in lower_map:
            return lower_map[cand]
    for col in columns:
        col_low = col.strip().lower()
        for cand in candidates:
            if cand in col_low:
                return col
    return None


def detect_columns(df: pd.DataFrame) -> Dict[str, Optional[str]]:
    """Auto-detect review text, sentiment, rating, product, and date columns."""
    cols = list(df.columns)
    text_col = _match_column(cols, TEXT_COLUMN_CANDIDATES)

    # Fallback: pick object column with highest average string length
    if text_col is None:
        object_cols = [c for c in cols if df[c].dtype == "object"]
        if object_cols:
            avg_lens = {
                c: df[c].dropna().astype(str).str.len().mean()
                for c in object_cols
            }
            best_col = max(avg_lens, key=lambda k: avg_lens[k] if pd.notna(avg_lens[k]) else 0)
            if pd.notna(avg_lens[best_col]) and avg_lens[best_col] >= 12:
                text_col = best_col

    return {
        "text": text_col,
        "sentiment": _match_column(cols, SENTIMENT_COLUMN_CANDIDATES),
        "rating": _match_column(cols, RATING_COLUMN_CANDIDATES),
        "product": _match_column(cols, PRODUCT_COLUMN_CANDIDATES),
        "date": _match_column(cols, DATE_COLUMN_CANDIDATES),
    }


def normalize_sentiment_labels(series: pd.Series) -> pd.Series:
    """Normalize diverse sentiment representations to 'Positive' / 'Negative'."""
    def _map_value(val: object) -> Optional[str]:
        if pd.isna(val):
            return None
        s = str(val).strip().lower()
        if s in {"positive", "pos", "1", "1.0", "true", "good", "2", "__label__2"}:
            return "Positive"
        if s in {"negative", "neg", "0", "0.0", "-1", "false", "bad", "__label__1"}:
            return "Negative"
        return None

    return series.map(_map_value)


def derive_sentiment_from_rating(series: pd.Series) -> pd.Series:
    """Map numeric Amazon 1-5 star ratings to binary sentiment (<=2 Neg, >=4 Pos)."""
    numeric = pd.to_numeric(series, errors="coerce")

    def _map_rating(val: float) -> Optional[str]:
        if pd.isna(val):
            return None
        if val >= 4:
            return "Positive"
        if val <= 2:
            return "Negative"
        return None  # Neutral 3-star reviews excluded from binary training

    return numeric.map(_map_rating)


def prepare_dataframe(
    df: pd.DataFrame,
    text_col: Optional[str] = None,
    sentiment_col: Optional[str] = None,
    rating_col: Optional[str] = None,
    product_col: Optional[str] = None,
    date_col: Optional[str] = None,
) -> Tuple[pd.DataFrame, Dict[str, Optional[str]]]:
    """Return a standardized copy of a reviews dataframe with detected schema."""
    detected = detect_columns(df)
    schema = {
        "text": text_col or detected["text"],
        "sentiment": sentiment_col or detected["sentiment"],
        "rating": rating_col or detected["rating"],
        "product": product_col or detected["product"],
        "date": date_col or detected["date"],
    }

    work = df.copy()
    if schema["text"] and schema["text"] in work.columns:
        work["review_text"] = work[schema["text"]].fillna("").astype(str).str.strip()
        work["clean_text"] = work["review_text"].map(clean_text)
        work = work[work["review_text"].str.len() > 0].copy()
    else:
        work["review_text"] = ""
        work["clean_text"] = ""

    if schema["sentiment"] and schema["sentiment"] in work.columns:
        work["sentiment"] = normalize_sentiment_labels(work[schema["sentiment"]])
    elif schema["rating"] and schema["rating"] in work.columns:
        work["sentiment"] = derive_sentiment_from_rating(work[schema["rating"]])
    else:
        work["sentiment"] = None

    if schema["product"] and schema["product"] in work.columns:
        work["product_name"] = work[schema["product"]].fillna("Unknown Product").astype(str).str.strip()
    else:
        work["product_name"] = None

    if schema["date"] and schema["date"] in work.columns:
        raw_dates = work[schema["date"]]
        if pd.api.types.is_numeric_dtype(raw_dates):
            # Amazon datasets often store Unix epoch seconds in 'Time'
            work["review_date"] = pd.to_datetime(raw_dates, unit="s", errors="coerce")
        else:
            work["review_date"] = pd.to_datetime(raw_dates, format="mixed", errors="coerce")
    else:
        work["review_date"] = pd.NaT

    if schema["rating"] and schema["rating"] in work.columns:
        work["rating_value"] = pd.to_numeric(work[schema["rating"]], errors="coerce")
    else:
        work["rating_value"] = np.nan

    work["char_count"] = work["review_text"].str.len()
    work["word_count"] = work["review_text"].str.split().str.len()

    return work, schema
