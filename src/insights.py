"""Dataset and prediction insights generation for ReviewSense AI.

Computes real sentiment counts, percentages, distributions, and frequent
positive/negative terms from processed Amazon review datasets or model
prediction outputs. Never fabricates insights and explicitly documents the
analytical limits of word-frequency summaries.
"""

from __future__ import annotations

import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Union

import pandas as pd

from src.text_preprocessing import DEFAULT_PROCESSED_PATH, clean_review_text

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INSIGHTS_REPORT_PATH = PROJECT_ROOT / "outputs" / "reports" / "business_insights.json"

INSIGHTS_LIMITATION_NOTE = (
    "Frequently used words highlight recurring surface terms, but they do not always "
    "represent the full context, nuance, negation, or sarcasm of customer opinions. "
    "Likewise, sentiment polarity alone does not prove whether a product is objectively good or bad."
)

# Common stopwords excluded from keyword frequency summaries
_STOPWORDS = frozenset(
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


def _resolve_sentiment_column(df: pd.DataFrame, sentiment_col: Optional[str]) -> str:
    """Resolve the active sentiment column (supports ground-truth or predicted labels)."""
    if sentiment_col and sentiment_col in df.columns:
        return sentiment_col
    for candidate in ("sentiment", "predicted_sentiment"):
        if candidate in df.columns:
            return candidate
    raise KeyError(
        f"Sentiment column not found. Expected '{sentiment_col}', 'sentiment', or "
        f"'predicted_sentiment'. Available columns: {list(df.columns)}"
    )


def _resolve_text_column(df: pd.DataFrame, text_col: Optional[str]) -> str:
    """Resolve the active review text column."""
    if text_col and text_col in df.columns:
        return text_col
    for candidate in ("cleaned_review", "original_review", "review_text"):
        if candidate in df.columns:
            return candidate
    raise KeyError(
        f"Review text column not found. Expected '{text_col}', 'cleaned_review', "
        f"'original_review', or 'review_text'. Available columns: {list(df.columns)}"
    )


def load_processed_reviews(
    path: Union[str, Path] = DEFAULT_PROCESSED_PATH,
) -> Optional[pd.DataFrame]:
    """Load the processed reviews CSV if it exists; return ``None`` otherwise."""
    src = Path(path)
    if not src.exists():
        return None
    df = pd.read_csv(src, low_memory=False)
    return df if not df.empty else None


def get_sentiment_distribution(
    df: pd.DataFrame,
    sentiment_col: Optional[str] = "sentiment",
) -> Dict[str, Any]:
    """Calculate real sentiment counts, percentages, and distribution table.

    Args:
        df: Processed reviews DataFrame or bulk predictions DataFrame.
        sentiment_col: Column containing ``Positive``/``Negative`` labels.

    Returns:
        Dictionary with ``total_reviews``, ``labeled_reviews``,
        ``positive_count``, ``negative_count``, ``positive_percentage``,
        ``negative_percentage``, and ``distribution_df``.
    """
    if df is None or df.empty:
        empty_dist = pd.DataFrame(columns=["sentiment", "count", "percentage"])
        return {
            "total_reviews": 0,
            "labeled_reviews": 0,
            "positive_count": 0,
            "negative_count": 0,
            "positive_percentage": 0.0,
            "negative_percentage": 0.0,
            "distribution_df": empty_dist,
        }

    col = _resolve_sentiment_column(df, sentiment_col)
    total_reviews = int(len(df))
    normalized = df[col].dropna().astype(str).str.strip().str.title()

    pos_count = int((normalized == "Positive").sum())
    neg_count = int((normalized == "Negative").sum())
    labeled_reviews = pos_count + neg_count

    pos_pct = round((pos_count / labeled_reviews * 100.0), 2) if labeled_reviews > 0 else 0.0
    neg_pct = round((neg_count / labeled_reviews * 100.0), 2) if labeled_reviews > 0 else 0.0

    distribution_df = pd.DataFrame(
        [
            {"sentiment": "Positive", "count": pos_count, "percentage": pos_pct},
            {"sentiment": "Negative", "count": neg_count, "percentage": neg_pct},
        ]
    )

    return {
        "total_reviews": total_reviews,
        "labeled_reviews": labeled_reviews,
        "positive_count": pos_count,
        "negative_count": neg_count,
        "positive_percentage": pos_pct,
        "negative_percentage": neg_pct,
        "distribution_df": distribution_df,
    }


def get_common_words(
    df: pd.DataFrame,
    sentiment: str,
    text_col: Optional[str] = "cleaned_review",
    sentiment_col: Optional[str] = "sentiment",
    top_n: int = 15,
    min_word_len: int = 3,
) -> pd.DataFrame:
    """Extract the most frequently occurring words for a given sentiment class.

    Args:
        df: Processed reviews or predictions DataFrame.
        sentiment: Target class (``"Positive"`` or ``"Negative"``).
        text_col: Column containing cleaned (or raw) review text.
        sentiment_col: Column containing sentiment labels.
        top_n: Maximum number of top words to return (default ``15``).
        min_word_len: Minimum token character length (default ``3``).

    Returns:
        DataFrame with columns ``["word", "count", "share_pct"]``.
    """
    if df is None or df.empty:
        return pd.DataFrame(columns=["word", "count", "share_pct"])

    s_col = _resolve_sentiment_column(df, sentiment_col)
    t_col = _resolve_text_column(df, text_col)

    target = sentiment.strip().title()
    mask = df[s_col].dropna().astype(str).str.strip().str.title() == target
    subset = df.loc[mask.reindex(df.index, fill_value=False)]
    if subset.empty:
        return pd.DataFrame(columns=["word", "count", "share_pct"])

    counter: Counter[str] = Counter()
    for raw_text in subset[t_col].dropna():
        cleaned = str(raw_text) if t_col == "cleaned_review" else clean_review_text(raw_text)
        tokens = [
            tok for tok in cleaned.split()
            if len(tok) >= min_word_len and tok not in _STOPWORDS and not tok.isdigit()
        ]
        counter.update(tokens)

    total_tokens = sum(counter.values())
    if total_tokens == 0:
        return pd.DataFrame(columns=["word", "count", "share_pct"])

    rows = [
        {
            "word": word,
            "count": int(cnt),
            "share_pct": round((cnt / total_tokens) * 100.0, 2),
        }
        for word, cnt in counter.most_common(top_n)
    ]
    return pd.DataFrame(rows)


def generate_business_insights(
    df: pd.DataFrame,
    text_col: Optional[str] = "cleaned_review",
    sentiment_col: Optional[str] = "sentiment",
    top_n: int = 15,
    save_report: bool = False,
    report_path: Union[str, Path] = DEFAULT_INSIGHTS_REPORT_PATH,
    verbose: bool = False,
) -> Dict[str, Any]:
    """Generate a complete, Streamlit-reusable dictionary of real dataset insights.

    Args:
        df: Processed reviews or model predictions DataFrame.
        text_col: Column containing review text.
        sentiment_col: Column containing ``Positive``/``Negative`` labels.
        top_n: Number of top positive and negative words to extract.
        save_report: When ``True``, saves JSON summary to ``report_path``.
        report_path: Destination JSON path (default ``outputs/reports/business_insights.json``).
        verbose: Print a readable summary to stdout.

    Returns:
        Dictionary containing all counts, percentages, distribution, top positive
        words, top negative words, and the explicit analytical limitation note.
    """
    dist = get_sentiment_distribution(df, sentiment_col=sentiment_col)
    pos_words_df = get_common_words(
        df,
        sentiment="Positive",
        text_col=text_col,
        sentiment_col=sentiment_col,
        top_n=top_n,
    )
    neg_words_df = get_common_words(
        df,
        sentiment="Negative",
        text_col=text_col,
        sentiment_col=sentiment_col,
        top_n=top_n,
    )

    insights: Dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "total_reviews": dist["total_reviews"],
        "labeled_reviews": dist["labeled_reviews"],
        "positive_count": dist["positive_count"],
        "negative_count": dist["negative_count"],
        "positive_percentage": dist["positive_percentage"],
        "negative_percentage": dist["negative_percentage"],
        "sentiment_distribution": dist["distribution_df"].to_dict(orient="records"),
        "most_common_positive_words": pos_words_df.to_dict(orient="records"),
        "most_common_negative_words": neg_words_df.to_dict(orient="records"),
        "limitations_note": INSIGHTS_LIMITATION_NOTE,
        "report_path": None,
    }

    if save_report:
        dest = Path(report_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        insights["report_path"] = str(dest)
        with open(dest, "w", encoding="utf-8") as f:
            json.dump(insights, f, indent=2)

    if verbose:
        print("=== ReviewSense AI — Business Insights ===")
        print(f"Total Reviews    : {insights['total_reviews']:,}")
        print(
            f"Positive Reviews : {insights['positive_count']:,} "
            f"({insights['positive_percentage']:.2f}%)"
        )
        print(
            f"Negative Reviews : {insights['negative_count']:,} "
            f"({insights['negative_percentage']:.2f}%)"
        )
        top_pos_str = ", ".join(w["word"] for w in insights["most_common_positive_words"][:8]) or "None"
        top_neg_str = ", ".join(w["word"] for w in insights["most_common_negative_words"][:8]) or "None"
        print(f"Top Positive Words: {top_pos_str}")
        print(f"Top Negative Words: {top_neg_str}")
        print(f"Note: {insights['limitations_note']}")

    return insights
