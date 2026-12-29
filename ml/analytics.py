"""Real-dataset analytics utilities for ReviewSense AI."""

from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from ml.preprocessing import STOPWORDS, prepare_dataframe

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"


def discover_dataset_files(data_dir: Path = DATA_DIR) -> List[Path]:
    """Find CSV dataset files, prioritizing data/processed/cleaned_reviews.csv."""
    files: List[Path] = []
    processed_csv = Path(data_dir) / "processed" / "cleaned_reviews.csv"
    if processed_csv.exists():
        files.append(processed_csv)
    for folder in (Path(data_dir) / "processed", Path(data_dir), PROJECT_ROOT):
        if folder.exists():
            for csv_file in sorted(folder.glob("*.csv")):
                if csv_file not in files:
                    files.append(csv_file)
    return files


def load_project_dataset(
    file_path: Optional[Path] = None,
    max_rows: Optional[int] = None,
) -> Tuple[Optional[pd.DataFrame], Dict[str, Optional[str]], Optional[Path], Optional[str]]:
    """Load and standardize the project CSV dataset if available."""
    target = file_path
    if target is None:
        discovered = discover_dataset_files()
        if not discovered:
            return None, {}, None, None
        target = discovered[0]

    try:
        raw_df = pd.read_csv(target, nrows=max_rows, low_memory=False)
        prepared, schema = prepare_dataframe(raw_df)
        return prepared, schema, target, None
    except Exception as exc:
        return None, {}, target, f"Could not load dataset '{target.name}': {exc}"


def compute_dataset_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute real KPI summary metrics from a prepared reviews dataframe."""
    total = int(len(df))
    labeled = df[df["sentiment"].isin(["Positive", "Negative"])]
    pos_count = int((labeled["sentiment"] == "Positive").sum())
    neg_count = int((labeled["sentiment"] == "Negative").sum())
    labeled_total = pos_count + neg_count

    pos_pct = (pos_count / labeled_total * 100.0) if labeled_total > 0 else 0.0
    neg_pct = (neg_count / labeled_total * 100.0) if labeled_total > 0 else 0.0

    avg_words = float(df["word_count"].mean()) if total > 0 else 0.0
    avg_chars = float(df["char_count"].mean()) if total > 0 else 0.0
    unique_products = (
        int(df["product_name"].dropna().nunique())
        if "product_name" in df.columns and df["product_name"].notna().any()
        else 0
    )

    return {
        "total_reviews": total,
        "labeled_reviews": labeled_total,
        "positive_reviews": pos_count,
        "negative_reviews": neg_count,
        "positive_pct": pos_pct,
        "negative_pct": neg_pct,
        "avg_word_count": avg_words,
        "avg_char_count": avg_chars,
        "unique_products": unique_products,
    }


def compute_sentiment_trend(df: pd.DataFrame) -> Tuple[pd.DataFrame, str]:
    """Compute sentiment trend by calendar period if dates exist, else by sequence batches."""
    labeled = df[df["sentiment"].isin(["Positive", "Negative"])].copy()
    if labeled.empty:
        return pd.DataFrame(), "none"

    valid_dates = labeled["review_date"].notna().sum() if "review_date" in labeled.columns else 0
    if valid_dates >= 5:
        dated = labeled.dropna(subset=["review_date"]).copy()
        dated["period"] = dated["review_date"].dt.to_period("M").astype(str)
        grouped = (
            dated.groupby(["period", "sentiment"]).size().unstack(fill_value=0).reset_index()
        )
        for col in ("Positive", "Negative"):
            if col not in grouped.columns:
                grouped[col] = 0
        grouped = grouped.sort_values("period")
        return grouped, "date"

    # Fallback: split dataset order into sequential buckets
    n_bins = min(10, max(2, len(labeled) // 5))
    labeled = labeled.reset_index(drop=True)
    labeled["bucket"] = pd.cut(labeled.index, bins=n_bins, labels=[f"Batch {i+1}" for i in range(n_bins)])
    grouped = (
        labeled.groupby(["bucket", "sentiment"], observed=False)
        .size()
        .unstack(fill_value=0)
        .reset_index()
        .rename(columns={"bucket": "period"})
    )
    for col in ("Positive", "Negative"):
        if col not in grouped.columns:
            grouped[col] = 0
    return grouped, "batch"


def compute_product_sentiment(df: pd.DataFrame, top_n: int = 8) -> pd.DataFrame:
    """Aggregate Positive vs Negative counts by product if product metadata exists."""
    if "product_name" not in df.columns or not df["product_name"].notna().any():
        return pd.DataFrame()

    labeled = df[
        df["sentiment"].isin(["Positive", "Negative"]) & df["product_name"].notna()
    ].copy()
    if labeled.empty:
        return pd.DataFrame()

    top_products = labeled["product_name"].value_counts().head(top_n).index
    filtered = labeled[labeled["product_name"].isin(top_products)]
    grouped = (
        filtered.groupby(["product_name", "sentiment"])
        .size()
        .unstack(fill_value=0)
        .reset_index()
    )
    for col in ("Positive", "Negative"):
        if col not in grouped.columns:
            grouped[col] = 0
    grouped["Total"] = grouped["Positive"] + grouped["Negative"]
    return grouped.sort_values("Total", ascending=True)


def compute_top_words(df: pd.DataFrame, sentiment: str, top_n: int = 12) -> pd.DataFrame:
    """Return top frequent sentiment-specific words from cleaned reviews."""
    subset = df[df["sentiment"] == sentiment]
    if subset.empty:
        return pd.DataFrame(columns=["word", "count"])

    counter: Counter[str] = Counter()
    for text in subset["clean_text"].dropna():
        tokens = [
            tok for tok in str(text).split()
            if len(tok) >= 3 and tok not in STOPWORDS and not tok.isdigit()
        ]
        counter.update(tokens)

    most_common = counter.most_common(top_n)
    return pd.DataFrame(most_common, columns=["word", "count"])


def compute_review_length_patterns(df: pd.DataFrame) -> pd.DataFrame:
    """Compare review length statistics across sentiments."""
    labeled = df[df["sentiment"].isin(["Positive", "Negative"])]
    if labeled.empty:
        return pd.DataFrame()

    stats = (
        labeled.groupby("sentiment")
        .agg(
            review_count=("word_count", "count"),
            avg_words=("word_count", "mean"),
            median_words=("word_count", "median"),
            avg_chars=("char_count", "mean"),
        )
        .reset_index()
    )
    return stats
