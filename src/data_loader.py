"""Data loading, inspection, validation, and summary utilities for ReviewSense AI.

This module reads raw Amazon product review CSV datasets from ``data/raw/``
without modifying original files, dynamically detects review text and
rating/sentiment columns, and supports large datasets via optional row limits,
column pruning, or chunked iteration.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import pandas as pd

# Default raw data directory relative to the project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw"

# Encodings attempted in order when reading CSV files
SUPPORTED_ENCODINGS: Tuple[str, ...] = ("utf-8", "utf-8-sig", "latin-1", "cp1252")

# Common column name patterns used purely as hints (never hardcoded requirements)
_TEXT_COL_HINTS: Tuple[str, ...] = (
    "review_text",
    "reviewtext",
    "reviews.text",
    "review_body",
    "verified_reviews",
    "text",
    "review",
    "content",
    "comment",
    "comments",
    "feedback",
    "summary",
    "body",
)

_LABEL_COL_HINTS: Tuple[str, ...] = (
    "sentiment",
    "label",
    "polarity",
    "target",
    "rating",
    "score",
    "overall",
    "reviews.rating",
    "star_rating",
    "stars",
)


def _discover_raw_csv(raw_dir: Path = DEFAULT_RAW_DIR) -> Path:
    """Locate the first CSV file inside ``data/raw/``.

    Args:
        raw_dir: Directory to search for raw CSV files.

    Returns:
        Path to the discovered CSV file.

    Raises:
        FileNotFoundError: If the directory does not exist or contains no CSV files.
    """
    if not raw_dir.exists():
        raise FileNotFoundError(
            f"Raw data directory not found: '{raw_dir}'. "
            "Create 'data/raw/' and place your Amazon product reviews CSV inside it."
        )

    csv_files = sorted(raw_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(
            f"No CSV files found inside '{raw_dir}'. "
            "Please place your Amazon product reviews CSV file in 'data/raw/'."
        )

    return csv_files[0]


def _match_column_by_hints(
    columns: Sequence[str],
    hints: Sequence[str],
) -> Optional[str]:
    """Match a column name case-insensitively using exact then substring hints."""
    lower_lookup = {col.strip().lower(): col for col in columns}
    for hint in hints:
        if hint in lower_lookup:
            return lower_lookup[hint]

    for col in columns:
        col_low = col.strip().lower()
        for hint in hints:
            if hint in col_low:
                return col

    return None


def _identify_columns(df: pd.DataFrame) -> Dict[str, Optional[str]]:
    """Dynamically identify review text and rating/sentiment columns in ``df``.

    Uses column name hints first, then falls back to inspecting actual column
    contents so datasets with non-standard headers are handled gracefully.
    """
    cols = list(df.columns)
    text_col = _match_column_by_hints(cols, _TEXT_COL_HINTS)
    label_col = _match_column_by_hints(cols, _LABEL_COL_HINTS)

    # Content-based fallback for review text: pick the string column with longest avg text
    if text_col is None:
        string_cols = [
            c for c in cols
            if pd.api.types.is_string_dtype(df[c]) or df[c].dtype == "object"
        ]
        best_col: Optional[str] = None
        best_avg_len = 0.0
        for col in string_cols:
            if col == label_col:
                continue
            sample_series = df[col].dropna().astype(str).str.strip()
            if sample_series.empty:
                continue
            avg_len = float(sample_series.head(500).str.len().mean())
            if avg_len >= 20.0 and avg_len > best_avg_len:
                best_avg_len = avg_len
                best_col = col
        text_col = best_col

    # Content-based fallback for label column: check for 1-5 numeric ratings or Pos/Neg labels
    if label_col is None:
        for col in cols:
            if col == text_col:
                continue
            non_null = df[col].dropna().head(500)
            if non_null.empty:
                continue
            unique_str = {str(v).strip().lower() for v in non_null.unique()}
            if unique_str.issubset({"positive", "negative", "pos", "neg", "0", "1", "1.0", "0.0"}):
                if len(unique_str) >= 2:
                    label_col = col
                    break
            numeric = pd.to_numeric(non_null, errors="coerce").dropna()
            if len(numeric) == len(non_null) and numeric.between(1, 5).all():
                if numeric.nunique() <= 5 and numeric.nunique() >= 2:
                    label_col = col
                    break

    return {
        "text_col": text_col,
        "label_col": label_col,
    }


def load_reviews(
    file_path: Optional[Union[str, Path]] = None,
    raw_dir: Union[str, Path] = DEFAULT_RAW_DIR,
    encoding: Optional[str] = None,
    nrows: Optional[int] = None,
    usecols: Optional[Sequence[str]] = None,
    chunksize: Optional[int] = None,
    low_memory: bool = False,
) -> Union[pd.DataFrame, Iterator[pd.DataFrame]]:
    """Load an Amazon product review CSV dataset from ``data/raw/``.

    Attempts UTF-8 first and falls back to alternative encodings (``utf-8-sig``,
    ``latin-1``, ``cp1252``) if decoding fails. Never modifies the source file.

    Args:
        file_path: Explicit path to a CSV file (or filename inside ``raw_dir``).
            If ``None``, the first CSV found in ``raw_dir`` is loaded.
        raw_dir: Directory containing raw CSV datasets (default: ``data/raw/``).
        encoding: Optional explicit file encoding. When ``None``, common
            encodings are tried automatically.
        nrows: Optional maximum number of rows to read (useful for very large CSVs).
        usecols: Optional subset of column names to load to reduce memory usage.
        chunksize: Optional row chunk size; when provided, returns a Pandas
            TextFileReader iterator for streaming large datasets.
        low_memory: Passed to ``pandas.read_csv`` (default ``False`` for stable dtypes).

    Returns:
        A ``pandas.DataFrame`` (or an iterator of DataFrames if ``chunksize`` is set).

    Raises:
        FileNotFoundError: If the target CSV file or directory does not exist.
        ValueError: If the CSV file is empty or cannot be decoded/parsed.
    """
    raw_dir_path = Path(raw_dir)

    if file_path is None:
        target_path = _discover_raw_csv(raw_dir_path)
    else:
        candidate = Path(file_path)
        target_path = candidate if candidate.exists() else raw_dir_path / candidate
        if not target_path.exists():
            raise FileNotFoundError(
                f"Dataset file not found at '{target_path}'. "
                f"Verify the filename and ensure it is placed inside '{raw_dir_path}'."
            )

    if target_path.is_dir():
        target_path = _discover_raw_csv(target_path)

    encodings_to_try: Sequence[str] = (encoding,) if encoding else SUPPORTED_ENCODINGS
    last_error: Optional[Exception] = None

    for enc in encodings_to_try:
        try:
            data = pd.read_csv(
                target_path,
                encoding=enc,
                nrows=nrows,
                usecols=usecols,
                chunksize=chunksize,
                low_memory=low_memory,
            )
            if chunksize is None and isinstance(data, pd.DataFrame) and data.empty:
                raise ValueError(
                    f"The CSV file '{target_path.name}' loaded with 0 rows."
                )
            return data
        except UnicodeDecodeError as exc:
            last_error = exc
            continue
        except pd.errors.EmptyDataError as exc:
            raise ValueError(
                f"The CSV file '{target_path.name}' is empty or contains no parseable columns."
            ) from exc
        except pd.errors.ParserError as exc:
            raise ValueError(
                f"Failed to parse CSV file '{target_path.name}': {exc}"
            ) from exc

    raise ValueError(
        f"Could not decode '{target_path.name}' with encodings {list(encodings_to_try)}. "
        f"Last error: {last_error}"
    )


def validate_review_columns(
    df: pd.DataFrame,
    text_col: Optional[str] = None,
    label_col: Optional[str] = None,
    require_label: bool = True,
) -> Dict[str, Optional[str]]:
    """Validate that required review text and rating/sentiment columns exist.

    Args:
        df: Loaded reviews DataFrame.
        text_col: Optional explicit review text column name. Auto-detected if ``None``.
        label_col: Optional explicit rating/sentiment column name. Auto-detected if ``None``.
        require_label: Whether a rating or sentiment label column is required
            (set ``False`` for unlabeled inference-only CSVs).

    Returns:
        Dictionary with validated ``"text_col"`` and ``"label_col"`` keys.

    Raises:
        ValueError: If the DataFrame is empty or required columns are missing/invalid.
    """
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise ValueError("Cannot validate columns: the provided DataFrame is empty.")

    detected = _identify_columns(df)
    resolved_text = text_col if text_col is not None else detected["text_col"]
    resolved_label = label_col if label_col is not None else detected["label_col"]
    available = list(df.columns)

    if not resolved_text or resolved_text not in df.columns:
        raise ValueError(
            f"Could not identify a valid review text column. "
            f"Available columns: {available}. "
            "Pass 'text_col=<column_name>' explicitly if your dataset uses a custom header."
        )

    non_empty_text = df[resolved_text].dropna().astype(str).str.strip().ne("").sum()
    if int(non_empty_text) == 0:
        raise ValueError(
            f"Review text column '{resolved_text}' contains no non-empty text values."
        )

    if require_label:
        if not resolved_label or resolved_label not in df.columns:
            raise ValueError(
                f"Could not identify a valid rating or sentiment label column. "
                f"Available columns: {available}. "
                "Pass 'label_col=<column_name>' explicitly if your dataset uses a custom header."
            )
        if int(df[resolved_label].notna().sum()) == 0:
            raise ValueError(
                f"Label column '{resolved_label}' contains only missing values."
            )

    return {
        "text_col": resolved_text,
        "label_col": resolved_label,
    }


def get_dataset_summary(
    df: pd.DataFrame,
    text_col: Optional[str] = None,
    label_col: Optional[str] = None,
) -> Dict[str, Any]:
    """Compute a structured summary of dataset shape, quality, and label distribution.

    Args:
        df: Loaded reviews DataFrame.
        text_col: Optional review text column override.
        label_col: Optional rating/sentiment column override.

    Returns:
        Dictionary containing shape, columns, dtypes, missing value statistics,
        duplicate row count, memory usage in MB, detected columns, and label
        distribution (including binary Positive/Negative/Neutral counts if
        1–5 star ratings are detected).
    """
    detected = _identify_columns(df)
    resolved_text = text_col if text_col is not None else detected["text_col"]
    resolved_label = label_col if label_col is not None else detected["label_col"]

    missing_counts = {col: int(cnt) for col, cnt in df.isna().sum().items()}
    total_rows = int(len(df))
    missing_pct = {
        col: round((cnt / total_rows * 100.0), 2) if total_rows > 0 else 0.0
        for col, cnt in missing_counts.items()
    }

    label_distribution: Dict[str, int] = {}
    binary_breakdown: Optional[Dict[str, int]] = None

    if resolved_label and resolved_label in df.columns:
        vc = df[resolved_label].value_counts(dropna=False)
        label_distribution = {str(k): int(v) for k, v in vc.items()}

        numeric = pd.to_numeric(df[resolved_label], errors="coerce")
        if int(numeric.notna().sum()) > 0 and numeric.dropna().between(1, 5).all():
            binary_breakdown = {
                "positive_4_5": int(numeric.isin([4, 5]).sum()),
                "negative_1_2": int(numeric.isin([1, 2]).sum()),
                "neutral_3_excluded": int((numeric == 3).sum()),
            }

    memory_mb = round(float(df.memory_usage(deep=True).sum()) / (1024 * 1024), 2)

    return {
        "rows": total_rows,
        "columns_count": int(df.shape[1]),
        "shape": (total_rows, int(df.shape[1])),
        "columns": list(df.columns),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "missing_values": missing_counts,
        "missing_percentages": missing_pct,
        "duplicate_rows": int(df.duplicated().sum()),
        "memory_usage_mb": memory_mb,
        "detected_text_col": resolved_text,
        "detected_label_col": resolved_label,
        "label_distribution": label_distribution,
        "binary_rating_breakdown": binary_breakdown,
    }


def inspect_reviews(
    df: pd.DataFrame,
    sample_rows: int = 5,
    text_col: Optional[str] = None,
    label_col: Optional[str] = None,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Inspect a loaded reviews DataFrame and optionally print a readable report.

    Args:
        df: Loaded reviews DataFrame.
        sample_rows: Number of preview rows to display when ``verbose=True``.
        text_col: Optional review text column override.
        label_col: Optional rating/sentiment column override.
        verbose: When ``True``, prints shape, columns, missing values,
            duplicates, detected columns, and sample rows to stdout.

    Returns:
        The structured summary dictionary produced by ``get_dataset_summary()``.
    """
    summary = get_dataset_summary(df, text_col=text_col, label_col=label_col)

    if verbose:
        print(f"Dataset Shape      : {summary['rows']:,} rows x {summary['columns_count']} columns")
        print(f"Memory Usage       : {summary['memory_usage_mb']:.2f} MB")
        print(f"Duplicate Rows     : {summary['duplicate_rows']:,}")
        print(f"Detected Text Col  : {summary['detected_text_col']}")
        print(f"Detected Label Col : {summary['detected_label_col']}")
        print("\nColumns & Missing Values:")
        for col in summary["columns"]:
            miss = summary["missing_values"][col]
            pct = summary["missing_percentages"][col]
            dtype = summary["dtypes"][col]
            print(f"  - {col} ({dtype}): {miss:,} missing ({pct:.2f}%)")

        if summary["label_distribution"]:
            print("\nLabel / Rating Distribution:")
            for k, v in summary["label_distribution"].items():
                print(f"  - {k}: {v:,}")

        if summary["binary_rating_breakdown"]:
            b = summary["binary_rating_breakdown"]
            print(
                f"\nBinary Rating Mapping -> Positive (4-5): {b['positive_4_5']:,} | "
                f"Negative (1-2): {b['negative_1_2']:,} | Neutral (3, excluded): {b['neutral_3_excluded']:,}"
            )

        if sample_rows > 0:
            print(f"\nFirst {min(sample_rows, len(df))} Rows:")
            print(df.head(sample_rows).to_string())

    return summary
