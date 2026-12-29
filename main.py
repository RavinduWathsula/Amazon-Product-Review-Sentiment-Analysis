"""End-to-end Machine Learning pipeline runner for ReviewSense AI.

Connects all reusable modules inside ``src/`` to execute the complete Amazon
Product Review Sentiment Analysis workflow without duplicating module logic:

1. Load the real Amazon review dataset (``src.data_loader``)
2. Inspect the dataset (``src.data_loader``)
3. Clean review text & 4–5. Create binary sentiment labels / exclude neutral
   reviews (``src.text_preprocessing``)
6. Stratified 80/20 train/test split before vectorization (``src.model_training``)
7. Train TF-IDF + Logistic Regression pipeline on train split only
   (``src.model_training`` + ``src.feature_extraction``)
8. Evaluate on unseen test split & save reports/confusion matrix chart
   (``src.evaluation``)
9. Save trained pipeline to ``models/sentiment_pipeline.pkl`` (``src.model_training``)
10. Verify saved model inference on a real test sample (``src.prediction``)
11. Generate & save business insights (``src.insights``)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, Optional

from src.data_loader import inspect_reviews, load_reviews
from src.evaluation import DEFAULT_CHARTS_DIR, DEFAULT_REPORTS_DIR, evaluate_model
from src.feature_extraction import DEFAULT_MAX_FEATURES, get_feature_summary
from src.insights import DEFAULT_INSIGHTS_REPORT_PATH, generate_business_insights
from src.model_training import (
    DEFAULT_MODEL_PATH,
    save_model,
    split_dataset,
    train_model,
)
from src.prediction import predict_sentiment
from src.text_preprocessing import DEFAULT_PROCESSED_PATH, preprocess_reviews

TOTAL_STEPS = 11


def print_step(step_number: int, title: str) -> None:
    """Display a clear formatted step banner in the terminal."""
    print(f"\n{'=' * 68}")
    print(f"[Step {step_number:02d}/{TOTAL_STEPS}] {title}")
    print(f"{'=' * 68}")


def run_pipeline(
    file_path: Optional[str] = None,
    text_col: Optional[str] = None,
    label_col: Optional[str] = None,
    nrows: Optional[int] = None,
    max_features: int = DEFAULT_MAX_FEATURES,
    min_df: int = 2,
    processed_path: Path = DEFAULT_PROCESSED_PATH,
    model_path: Path = DEFAULT_MODEL_PATH,
    reports_dir: Path = DEFAULT_REPORTS_DIR,
    charts_dir: Path = DEFAULT_CHARTS_DIR,
    insights_path: Path = DEFAULT_INSIGHTS_REPORT_PATH,
) -> Dict[str, Any]:
    """Execute the complete ReviewSense AI ML pipeline end-to-end.

    Args:
        file_path: Optional explicit CSV path or filename inside ``data/raw/``.
        text_col: Optional review text column override (auto-detected if ``None``).
        label_col: Optional rating/sentiment column override (auto-detected if ``None``).
        nrows: Optional row limit for sampling very large CSVs.
        max_features: Maximum TF-IDF vocabulary size.
        min_df: Minimum document frequency for TF-IDF terms.
        processed_path: Output CSV path for cleaned reviews.
        model_path: Output path for the saved Scikit-learn pipeline.
        reports_dir: Directory for evaluation reports.
        charts_dir: Directory for generated charts.
        insights_path: Output JSON path for business insights.

    Returns:
        Dictionary containing summaries and artifact paths from every stage.
    """
    # Step 1: Load raw dataset
    print_step(1, "Loading Amazon Product Review Dataset")
    raw_df = load_reviews(file_path=file_path, nrows=nrows)
    print(f"Loaded raw dataset successfully: {len(raw_df):,} rows x {raw_df.shape[1]} columns.")

    # Step 2: Inspect dataset
    print_step(2, "Inspecting Raw Dataset")
    dataset_summary = inspect_reviews(
        raw_df,
        sample_rows=5,
        text_col=text_col,
        label_col=label_col,
        verbose=True,
    )

    # Steps 3, 4, 5: Clean review text, create/validate binary labels, exclude neutral reviews
    print_step(3, "Cleaning Review Text, Creating Binary Labels & Excluding Neutral Reviews")
    processed_df, cleaning_summary = preprocess_reviews(
        raw_df,
        text_col=text_col,
        label_col=label_col,
        output_path=processed_path,
        save=True,
    )
    print(f"Original rows              : {cleaning_summary['original_row_count']:,}")
    print(f"Missing reviews removed    : {cleaning_summary['missing_reviews_removed']:,}")
    print(f"Duplicate reviews removed  : {cleaning_summary['duplicate_reviews_removed']:,}")
    print(f"Neutral reviews excluded   : {cleaning_summary['neutral_reviews_excluded']:,}")
    print(f"Final processed rows       : {cleaning_summary['final_row_count']:,}")
    print(
        f"Class counts               : Positive={cleaning_summary['positive_count']:,}, "
        f"Negative={cleaning_summary['negative_count']:,}"
    )
    print(f"Saved processed dataset    : {cleaning_summary['output_path']}")

    # Step 6: Split training and testing data BEFORE fitting TF-IDF
    print_step(6, "Splitting Dataset (80% Train / 20% Test, Stratified)")
    X_train, X_test, y_train, y_test, split_summary = split_dataset(
        processed_df,
        text_col="cleaned_review",
        label_col="sentiment",
        test_size=0.2,
        random_state=42,
        verbose=True,
    )

    # Step 7: Train TF-IDF + Logistic Regression pipeline strictly on training data
    print_step(7, "Training TF-IDF + Logistic Regression Pipeline (Train Split Only)")
    pipeline, training_info = train_model(
        X_train,
        y_train,
        max_features=max_features,
        min_df=min_df,
        verbose=True,
    )
    tfidf_summary = get_feature_summary(pipeline.named_steps["tfidf"])
    print(
        f"TF-IDF Summary   : {tfidf_summary['vocabulary_size']:,} features | "
        f"ngram_range={tfidf_summary['ngram_range']}"
    )

    # Step 8: Save trained pipeline
    print_step(8, "Saving Trained Sentiment Pipeline")
    saved_model_path = save_model(pipeline, path=model_path, verbose=True)

    # Step 9: Evaluate model on unseen testing dataset & export reports/charts
    print_step(9, "Evaluating Model on Unseen Test Split & Saving Reports/Charts")
    evaluation_metrics = evaluate_model(
        pipeline,
        X_test,
        y_test,
        save_outputs=True,
        reports_dir=reports_dir,
        charts_dir=charts_dir,
        verbose=True,
    )

    # Enrich saved evaluation_metrics.json with real split, TF-IDF, and Logistic Regression metadata
    evaluation_metrics["total_samples"] = split_summary["total_samples"]
    evaluation_metrics["train_samples"] = split_summary["train_size"]
    evaluation_metrics["train_ratio"] = split_summary["train_ratio"]
    evaluation_metrics["test_ratio"] = split_summary["test_ratio"]
    evaluation_metrics["vocabulary_size"] = tfidf_summary["vocabulary_size"]
    evaluation_metrics["tfidf_info"] = {
        "vocabulary_size": tfidf_summary["vocabulary_size"],
        "ngram_range": list(tfidf_summary["ngram_range"]),
        "max_features": tfidf_summary["max_features"],
        "min_df": tfidf_summary["min_df"],
        "max_df": tfidf_summary["max_df"],
        "sublinear_tf": bool(pipeline.named_steps["tfidf"].sublinear_tf),
    }
    clf_step = pipeline.named_steps["classifier"]
    evaluation_metrics["logistic_regression_info"] = {
        "algorithm": training_info["algorithm"],
        "solver": getattr(clf_step, "solver", "lbfgs"),
        "max_iter": training_info["max_iter"],
        "C": float(getattr(clf_step, "C", 1.0)),
        "class_weight": training_info["class_weight"],
        "random_state": training_info["random_state"],
        "n_iter": training_info["n_iter"],
        "training_time_sec": training_info["training_time_sec"],
    }
    if evaluation_metrics.get("report_json_path"):
        import json
        with open(evaluation_metrics["report_json_path"], "w", encoding="utf-8") as f:
            json.dump(evaluation_metrics, f, indent=2)

    # Step 10: Verify saved pipeline inference via src.prediction
    print_step(10, "Verifying Real-Time Inference with Saved Pipeline")
    sample_review = str(processed_df.loc[X_test.index[0], "original_review"])
    sample_actual = str(y_test.iloc[0])
    sample_pred = predict_sentiment(sample_review, model_path=saved_model_path)
    print(f"Sample Review    : {sample_review[:110]}{'...' if len(sample_review) > 110 else ''}")
    print(f"Actual Sentiment : {sample_actual}")
    print(
        f"Predicted        : {sample_pred['sentiment']} "
        f"(confidence={sample_pred['confidence'] * 100:.2f}%)"
        if sample_pred["confidence"] is not None
        else f"Predicted        : {sample_pred['sentiment']}"
    )
    print(f"Confidence Note  : {sample_pred['confidence_note']}")

    # Step 11: Generate & save business insights
    print_step(11, "Generating & Saving Business Insights")
    insights = generate_business_insights(
        processed_df,
        text_col="cleaned_review",
        sentiment_col="sentiment",
        top_n=15,
        save_report=True,
        report_path=insights_path,
        verbose=True,
    )
    print(f"Saved Insights   : {insights['report_path']}")

    print(f"\n{'=' * 68}")
    print("ReviewSense AI ML Pipeline Completed Successfully!")
    print(f"{'=' * 68}")

    return {
        "dataset_summary": dataset_summary,
        "cleaning_summary": cleaning_summary,
        "split_summary": split_summary,
        "training_info": training_info,
        "tfidf_summary": tfidf_summary,
        "evaluation_metrics": evaluation_metrics,
        "sample_prediction": sample_pred,
        "insights": insights,
        "model_path": str(saved_model_path),
    }


def parse_args() -> argparse.Namespace:
    """Parse optional CLI arguments for running the ML pipeline."""
    parser = argparse.ArgumentParser(
        description="Run the ReviewSense AI Amazon Product Review Sentiment Analysis pipeline."
    )
    parser.add_argument(
        "--file",
        type=str,
        default=None,
        help="Optional CSV path or filename inside data/raw/ (auto-detected if omitted).",
    )
    parser.add_argument(
        "--text-col",
        type=str,
        default=None,
        help="Optional explicit review text column name.",
    )
    parser.add_argument(
        "--label-col",
        type=str,
        default=None,
        help="Optional explicit rating or sentiment label column name.",
    )
    parser.add_argument(
        "--nrows",
        type=int,
        default=None,
        help="Optional maximum number of rows to load from very large CSVs.",
    )
    parser.add_argument(
        "--max-features",
        type=int,
        default=DEFAULT_MAX_FEATURES,
        help=f"Maximum TF-IDF features (default: {DEFAULT_MAX_FEATURES}).",
    )
    return parser.parse_args()


def main() -> int:
    """CLI entrypoint with clear, user-friendly error handling."""
    args = parse_args()
    try:
        run_pipeline(
            file_path=args.file,
            text_col=args.text_col,
            label_col=args.label_col,
            nrows=args.nrows,
            max_features=args.max_features,
        )
        return 0
    except FileNotFoundError as exc:
        print(f"\n[File Error] {exc}", file=sys.stderr)
        return 1
    except (KeyError, ValueError) as exc:
        print(f"\n[Data Validation Error] {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"\n[Unexpected Pipeline Error] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
