"""Model evaluation, reporting, and confusion matrix visualization for ReviewSense AI.

Evaluates a trained Scikit-learn sentiment classification pipeline strictly on
the unseen testing split, computes real Scikit-learn metrics, exports structured
reports to ``outputs/reports/``, and saves a confusion matrix chart to
``outputs/charts/``. Never invents or hardcodes performance values.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline

# Use non-interactive backend so chart generation works safely in CLI and Streamlit
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"
DEFAULT_CHARTS_DIR = PROJECT_ROOT / "outputs" / "charts"
DEFAULT_METRICS_JSON_PATH = DEFAULT_REPORTS_DIR / "evaluation_metrics.json"
DEFAULT_REPORT_TXT_PATH = DEFAULT_REPORTS_DIR / "classification_report.txt"
DEFAULT_CM_CHART_PATH = DEFAULT_CHARTS_DIR / "confusion_matrix.png"

DEFAULT_LABELS: Tuple[str, str] = ("Negative", "Positive")


def _validate_evaluation_inputs(
    y_true: Iterable[Any],
    y_pred: Iterable[Any],
    expected_labels: Sequence[str],
) -> Tuple[List[str], List[str], List[str]]:
    """Validate ground-truth and predicted labels and report class-coverage warnings."""
    true_list = [None if pd.isna(v) else str(v).strip() for v in y_true]
    pred_list = [None if pd.isna(v) else str(v).strip() for v in y_pred]

    if len(true_list) == 0 or len(pred_list) == 0:
        raise ValueError("Evaluation inputs (y_test and predictions) cannot be empty.")
    if len(true_list) != len(pred_list):
        raise ValueError(
            f"Length mismatch: y_test has {len(true_list)} samples, "
            f"but model produced {len(pred_list)} predictions."
        )
    if any(v is None or v == "" for v in true_list):
        raise ValueError("y_test contains missing or blank labels.")
    if any(v is None or v == "" for v in pred_list):
        raise ValueError("Model predictions contain missing or blank values.")

    expected_set = set(expected_labels)
    invalid_preds = sorted(set(pred_list) - expected_set)
    if invalid_preds:
        raise ValueError(
            f"Model produced unexpected prediction label(s): {invalid_preds}. "
            f"Expected subset of {list(expected_labels)}."
        )

    warnings: List[str] = []
    missing_true = [lbl for lbl in expected_labels if lbl not in set(true_list)]
    missing_pred = [lbl for lbl in expected_labels if lbl not in set(pred_list)]
    if missing_true:
        warnings.append(
            f"Class(es) {missing_true} are absent from y_test; metrics for missing classes default to 0.0."
        )
    if missing_pred:
        warnings.append(
            f"Model did not predict class(es) {missing_pred} on the test set; precision/F1 set to 0.0."
        )

    return true_list, pred_list, warnings


def plot_confusion_matrix(
    cm: Union[np.ndarray, Sequence[Sequence[int]]],
    labels: Sequence[str] = DEFAULT_LABELS,
    output_path: Union[str, Path] = DEFAULT_CM_CHART_PATH,
    title: str = "ReviewSense AI — Confusion Matrix (Test Set)",
) -> Path:
    """Generate and save a clean dark-themed Matplotlib confusion matrix PNG.

    Args:
        cm: 2D confusion matrix array.
        labels: Ordered class names matching matrix rows/columns.
        output_path: Destination image path (default ``outputs/charts/confusion_matrix.png``).
        title: Chart title.

    Returns:
        Path to the saved PNG image.
    """
    matrix = np.asarray(cm, dtype=int)
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6.4, 5.2), dpi=160)
    fig.patch.set_facecolor("#0B1020")
    ax.set_facecolor("#11182B")

    im = ax.imshow(matrix, interpolation="nearest", cmap="Purples")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.yaxis.set_tick_params(color="#94A3B8", labelcolor="#CBD5E1")

    tick_marks = np.arange(len(labels))
    ax.set_xticks(tick_marks)
    ax.set_yticks(tick_marks)
    ax.set_xticklabels([f"Pred: {l}" for l in labels], color="#F8FAFC", fontsize=10, fontweight="bold")
    ax.set_yticklabels([f"Actual: {l}" for l in labels], color="#F8FAFC", fontsize=10, fontweight="bold")
    ax.set_xlabel("Predicted Sentiment", color="#94A3B8", fontsize=10, labelpad=10)
    ax.set_ylabel("Actual Sentiment", color="#94A3B8", fontsize=10, labelpad=10)
    ax.set_title(title, color="#F8FAFC", fontsize=12, fontweight="bold", pad=14)

    for spine in ax.spines.values():
        spine.set_edgecolor("#334155")

    threshold = matrix.max() / 2.0 if matrix.size > 0 else 0
    total = int(matrix.sum())
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            count = int(matrix[i, j])
            pct = (count / total * 100.0) if total > 0 else 0.0
            text_color = "#FFFFFF" if count > threshold else "#0F172A"
            ax.text(
                j,
                i,
                f"{count:,}\n({pct:.1f}%)",
                ha="center",
                va="center",
                color=text_color,
                fontsize=12,
                fontweight="bold",
            )

    plt.tight_layout()
    fig.savefig(dest, facecolor=fig.get_facecolor(), bbox_inches="tight")
    plt.close(fig)
    return dest


def save_evaluation_report(
    metrics: Dict[str, Any],
    classification_report_text: str,
    reports_dir: Union[str, Path] = DEFAULT_REPORTS_DIR,
) -> Tuple[Path, Path]:
    """Save structured JSON metrics and formatted classification report text.

    Args:
        metrics: Dictionary of real evaluation metrics.
        classification_report_text: Human-readable Scikit-learn classification report.
        reports_dir: Target directory (default ``outputs/reports/``).

    Returns:
        Tuple of ``(json_path, txt_path)``.
    """
    out_dir = Path(reports_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / DEFAULT_METRICS_JSON_PATH.name
    txt_path = out_dir / DEFAULT_REPORT_TXT_PATH.name

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    lines = [
        "ReviewSense AI — Model Evaluation Report (Unseen Test Set)",
        "=" * 60,
        f"Evaluated At : {metrics.get('evaluated_at', 'N/A')}",
        f"Model        : {metrics.get('model_name', 'Unknown')}",
        f"Test Samples : {metrics.get('test_samples', 0):,}",
        "-" * 60,
        f"Accuracy     : {metrics['accuracy'] * 100:.2f}% ({metrics['accuracy']:.4f})",
        f"Precision    : {metrics['precision'] * 100:.2f}% ({metrics['precision']:.4f})",
        f"Recall       : {metrics['recall'] * 100:.2f}% ({metrics['recall']:.4f})",
        f"F1-Score     : {metrics['f1_score'] * 100:.2f}% ({metrics['f1_score']:.4f})",
        "-" * 60,
        "Confusion Matrix (rows=Actual, cols=Predicted):",
        f"Labels: {metrics['labels']}",
        str(np.array(metrics["confusion_matrix"])),
        "-" * 60,
        "Classification Report:",
        classification_report_text,
    ]
    if metrics.get("warnings"):
        lines.append("-" * 60)
        lines.append("Warnings:")
        for w in metrics["warnings"]:
            lines.append(f"  - {w}")

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    return json_path, txt_path


def load_evaluation_report(
    path: Union[str, Path] = DEFAULT_METRICS_JSON_PATH,
) -> Optional[Dict[str, Any]]:
    """Load saved evaluation metrics JSON for dashboard reuse (returns ``None`` if absent)."""
    src = Path(path)
    if not src.exists():
        return None
    with open(src, "r", encoding="utf-8") as f:
        return json.load(f)


def evaluate_model(
    pipeline: Pipeline,
    X_test: Iterable[Any],
    y_test: Iterable[Any],
    labels: Sequence[str] = DEFAULT_LABELS,
    pos_label: str = "Positive",
    save_outputs: bool = True,
    reports_dir: Union[str, Path] = DEFAULT_REPORTS_DIR,
    charts_dir: Union[str, Path] = DEFAULT_CHARTS_DIR,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Evaluate a trained sentiment pipeline on unseen test data.

    Args:
        pipeline: Fitted Scikit-learn sentiment pipeline (or estimator with ``predict``).
        X_test: Unseen test review texts.
        y_test: Ground-truth binary sentiment labels for ``X_test``.
        labels: Ordered binary class labels (default ``("Negative", "Positive")``).
        pos_label: Positive class label used for binary precision/recall/F1.
        save_outputs: When ``True``, saves JSON/TXT reports to ``reports_dir``
            and confusion matrix PNG to ``charts_dir``.
        reports_dir: Directory for evaluation reports (default ``outputs/reports/``).
        charts_dir: Directory for evaluation charts (default ``outputs/charts/``).
        verbose: Print formatted metrics and classification report to stdout.

    Returns:
        Structured dictionary of real evaluation metrics reusable by the dashboard.
    """
    if not hasattr(pipeline, "predict"):
        raise TypeError("Provided model/pipeline does not implement a predict() method.")

    x_test_series = pd.Series(list(X_test)).fillna("").astype(str)
    if x_test_series.empty:
        raise ValueError("X_test is empty; cannot evaluate model.")

    raw_predictions = pipeline.predict(x_test_series)
    y_true_clean, y_pred_clean, warnings = _validate_evaluation_inputs(
        y_true=y_test,
        y_pred=raw_predictions,
        expected_labels=labels,
    )

    acc = float(accuracy_score(y_true_clean, y_pred_clean))
    prec = float(precision_score(y_true_clean, y_pred_clean, pos_label=pos_label, zero_division=0))
    rec = float(recall_score(y_true_clean, y_pred_clean, pos_label=pos_label, zero_division=0))
    f1 = float(f1_score(y_true_clean, y_pred_clean, pos_label=pos_label, zero_division=0))

    cm = confusion_matrix(y_true_clean, y_pred_clean, labels=list(labels))
    report_dict = classification_report(
        y_true_clean,
        y_pred_clean,
        labels=list(labels),
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_true_clean,
        y_pred_clean,
        labels=list(labels),
        zero_division=0,
    )

    model_name = (
        type(pipeline.steps[-1][1]).__name__
        if hasattr(pipeline, "steps") and pipeline.steps
        else type(pipeline).__name__
    )

    metrics: Dict[str, Any] = {
        "model_name": model_name,
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "test_samples": int(len(y_true_clean)),
        "labels": list(labels),
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1_score": f1,
        "confusion_matrix": cm.tolist(),
        "classification_report": report_dict,
        "warnings": warnings,
        "report_json_path": None,
        "report_txt_path": None,
        "confusion_matrix_chart_path": None,
    }

    if save_outputs:
        chart_path = plot_confusion_matrix(
            cm=cm,
            labels=labels,
            output_path=Path(charts_dir) / DEFAULT_CM_CHART_PATH.name,
        )
        metrics["confusion_matrix_chart_path"] = str(chart_path)
        json_path, txt_path = save_evaluation_report(
            metrics=metrics,
            classification_report_text=report_text,
            reports_dir=reports_dir,
        )
        metrics["report_json_path"] = str(json_path)
        metrics["report_txt_path"] = str(txt_path)
        # Update JSON with its own saved path fields
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)

    if verbose:
        print("=== Model Evaluation Results (Unseen Test Set) ===")
        print(f"Model        : {model_name}")
        print(f"Test Samples : {metrics['test_samples']:,}")
        print(f"Accuracy     : {acc * 100:.2f}%")
        print(f"Precision    : {prec * 100:.2f}%")
        print(f"Recall       : {rec * 100:.2f}%")
        print(f"F1-Score     : {f1 * 100:.2f}%")
        print(f"\nConfusion Matrix ({list(labels)}):\n{cm}")
        print(f"\nClassification Report:\n{report_text}")
        for w in warnings:
            print(f"[Warning] {w}")
        if save_outputs:
            print(f"Saved JSON report : {metrics['report_json_path']}")
            print(f"Saved TXT report  : {metrics['report_txt_path']}")
            print(f"Saved CM chart    : {metrics['confusion_matrix_chart_path']}")

    return metrics
