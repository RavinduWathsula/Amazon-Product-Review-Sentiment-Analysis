"""Model Performance dashboard — real Scikit-learn evaluation metrics & model specs."""

from __future__ import annotations

import html
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ml.analytics import DATA_DIR
from ml.model_manager import ModelManager
from ml.preprocessing import detect_columns
from ml.trainer import train_and_evaluate_model
from ui.components import (
    render_empty_state,
    render_kpi_card,
    render_page_header,
    render_section_heading,
)
from ui.styles import apply_plotly_theme, get_theme_tokens


def _extract_tfidf_details(model_manager: ModelManager, metrics: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Read real TF-IDF configuration from saved metrics or the live fitted vectorizer."""
    if metrics and isinstance(metrics.get("tfidf_info"), dict):
        return metrics["tfidf_info"]
    vec = model_manager.active_vectorizer
    if vec is None:
        return {}
    return {
        "vocabulary_size": len(getattr(vec, "vocabulary_", {}) or {}),
        "ngram_range": list(getattr(vec, "ngram_range", (1, 1))),
        "max_features": getattr(vec, "max_features", None),
        "min_df": getattr(vec, "min_df", None),
        "max_df": getattr(vec, "max_df", None),
        "sublinear_tf": getattr(vec, "sublinear_tf", False),
    }


def _extract_classifier_details(model_manager: ModelManager, metrics: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Read real Logistic Regression / classifier specs from saved metrics or live estimator."""
    if metrics and isinstance(metrics.get("logistic_regression_info"), dict):
        return metrics["logistic_regression_info"]
    est = model_manager.estimator
    if est is None:
        return {}
    n_iter_val = getattr(est, "n_iter_", None)
    return {
        "algorithm": type(est).__name__,
        "solver": getattr(est, "solver", "N/A"),
        "max_iter": getattr(est, "max_iter", "N/A"),
        "C": getattr(est, "C", "N/A"),
        "class_weight": getattr(est, "class_weight", None),
        "random_state": getattr(est, "random_state", "N/A"),
        "n_iter": [int(x) for x in n_iter_val] if n_iter_val is not None else "N/A",
    }


def render_model_performance_page(
    model_manager: ModelManager,
    df: Optional[pd.DataFrame],
    on_model_updated: Callable[[], None],
    on_record_activity: Callable[[Dict[str, Any]], None],
    theme_mode: str = "dark",
) -> None:
    """Render actual ML evaluation metrics, confusion matrix, report, and model specs."""
    t = get_theme_tokens(theme_mode)

    render_page_header(
        title="Model Performance",
        subtitle="Real Scikit-learn evaluation metrics, confusion matrix, TF-IDF & Logistic Regression details.",
        breadcrumb=["ReviewSense AI", "Model Performance"],
    )

    metrics = model_manager.metrics

    if not model_manager.is_ready and not metrics:
        render_empty_state(
            title="Model Not Trained Yet",
            description=(
                "No trained sentiment pipeline or evaluation report was found. Place your Amazon "
                "product reviews CSV into data/raw/ and run python main.py to train the TF-IDF + "
                "Logistic Regression model and generate real evaluation metrics — or train directly below."
            ),
            icon_name="gauge",
            hint="Run python main.py to generate models/sentiment_pipeline.pkl and outputs/reports/evaluation_metrics.json",
        )
    elif metrics:
        # 1. KPI Cards: Accuracy, Precision, Recall, F1-score
        k1, k2, k3, k4 = st.columns(4, gap="medium")
        with k1:
            render_kpi_card(
                "Accuracy",
                f"{metrics['accuracy'] * 100:.2f}%",
                f"Evaluated on {metrics.get('test_samples', 0):,} test reviews",
                "target",
                t["accent_primary"],
            )
        with k2:
            render_kpi_card(
                "Precision",
                f"{metrics['precision'] * 100:.2f}%",
                "Accuracy of Positive predictions",
                "check_circle",
                t["positive"],
            )
        with k3:
            render_kpi_card(
                "Recall",
                f"{metrics['recall'] * 100:.2f}%",
                "Coverage of actual Positive reviews",
                "activity",
                t["accent_cyan"],
            )
        with k4:
            render_kpi_card(
                "F1-Score",
                f"{metrics['f1_score'] * 100:.2f}%",
                "Harmonic mean of Precision & Recall",
                "gauge",
                t["accent_secondary"],
            )

        st.markdown('<div style="height:1rem;"></div>', unsafe_allow_html=True)

        # 2. Confusion Matrix & Classification Report
        c_cm, c_rep = st.columns([1, 1.3], gap="medium")

        with c_cm:
            render_section_heading(
                "Confusion Matrix",
                "Actual vs. predicted sentiment counts on unseen test split",
                "gauge",
            )
            cm = np.array(metrics.get("confusion_matrix", [[0, 0], [0, 0]]))
            labels = metrics.get("labels", ["Negative", "Positive"])

            fig_cm = go.Figure(
                data=go.Heatmap(
                    z=cm,
                    x=[f"Pred: {l}" for l in labels],
                    y=[f"Actual: {l}" for l in labels],
                    colorscale=[
                        [0.0, "#11182B" if theme_mode == "dark" else "#E2E8F0"],
                        [0.5, "#6366F1"],
                        [1.0, "#22D3EE"],
                    ],
                    text=cm,
                    texttemplate="<b>%{text:,}</b>",
                    textfont=dict(size=16),
                    hovertemplate="%{y}<br>%{x}<br>Count: %{z:,}<extra></extra>",
                    showscale=False,
                )
            )
            fig_cm.update_yaxes(autorange="reversed")
            apply_plotly_theme(fig_cm, theme_mode, height=320)
            st.plotly_chart(fig_cm, use_container_width=True, config={"displayModeBar": False})

        with c_rep:
            render_section_heading(
                "Classification Report",
                "Per-class precision, recall, F1-score, and test support",
                "cpu",
            )
            report_dict = metrics.get("classification_report", {})
            rows = []
            for label_key, values in report_dict.items():
                if isinstance(values, dict):
                    rows.append(
                        {
                            "Class / Average": str(label_key).title(),
                            "Precision": f"{values.get('precision', 0.0):.4f}",
                            "Recall": f"{values.get('recall', 0.0):.4f}",
                            "F1-Score": f"{values.get('f1-score', 0.0):.4f}",
                            "Support": int(values.get("support", 0)),
                        }
                    )
            if rows:
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

        # 3. Model Info, Dataset Split, TF-IDF Info, and Logistic Regression Info
        st.markdown('<div style="height:0.9rem;"></div>', unsafe_allow_html=True)
        render_section_heading(
            "Pipeline Architecture & Dataset Split",
            "Verified configuration from your trained Scikit-learn pipeline",
            "cpu",
        )

        tfidf_info = _extract_tfidf_details(model_manager, metrics)
        clf_info = _extract_classifier_details(model_manager, metrics)

        m1, m2, m3 = st.columns(3, gap="medium")

        with m1:
            artifact_name = model_manager.model_path.name if model_manager.model_path else "sentiment_pipeline.pkl"
            train_n = metrics.get("train_samples")
            test_n = metrics.get("test_samples")
            total_n = metrics.get("total_samples") or (
                (train_n + test_n) if (train_n is not None and test_n is not None) else None
            )
            eval_time = str(metrics.get("evaluated_at") or metrics.get("trained_at") or "N/A")[:19].replace("T", " ")
            st.markdown(
                f"""
                <div class="rs-card" style="font-size:0.84rem;color:var(--rs-text-sec);line-height:1.78;height:100%;">
                    <div style="font-weight:700;color:var(--rs-text);margin-bottom:0.45rem;">Model &amp; Split Info</div>
                    <div><strong>Artifact:</strong> <code>{html.escape(artifact_name)}</code></div>
                    <div><strong>Total Samples:</strong> {f"{total_n:,}" if total_n is not None else "N/A"}</div>
                    <div><strong>Training Set:</strong> {f"{train_n:,}" if train_n is not None else "N/A"} (80%)</div>
                    <div><strong>Testing Set:</strong> {f"{test_n:,}" if test_n is not None else "N/A"} (20%)</div>
                    <div><strong>Evaluated:</strong> {html.escape(eval_time)} UTC</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with m2:
            vocab_sz = tfidf_info.get("vocabulary_size") or metrics.get("vocabulary_size")
            ngram = tfidf_info.get("ngram_range", "N/A")
            max_feat = tfidf_info.get("max_features", "N/A")
            min_df = tfidf_info.get("min_df", "N/A")
            sublinear = tfidf_info.get("sublinear_tf", "N/A")
            st.markdown(
                f"""
                <div class="rs-card" style="font-size:0.84rem;color:var(--rs-text-sec);line-height:1.78;height:100%;">
                    <div style="font-weight:700;color:var(--rs-text);margin-bottom:0.45rem;">TF-IDF Vectorizer</div>
                    <div><strong>Vocabulary Size:</strong> {f"{int(vocab_sz):,}" if vocab_sz else "N/A"}</div>
                    <div><strong>N-gram Range:</strong> <code>{html.escape(str(tuple(ngram) if isinstance(ngram, list) else ngram))}</code></div>
                    <div><strong>Max Features:</strong> {f"{int(max_feat):,}" if isinstance(max_feat, (int, float)) else html.escape(str(max_feat))}</div>
                    <div><strong>Min Doc Freq:</strong> {html.escape(str(min_df))}</div>
                    <div><strong>Sublinear TF:</strong> {html.escape(str(sublinear))}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with m3:
            st.markdown(
                f"""
                <div class="rs-card" style="font-size:0.84rem;color:var(--rs-text-sec);line-height:1.78;height:100%;">
                    <div style="font-weight:700;color:var(--rs-text);margin-bottom:0.45rem;">Logistic Regression</div>
                    <div><strong>Estimator:</strong> {html.escape(str(clf_info.get('algorithm', model_manager.model_name)))}</div>
                    <div><strong>Solver:</strong> <code>{html.escape(str(clf_info.get('solver', 'lbfgs')))}</code></div>
                    <div><strong>Max Iterations:</strong> {html.escape(str(clf_info.get('max_iter', 'N/A')))}</div>
                    <div><strong>Class Weight:</strong> <code>{html.escape(str(clf_info.get('class_weight', 'None')))}</code></div>
                    <div><strong>Random State:</strong> {html.escape(str(clf_info.get('random_state', 'N/A')))}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        render_empty_state(
            title="Model Loaded — Evaluation Report Not Found",
            description=(
                f"A trained model ({model_manager.model_name}) is loaded, but no evaluation report "
                "(outputs/reports/evaluation_metrics.json) was found yet. Run python main.py to "
                "generate real test-set metrics."
            ),
            icon_name="gauge",
        )

    # 4. Beginner-Friendly Metric Explanations
    st.markdown('<div style="height:0.9rem;"></div>', unsafe_allow_html=True)
    with st.expander("How to Read These Metrics (Beginner Guide)", expanded=False):
        st.markdown(
            """
            - **Accuracy**: Overall percentage of unseen test reviews predicted correctly. On imbalanced datasets, always read Accuracy alongside Precision, Recall, and F1-Score.
            - **Precision**: Out of all reviews the model predicted as *Positive*, how many were actually *Positive*. High precision means fewer false alarms.
            - **Recall**: Out of all truly *Positive* reviews in the test set, how many the model successfully caught. High recall means fewer missed positive reviews.
            - **F1-Score**: The balanced combination (harmonic mean) of Precision and Recall — useful when Positive and Negative review counts are uneven.
            - **Confusion Matrix**: A 2×2 grid comparing actual labels (rows) against predicted labels (columns). Diagonal cells are correct predictions; off-diagonal cells show errors.
            """
        )

    # 5. Optional In-App Model Training Studio
    st.markdown('<div style="height:0.9rem;"></div>', unsafe_allow_html=True)
    render_section_heading(
        "Train & Evaluate Scikit-learn Model",
        "Train a reusable TF-IDF + Logistic Regression pipeline on your real Amazon reviews CSV.",
        "cpu",
    )

    source_mode = st.radio(
        "Training dataset source",
        options=["Upload a CSV dataset", "Use loaded project dataset (data/)"],
        index=1 if (df is not None and not df.empty) else 0,
        horizontal=True,
    )

    train_df: Optional[pd.DataFrame] = None
    save_dataset_copy = False
    uploaded_name = None

    if source_mode == "Upload a CSV dataset":
        up_file = st.file_uploader(
            "Upload labeled Amazon reviews CSV (with sentiment or 1–5 star rating column)",
            type=["csv"],
            key="train_csv_uploader",
        )
        if up_file is not None:
            try:
                train_df = pd.read_csv(up_file, low_memory=False)
                uploaded_name = up_file.name
                save_dataset_copy = st.checkbox(
                    "Also save this CSV into data/ so Overview, Explorer, and Business Insights populate automatically",
                    value=True,
                )
            except Exception as exc:
                st.error(f"Could not read CSV: {exc}")
    else:
        if df is not None and not df.empty:
            train_df = df
        else:
            st.info("No CSV file was found in data/ yet. Switch to 'Upload a CSV dataset' or run python main.py.")

    if train_df is not None and not train_df.empty:
        detected = detect_columns(train_df)
        cols = list(train_df.columns)

        c1, c2, c3, c4 = st.columns(4, gap="small")
        with c1:
            text_default = cols.index(detected["text"]) if detected["text"] in cols else 0
            sel_text = st.selectbox("Review text column", cols, index=text_default, key="tr_text")
        with c2:
            sent_options = ["(Auto / Derive from Rating)"] + cols
            sent_idx = (
                sent_options.index(detected["sentiment"])
                if detected["sentiment"] in cols
                else 0
            )
            sel_sent = st.selectbox("Sentiment column", sent_options, index=sent_idx, key="tr_sent")
        with c3:
            rat_options = ["(None)"] + cols
            rat_idx = (
                rat_options.index(detected["rating"])
                if detected["rating"] in cols
                else 0
            )
            sel_rat = st.selectbox("Star rating column", rat_options, index=rat_idx, key="tr_rat")
        with c4:
            algo = st.selectbox(
                "Algorithm",
                ["Logistic Regression", "Multinomial Naive Bayes"],
                key="tr_algo",
            )

        if st.button("Train & Evaluate Model", type="primary"):
            with st.spinner("Training TF-IDF + Scikit-learn model and computing test metrics..."):
                try:
                    if save_dataset_copy and uploaded_name:
                        DATA_DIR.mkdir(parents=True, exist_ok=True)
                        target_csv = Path(DATA_DIR) / uploaded_name
                        train_df.to_csv(target_csv, index=False)

                    res = train_and_evaluate_model(
                        train_df,
                        text_col=sel_text,
                        sentiment_col=None if sel_sent.startswith("(") else sel_sent,
                        rating_col=None if sel_rat.startswith("(") else sel_rat,
                        algorithm=algo,
                    )
                    on_record_activity(
                        {
                            "title": f"Model Trained: {algo}",
                            "detail": (
                                f"Accuracy {res.metrics['accuracy'] * 100:.2f}% | "
                                f"F1 {res.metrics['f1_score'] * 100:.2f}% "
                                f"({res.metrics['total_samples']:,} samples)"
                            ),
                            "sentiment": None,
                            "count": 0,
                            "timestamp": datetime.now().strftime("%H:%M:%S"),
                        }
                    )
                    on_model_updated()
                    st.toast("Model trained and saved successfully!")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Training failed: {exc}")
