"""Model Performance — Executive ML Evaluation Dashboard & Architecture Strip."""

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
    """Render actual ML evaluation metrics, visual pipeline strip, confusion matrix, and report."""
    t = get_theme_tokens(theme_mode)

    render_page_header(
        title="Model Performance",
        subtitle="Real Scikit-learn evaluation metrics, confusion matrix, TF-IDF & Logistic Regression specs.",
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
        tfidf_info = _extract_tfidf_details(model_manager, metrics)
        clf_info = _extract_classifier_details(model_manager, metrics)

        # 1. KPI Cards
        k1, k2, k3, k4 = st.columns(4, gap="medium")
        with k1:
            render_kpi_card("Accuracy", f"{metrics['accuracy'] * 100:.2f}%", f"On {metrics.get('test_samples', 0):,} unseen test rows", "target", t["accent_primary"])
        with k2:
            render_kpi_card("Precision", f"{metrics['precision'] * 100:.2f}%", "Positive prediction accuracy", "check_circle", t["positive"])
        with k3:
            render_kpi_card("Recall", f"{metrics['recall'] * 100:.2f}%", "Actual Positive coverage", "activity", t["accent_cyan"])
        with k4:
            render_kpi_card("F1-Score", f"{metrics['f1_score'] * 100:.2f}%", "Balanced Precision & Recall", "gauge", t["accent_secondary"])

        # 2. Visual 4-Node Pipeline Architecture Strip
        st.markdown('<div style="height:0.9rem;"></div>', unsafe_allow_html=True)
        train_n = metrics.get("train_samples")
        test_n = metrics.get("test_samples")
        vocab_sz = tfidf_info.get("vocabulary_size") or metrics.get("vocabulary_size")
        ngram = tfidf_info.get("ngram_range", (1, 2))
        ngram_str = str(tuple(ngram) if isinstance(ngram, list) else ngram)
        cw_str = str(clf_info.get("class_weight", "None"))

        st.markdown(
            f"""
            <div class="rs-arch-grid">
                <div class="rs-arch-node" style="border-top:2px solid {t['accent_primary']};">
                    <div class="rs-mono" style="font-size:0.70rem;color:var(--rs-accent);font-weight:700;">01 · DATA SPLIT</div>
                    <div style="font-weight:700;font-size:0.92rem;color:var(--rs-text);margin:0.2rem 0;">Stratified 80 / 20</div>
                    <div class="rs-mono" style="font-size:0.76rem;color:var(--rs-text-sec);">
                        Train: {f"{train_n:,}" if train_n is not None else "N/A"} · Test: {f"{test_n:,}" if test_n is not None else "N/A"}
                    </div>
                </div>
                <div class="rs-arch-node" style="border-top:2px solid {t['accent_cyan']};">
                    <div class="rs-mono" style="font-size:0.70rem;color:var(--rs-cyan);font-weight:700;">02 · TF-IDF FEATURES</div>
                    <div style="font-weight:700;font-size:0.92rem;color:var(--rs-text);margin:0.2rem 0;">{f"{int(vocab_sz):,}" if vocab_sz else "Fitted"} Terms</div>
                    <div class="rs-mono" style="font-size:0.76rem;color:var(--rs-text-sec);">ngram_range={html.escape(ngram_str)}</div>
                </div>
                <div class="rs-arch-node" style="border-top:2px solid {t['accent_secondary']};">
                    <div class="rs-mono" style="font-size:0.70rem;color:#818CF8;font-weight:700;">03 · CLASSIFIER</div>
                    <div style="font-weight:700;font-size:0.92rem;color:var(--rs-text);margin:0.2rem 0;">{html.escape(str(clf_info.get('algorithm', model_manager.model_name)))}</div>
                    <div class="rs-mono" style="font-size:0.76rem;color:var(--rs-text-sec);">class_weight={html.escape(cw_str)}</div>
                </div>
                <div class="rs-arch-node" style="border-top:2px solid {t['positive']};">
                    <div class="rs-mono" style="font-size:0.70rem;color:var(--rs-positive);font-weight:700;">04 · EVALUATION</div>
                    <div style="font-weight:700;font-size:0.92rem;color:var(--rs-text);margin:0.2rem 0;">{metrics['accuracy'] * 100:.2f}% Acc</div>
                    <div class="rs-mono" style="font-size:0.76rem;color:var(--rs-text-sec);">F1-Score: {metrics['f1_score'] * 100:.2f}%</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # 3. Confusion Matrix + Metric Profile Bar Chart
        c_cm, c_bar = st.columns([1.05, 1.2], gap="medium")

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
            apply_plotly_theme(fig_cm, theme_mode, height=315)
            st.plotly_chart(fig_cm, width="stretch", config={"displayModeBar": False})

        with c_bar:
            render_section_heading(
                "Metric Profile Comparison",
                "Test-set performance across all four core evaluation metrics",
                "activity",
            )
            metric_names = ["Accuracy", "Precision", "Recall", "F1-Score"]
            metric_vals = [
                metrics["accuracy"] * 100.0,
                metrics["precision"] * 100.0,
                metrics["recall"] * 100.0,
                metrics["f1_score"] * 100.0,
            ]
            fig_prof = go.Figure(
                go.Bar(
                    x=metric_names,
                    y=metric_vals,
                    marker_color=[t["accent_primary"], t["positive"], t["accent_cyan"], t["accent_secondary"]],
                    text=[f"{v:.2f}%" for v in metric_vals],
                    textposition="outside",
                    hovertemplate="<b>%{x}</b>: %{y:.2f}%<extra></extra>",
                )
            )
            fig_prof.update_layout(yaxis=dict(range=[0, 108], title="Score (%)"))
            apply_plotly_theme(fig_prof, theme_mode, height=315)
            st.plotly_chart(fig_prof, width="stretch", config={"displayModeBar": False})

        # 4. Classification Report Table + Spec Cards
        st.markdown('<div style="height:0.65rem;"></div>', unsafe_allow_html=True)
        render_section_heading(
            "Classification Report",
            "Per-class precision, recall, F1-score, and support on the unseen test split",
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
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

        st.markdown('<div style="height:0.75rem;"></div>', unsafe_allow_html=True)
        m1, m2, m3 = st.columns(3, gap="medium")
        artifact_name = model_manager.model_path.name if model_manager.model_path else "sentiment_pipeline.pkl"
        total_n = metrics.get("total_samples") or (
            (train_n + test_n) if (train_n is not None and test_n is not None) else None
        )
        eval_time = str(metrics.get("evaluated_at") or metrics.get("trained_at") or "N/A")[:19].replace("T", " ")

        with m1:
            st.markdown(
                f"""
                <div class="rs-card" style="font-size:0.83rem;color:var(--rs-text-sec);line-height:1.8;height:100%;">
                    <div style="font-weight:700;color:var(--rs-text);margin-bottom:0.4rem;">Model &amp; Split Info</div>
                    <div><strong>Artifact:</strong> <code>{html.escape(artifact_name)}</code></div>
                    <div><strong>Total Samples:</strong> <span class="rs-mono">{f"{total_n:,}" if total_n is not None else "N/A"}</span></div>
                    <div><strong>Train / Test:</strong> <span class="rs-mono">{f"{train_n:,}" if train_n is not None else "N/A"} / {f"{test_n:,}" if test_n is not None else "N/A"}</span></div>
                    <div><strong>Evaluated:</strong> <span class="rs-mono">{html.escape(eval_time)} UTC</span></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with m2:
            max_feat = tfidf_info.get("max_features", "N/A")
            st.markdown(
                f"""
                <div class="rs-card" style="font-size:0.83rem;color:var(--rs-text-sec);line-height:1.8;height:100%;">
                    <div style="font-weight:700;color:var(--rs-text);margin-bottom:0.4rem;">TF-IDF Vectorizer</div>
                    <div><strong>Vocabulary Size:</strong> <span class="rs-mono">{f"{int(vocab_sz):,}" if vocab_sz else "N/A"}</span></div>
                    <div><strong>N-gram Range:</strong> <code>{html.escape(ngram_str)}</code></div>
                    <div><strong>Max Features:</strong> <span class="rs-mono">{f"{int(max_feat):,}" if isinstance(max_feat, (int, float)) else html.escape(str(max_feat))}</span></div>
                    <div><strong>Sublinear TF:</strong> <code>{html.escape(str(tfidf_info.get('sublinear_tf', 'N/A')))}</code></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with m3:
            st.markdown(
                f"""
                <div class="rs-card" style="font-size:0.83rem;color:var(--rs-text-sec);line-height:1.8;height:100%;">
                    <div style="font-weight:700;color:var(--rs-text);margin-bottom:0.4rem;">Logistic Regression</div>
                    <div><strong>Solver:</strong> <code>{html.escape(str(clf_info.get('solver', 'lbfgs')))}</code></div>
                    <div><strong>Max Iterations:</strong> <span class="rs-mono">{html.escape(str(clf_info.get('max_iter', 'N/A')))}</span></div>
                    <div><strong>Class Weight:</strong> <code>{html.escape(cw_str)}</code></div>
                    <div><strong>Random State:</strong> <span class="rs-mono">{html.escape(str(clf_info.get('random_state', 'N/A')))}</span></div>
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

    # Beginner Guide
    st.markdown('<div style="height:0.85rem;"></div>', unsafe_allow_html=True)
    with st.expander("How to Read These Metrics (Beginner Guide)", expanded=False):
        st.markdown(
            """
            - **Accuracy**: Overall percentage of unseen test reviews predicted correctly. On imbalanced datasets, always read Accuracy alongside Precision, Recall, and F1-Score.
            - **Precision**: Out of all reviews the model predicted as *Positive*, how many were actually *Positive*. High precision means fewer false alarms.
            - **Recall**: Out of all truly *Positive* reviews in the test set, how many the model successfully caught. High recall means fewer missed positive reviews.
            - **F1-Score**: The harmonic mean of Precision and Recall — ideal when Positive and Negative review counts are uneven.
            - **Confusion Matrix**: A 2×2 grid comparing actual labels (rows) against predicted labels (columns). Diagonal cells are correct predictions; off-diagonal cells show errors.
            """
        )

    # Optional In-App Model Training Studio
    st.markdown('<div style="height:0.85rem;"></div>', unsafe_allow_html=True)
    render_section_heading(
        "Train & Evaluate Scikit-learn Model",
        "Retrain a TF-IDF + classifier pipeline on your Amazon reviews CSV directly inside the dashboard.",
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
            sent_idx = sent_options.index(detected["sentiment"]) if detected["sentiment"] in cols else 0
            sel_sent = st.selectbox("Sentiment column", sent_options, index=sent_idx, key="tr_sent")
        with c3:
            rat_options = ["(None)"] + cols
            rat_idx = rat_options.index(detected["rating"]) if detected["rating"] in cols else 0
            sel_rat = st.selectbox("Star rating column", rat_options, index=rat_idx, key="tr_rat")
        with c4:
            algo = st.selectbox("Algorithm", ["Logistic Regression", "Multinomial Naive Bayes"], key="tr_algo")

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
