"""Model Performance dashboard — real Scikit-learn evaluation metrics & training."""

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


def render_model_performance_page(
    model_manager: ModelManager,
    df: Optional[pd.DataFrame],
    on_model_updated: Callable[[], None],
    on_record_activity: Callable[[Dict[str, Any]], None],
    theme_mode: str = "dark",
) -> None:
    """Render real ML evaluation metrics, confusion matrix, classification report, and trainer."""
    t = get_theme_tokens(theme_mode)

    render_page_header(
        title="Model Performance",
        subtitle="Real Scikit-learn evaluation metrics, confusion matrix, and classification report.",
        breadcrumb=["ReviewSense AI", "Model Performance"],
    )

    metrics = model_manager.metrics

    if metrics:
        k1, k2, k3, k4 = st.columns(4, gap="medium")
        with k1:
            render_kpi_card(
                "Accuracy",
                f"{metrics['accuracy'] * 100:.2f}%",
                f"Test set ({metrics.get('test_samples', 0):,} reviews)",
                "target",
                t["accent_primary"],
            )
        with k2:
            render_kpi_card(
                "Precision",
                f"{metrics['precision'] * 100:.2f}%",
                "Positive class precision",
                "check_circle",
                t["positive"],
            )
        with k3:
            render_kpi_card(
                "Recall",
                f"{metrics['recall'] * 100:.2f}%",
                "Positive class recall",
                "activity",
                t["accent_cyan"],
            )
        with k4:
            render_kpi_card(
                "F1-Score",
                f"{metrics['f1_score'] * 100:.2f}%",
                f"Model: {metrics.get('model_name', model_manager.model_name)}",
                "gauge",
                t["accent_secondary"],
            )

        st.markdown('<div style="height:1rem;"></div>', unsafe_allow_html=True)

        c_cm, c_rep = st.columns([1, 1.3], gap="medium")

        with c_cm:
            render_section_heading(
                "Confusion Matrix",
                "Actual vs. predicted sentiment counts on held-out test split",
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
                "Per-class precision, recall, F1-score, and support",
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

            trained_at = metrics.get("trained_at", "Unknown")
            vocab_sz = metrics.get("vocabulary_size")
            vocab_str = f"{vocab_sz:,} TF-IDF features" if vocab_sz else "N/A"
            st.markdown(
                f"""
                <div class="rs-card" style="margin-top:0.75rem;padding:0.9rem 1.05rem;">
                    <div style="font-size:0.80rem;color:var(--rs-text-sec);line-height:1.65;">
                        <strong>Model Artifact:</strong> {html.escape(model_manager.model_path.name if model_manager.model_path else 'Loaded')}<br/>
                        <strong>Training Split:</strong> {metrics.get('train_samples', 0):,} train / {metrics.get('test_samples', 0):,} test<br/>
                        <strong>Feature Space:</strong> {vocab_str}<br/>
                        <strong>Evaluated At:</strong> {html.escape(str(trained_at)[:19].replace('T', ' '))} UTC
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
    else:
        render_empty_state(
            title="No Real Evaluation Metrics Available Yet",
            description=(
                "ReviewSense AI never displays fabricated accuracy scores. Train a real Scikit-learn "
                "model below using your Amazon reviews CSV, or place your existing trained model and "
                "metrics.json inside the models/ directory."
            ),
            icon_name="gauge",
            hint="Use the Model Training Studio below to train & evaluate on real data",
        )

    # Real Model Training Studio
    st.markdown('<div style="height:1rem;"></div>', unsafe_allow_html=True)
    render_section_heading(
        "Train & Evaluate Scikit-learn Model",
        "Train a reusable TF-IDF + classifier pipeline on your real Amazon reviews CSV and save it to models/.",
        "cpu",
    )

    with st.container():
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
                st.info("No CSV file was found in data/ yet. Switch to 'Upload a CSV dataset' or drop a CSV in data/.")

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
                        st.toast("Model trained and saved to models/sentiment_pipeline.joblib!")
                        st.rerun()
                    except Exception as exc:
                        st.error(f"Training failed: {exc}")
