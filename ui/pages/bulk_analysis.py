"""Bulk Review Analysis page for CSV batch sentiment inference."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Callable, Dict

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ml.model_manager import ModelManager
from ml.preprocessing import detect_columns
from ui.components import (
    render_empty_state,
    render_kpi_card,
    render_page_header,
    render_section_heading,
)
from ui.styles import apply_plotly_theme, get_theme_tokens


def render_bulk_analysis_page(
    model_manager: ModelManager,
    on_record_activity: Callable[[Dict[str, Any]], None],
    theme_mode: str = "dark",
) -> None:
    """Render the CSV drag-and-drop Bulk Review Analysis workflow."""
    t = get_theme_tokens(theme_mode)

    render_page_header(
        title="Bulk Review Analysis",
        subtitle="Upload a CSV file of customer reviews to classify sentiment at scale and export results.",
        breadcrumb=["ReviewSense AI", "Bulk Review Analysis"],
    )

    if not model_manager.is_ready:
        render_empty_state(
            title="Trained Model Required for Bulk Classification",
            description=(
                "Load or train a real Scikit-learn sentiment model first so ReviewSense AI can "
                "classify your uploaded CSV rows accurately."
            ),
            icon_name="cpu",
            hint="Train a model on Model Performance or add your saved model to models/",
        )
        return

    render_section_heading(
        "Upload Reviews CSV",
        "Drag and drop a UTF-8 CSV file containing at least one text review column.",
        "upload",
    )

    uploaded = st.file_uploader(
        "Upload CSV dataset",
        type=["csv"],
        label_visibility="collapsed",
        help="Supported format: .csv with a column containing customer review text.",
    )

    if uploaded is None:
        render_empty_state(
            title="No CSV File Uploaded Yet",
            description=(
                "Drop an Amazon reviews CSV file above to preview records, choose the review text "
                "column, run batch sentiment predictions, and download the labeled dataset."
            ),
            icon_name="upload",
            hint="Expected columns: e.g., review_text, Text, review, or comment",
        )
        return

    try:
        raw_df = pd.read_csv(uploaded, low_memory=False)
    except UnicodeDecodeError:
        try:
            uploaded.seek(0)
            raw_df = pd.read_csv(uploaded, encoding="latin-1", low_memory=False)
        except Exception as exc:
            st.error(f"Could not decode CSV file: {exc}")
            return
    except Exception as exc:
        st.error(f"Invalid CSV file: {exc}")
        return

    if raw_df.empty:
        st.error("The uploaded CSV file has 0 rows. Please upload a file containing review records.")
        return

    text_candidates = [c for c in raw_df.columns if raw_df[c].dtype == "object"]
    if not text_candidates:
        st.error(
            "No text columns were found in this CSV. Ensure your file includes a column with customer reviews."
        )
        return

    detected = detect_columns(raw_df)
    default_col = detected["text"] if detected["text"] in text_candidates else text_candidates[0]
    default_idx = text_candidates.index(default_col)

    col_sel, col_info = st.columns([1.2, 1.8], gap="medium")
    with col_sel:
        selected_text_col = st.selectbox(
            "Select review text column",
            options=text_candidates,
            index=default_idx,
        )
    with col_info:
        valid_rows = int(raw_df[selected_text_col].dropna().astype(str).str.strip().ne("").sum())
        st.markdown(
            f"""
            <div class="rs-card" style="padding:0.85rem 1rem;margin-top:0.35rem;">
                <div style="font-size:0.82rem;color:var(--rs-text-sec);">
                    <strong>File:</strong> {uploaded.name} &nbsp;·&nbsp;
                    <strong>Rows:</strong> {len(raw_df):,} &nbsp;·&nbsp;
                    <strong>Non-empty reviews:</strong> {valid_rows:,}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    render_section_heading("Dataset Preview", "First 10 rows of the uploaded file", "database")
    st.dataframe(raw_df.head(10), use_container_width=True, hide_index=True)

    st.markdown('<div style="height:0.5rem;"></div>', unsafe_allow_html=True)
    if st.button("Analyze Reviews", type="primary"):
        if valid_rows == 0:
            st.error(f"Column '{selected_text_col}' contains only empty values.")
            return

        work_df = raw_df.copy()
        texts = work_df[selected_text_col].fillna("").astype(str).tolist()

        progress = st.progress(0, text="Preparing reviews for classification...")
        batch_size = 500
        chunks = []
        total = len(texts)

        try:
            for start in range(0, total, batch_size):
                end = min(start + batch_size, total)
                batch_res = model_manager.predict_batch(texts[start:end])
                chunks.append(batch_res)
                pct = int(end / total * 100)
                progress.progress(pct, text=f"Analyzing reviews ({end:,} / {total:,})...")

            preds_df = pd.concat(chunks, ignore_index=True)
            result_df = pd.concat([work_df.reset_index(drop=True), preds_df], axis=1)
            st.session_state["bulk_results_df"] = result_df
            st.session_state["bulk_source_name"] = uploaded.name
            progress.empty()

            pos_n = int((result_df["predicted_sentiment"] == "Positive").sum())
            neg_n = int((result_df["predicted_sentiment"] == "Negative").sum())
            on_record_activity(
                {
                    "title": f"Bulk Analysis: {uploaded.name}",
                    "detail": f"{len(result_df):,} reviews classified ({pos_n:,} Positive, {neg_n:,} Negative)",
                    "sentiment": "Positive" if pos_n >= neg_n else "Negative",
                    "count": len(result_df),
                    "timestamp": datetime.now().strftime("%H:%M:%S"),
                }
            )
            st.toast(f"Analyzed {len(result_df):,} reviews successfully!")
        except Exception as exc:
            progress.empty()
            st.error(f"Batch analysis failed: {exc}")

    # Display persisted bulk results
    res_df: pd.DataFrame | None = st.session_state.get("bulk_results_df")
    if res_df is not None and not res_df.empty:
        st.markdown('<div style="height:0.8rem;"></div>', unsafe_allow_html=True)
        total_n = len(res_df)
        pos_n = int((res_df["predicted_sentiment"] == "Positive").sum())
        neg_n = int((res_df["predicted_sentiment"] == "Negative").sum())
        avg_conf = (
            f"{res_df['confidence'].dropna().mean() * 100:.1f}%"
            if "confidence" in res_df.columns and res_df["confidence"].notna().any()
            else "N/A"
        )

        k1, k2, k3, k4 = st.columns(4, gap="medium")
        with k1:
            render_kpi_card("Reviews Processed", f"{total_n:,}", "Completed batch", "message", t["accent_primary"])
        with k2:
            render_kpi_card("Positive Reviews", f"{pos_n:,}", f"{pos_n / total_n * 100:.1f}% share", "thumbs_up", t["positive"])
        with k3:
            render_kpi_card("Negative Reviews", f"{neg_n:,}", f"{neg_n / total_n * 100:.1f}% share", "thumbs_down", t["negative"])
        with k4:
            render_kpi_card("Avg. Confidence", avg_conf, "Model probability", "target", t["accent_cyan"])

        st.markdown('<div style="height:0.8rem;"></div>', unsafe_allow_html=True)
        c_chart, c_table = st.columns([1, 1.65], gap="medium")
        with c_chart:
            render_section_heading("Batch Sentiment Split", "Predicted distribution", "activity")
            fig = go.Figure(
                data=[
                    go.Pie(
                        labels=["Positive", "Negative"],
                        values=[pos_n, neg_n],
                        hole=0.60,
                        marker=dict(colors=[t["positive"], t["negative"]]),
                        textinfo="percent+label",
                    )
                ]
            )
            apply_plotly_theme(fig, theme_mode, height=300)
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

        with c_table:
            render_section_heading("Predictions Table", "Preview of classified reviews", "database")
            st.dataframe(res_df.head(50), use_container_width=True, hide_index=True, height=300)

        csv_bytes = res_df.to_csv(index=False).encode("utf-8")
        source_stem = st.session_state.get("bulk_source_name", "reviews").rsplit(".", 1)[0]
        st.download_button(
            label="Download Predictions as CSV",
            data=csv_bytes,
            file_name=f"{source_stem}_sentiment_predictions.csv",
            mime="text/csv",
        )
