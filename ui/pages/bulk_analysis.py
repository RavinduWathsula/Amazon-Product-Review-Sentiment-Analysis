"""Bulk Review Analysis page — CSV batch sentiment inference via src/prediction.py."""

from __future__ import annotations

import html
from datetime import datetime
from typing import Any, Callable, Dict, Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ml.model_manager import ModelManager
from ml.preprocessing import detect_columns
from src.model_training import DEFAULT_MODEL_PATH
from src.prediction import predict_multiple_reviews
from ui.components import (
    render_empty_state,
    render_kpi_card,
    render_page_header,
    render_section_heading,
)
from ui.styles import apply_plotly_theme, get_theme_tokens

_ENCODINGS = ("utf-8", "utf-8-sig", "latin-1", "cp1252")


def _read_uploaded_csv(uploaded_file) -> tuple[Optional[pd.DataFrame], Optional[str]]:
    """Read an uploaded CSV file safely with automatic encoding fallback."""
    for enc in _ENCODINGS:
        try:
            uploaded_file.seek(0)
            df = pd.read_csv(uploaded_file, encoding=enc, low_memory=False)
            return df, None
        except UnicodeDecodeError:
            continue
        except pd.errors.EmptyDataError:
            return None, "The uploaded CSV file is empty or has no header row."
        except pd.errors.ParserError as exc:
            return None, f"Could not parse CSV structure: {exc}"
        except Exception as exc:
            return None, f"Failed to read CSV file: {exc}"
    return None, "Could not decode the uploaded CSV file with UTF-8 or Latin-1 encodings."


def render_bulk_analysis_page(
    model_manager: ModelManager,
    on_record_activity: Callable[[Dict[str, Any]], None],
    theme_mode: str = "dark",
) -> None:
    """Render the CSV drag-and-drop Bulk Review Analysis workflow."""
    t = get_theme_tokens(theme_mode)

    render_page_header(
        title="Bulk Analysis",
        subtitle="Upload a CSV file of customer reviews to classify sentiment at scale and export results.",
        breadcrumb=["ReviewSense AI", "Bulk Analysis"],
    )

    if not model_manager.is_ready:
        render_empty_state(
            title="Trained Model Required for Bulk Classification",
            description=(
                "Bulk Analysis uses your actual trained Scikit-learn pipeline "
                "(models/sentiment_pipeline.pkl) — never hardcoded predictions. Run python main.py "
                "or train a model on the Model Performance page first."
            ),
            icon_name="cpu",
            hint="Run python main.py or train a model on Model Performance",
        )
        return

    render_section_heading(
        "Upload Reviews CSV",
        "Drag and drop a CSV file containing a column of customer review text.",
        "upload",
    )

    uploaded = st.file_uploader(
        "Upload CSV dataset",
        type=["csv"],
        label_visibility="collapsed",
        help="Supported format: .csv with at least one text review column.",
    )

    res_df: Optional[pd.DataFrame] = st.session_state.get("bulk_results_df")

    if uploaded is None:
        if res_df is None or res_df.empty:
            render_empty_state(
                title="No CSV File Uploaded Yet",
                description=(
                    "Drop an Amazon reviews CSV file above to validate columns, preview records, "
                    "select the review text column, run batch predictions with the trained pipeline, "
                    "and download the labeled CSV."
                ),
                icon_name="upload",
                hint="Supported columns: e.g., review_text, reviewText, Text, review, or comment",
            )
            return
    else:
        raw_df, read_error = _read_uploaded_csv(uploaded)
        if read_error:
            st.error(read_error)
            return
        if raw_df is None or raw_df.empty or len(raw_df.columns) == 0:
            st.error("The uploaded CSV file contains 0 rows. Please upload a file with review records.")
            return

        all_columns = list(raw_df.columns)
        text_like_cols = [
            c for c in all_columns
            if pd.api.types.is_string_dtype(raw_df[c]) or raw_df[c].dtype == "object"
        ]
        if not text_like_cols:
            st.error(
                f"No text columns were detected in '{uploaded.name}'. "
                f"Available columns: {all_columns}. Please upload a CSV containing customer review text."
            )
            return

        detected = detect_columns(raw_df)
        default_col = detected["text"] if detected["text"] in all_columns else text_like_cols[0]
        default_idx = all_columns.index(default_col)

        col_sel, col_info = st.columns([1.25, 1.75], gap="medium")
        with col_sel:
            selected_text_col = st.selectbox(
                "Select review text column",
                options=all_columns,
                index=default_idx,
                help="Choose the column containing raw customer review text.",
            )

        is_valid_text_col = (
            pd.api.types.is_string_dtype(raw_df[selected_text_col])
            or raw_df[selected_text_col].dtype == "object"
        )
        non_empty_rows = int(raw_df[selected_text_col].dropna().astype(str).str.strip().ne("").sum())
        missing_rows = int(len(raw_df) - non_empty_rows)

        with col_info:
            st.markdown(
                f"""
                <div class="rs-card" style="padding:0.85rem 1rem;margin-top:0.35rem;">
                    <div style="font-size:0.82rem;color:var(--rs-text-sec);line-height:1.6;">
                        <strong>File:</strong> {html.escape(uploaded.name)} &nbsp;·&nbsp;
                        <strong>Rows:</strong> {len(raw_df):,} &nbsp;·&nbsp;
                        <strong>Valid reviews:</strong> {non_empty_rows:,} &nbsp;·&nbsp;
                        <strong>Missing/blank:</strong> {missing_rows:,}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        if not is_valid_text_col:
            st.warning(
                f"Column '{selected_text_col}' appears to be numeric ({raw_df[selected_text_col].dtype}), "
                "not customer review text. Please select a valid text column before analyzing."
            )
        elif non_empty_rows == 0:
            st.error(
                f"Column '{selected_text_col}' contains only missing or blank values. "
                "Select another column containing customer reviews."
            )

        render_section_heading("Dataset Preview", "First 10 rows of the uploaded file", "database")
        st.dataframe(raw_df.head(10), use_container_width=True, hide_index=True)

        st.markdown('<div style="height:0.5rem;"></div>', unsafe_allow_html=True)
        if st.button(
            "Analyze Reviews",
            type="primary",
            disabled=(not is_valid_text_col or non_empty_rows == 0),
        ):
            work_df = raw_df.copy().reset_index(drop=True)
            texts = work_df[selected_text_col].tolist()
            total = len(texts)
            batch_size = 500
            chunks = []

            progress = st.progress(0, text="Loading trained sentiment pipeline...")
            active_model_path = model_manager.model_path or DEFAULT_MODEL_PATH

            try:
                for start in range(0, total, batch_size):
                    end = min(start + batch_size, total)
                    batch_preds = predict_multiple_reviews(
                        texts[start:end],
                        pipeline=model_manager.pipeline,
                        model_path=active_model_path,
                        return_dataframe=True,
                    )
                    chunks.append(batch_preds)
                    pct = int(end / total * 100)
                    progress.progress(pct, text=f"Classifying reviews ({end:,} / {total:,})...")

                preds_df = pd.concat(chunks, ignore_index=True)

                # Preserve all original columns plus standardized original_review & predictions
                result_df = work_df.copy()
                if "original_review" not in result_df.columns:
                    result_df["original_review"] = preds_df["original_review"]
                result_df["predicted_sentiment"] = preds_df["predicted_sentiment"]
                result_df["confidence"] = preds_df["confidence"]
                result_df["positive_probability"] = preds_df["positive_probability"]
                result_df["negative_probability"] = preds_df["negative_probability"]
                result_df["status"] = preds_df["status"]

                st.session_state["bulk_results_df"] = result_df
                st.session_state["bulk_source_name"] = uploaded.name
                res_df = result_df
                progress.empty()

                pos_n = int((result_df["predicted_sentiment"] == "Positive").sum())
                neg_n = int((result_df["predicted_sentiment"] == "Negative").sum())
                skipped_n = int((result_df["status"] != "ok").sum())

                on_record_activity(
                    {
                        "title": f"Bulk Analysis: {uploaded.name}",
                        "detail": (
                            f"{pos_n + neg_n:,} classified ({pos_n:,} Positive, {neg_n:,} Negative"
                            + (f", {skipped_n:,} empty skipped)" if skipped_n else ")")
                        ),
                        "sentiment": "Positive" if pos_n >= neg_n else "Negative",
                        "count": pos_n + neg_n,
                        "timestamp": datetime.now().strftime("%H:%M:%S"),
                    }
                )
                st.toast(f"Analyzed {pos_n + neg_n:,} reviews successfully!")
            except FileNotFoundError as exc:
                progress.empty()
                st.error(f"Saved model not found: {exc}")
            except Exception as exc:
                progress.empty()
                st.error(f"Batch analysis failed: {exc}")

    # Display persisted bulk results (remains accessible even after navigating away)
    res_df = st.session_state.get("bulk_results_df")
    if res_df is not None and not res_df.empty:
        st.markdown('<div style="height:0.85rem;"></div>', unsafe_allow_html=True)
        total_n = len(res_df)
        pos_n = int((res_df["predicted_sentiment"] == "Positive").sum())
        neg_n = int((res_df["predicted_sentiment"] == "Negative").sum())
        classified_n = pos_n + neg_n
        skipped_n = total_n - classified_n
        pos_pct = (pos_n / classified_n * 100.0) if classified_n > 0 else 0.0
        neg_pct = (neg_n / classified_n * 100.0) if classified_n > 0 else 0.0

        avg_conf = (
            f"{res_df['confidence'].dropna().mean() * 100:.1f}%"
            if "confidence" in res_df.columns and res_df["confidence"].notna().any()
            else "N/A"
        )

        k1, k2, k3, k4 = st.columns(4, gap="medium")
        with k1:
            render_kpi_card(
                "Reviews Classified",
                f"{classified_n:,}",
                f"{skipped_n:,} empty skipped" if skipped_n > 0 else f"of {total_n:,} total rows",
                "message",
                t["accent_primary"],
            )
        with k2:
            render_kpi_card(
                "Positive Reviews",
                f"{pos_n:,}",
                f"{pos_pct:.1f}% of classified",
                "thumbs_up",
                t["positive"],
            )
        with k3:
            render_kpi_card(
                "Negative Reviews",
                f"{neg_n:,}",
                f"{neg_pct:.1f}% of classified",
                "thumbs_down",
                t["negative"],
            )
        with k4:
            render_kpi_card(
                "Avg. Confidence",
                avg_conf,
                "Model probability (not certainty)",
                "target",
                t["accent_cyan"],
            )

        st.markdown('<div style="height:0.85rem;"></div>', unsafe_allow_html=True)
        c_chart, c_table = st.columns([1, 1.65], gap="medium")

        with c_chart:
            render_section_heading("Sentiment Distribution Chart", "Predicted Positive vs. Negative split", "activity")
            fig = go.Figure(
                data=[
                    go.Pie(
                        labels=["Positive", "Negative"],
                        values=[pos_n, neg_n],
                        hole=0.60,
                        marker=dict(colors=[t["positive"], t["negative"]]),
                        textinfo="percent+label",
                        hovertemplate="<b>%{label}</b><br>Count: %{value:,}<br>Share: %{percent}<extra></extra>",
                    )
                ]
            )
            apply_plotly_theme(fig, theme_mode, height=320)
            st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

        with c_table:
            render_section_heading("Results Table", "Original reviews with predicted sentiment and confidence", "database")
            display_cols = [
                c for c in ["original_review", "predicted_sentiment", "confidence", "status"]
                if c in res_df.columns
            ]
            st.dataframe(
                res_df[display_cols].head(100).rename(
                    columns={
                        "original_review": "Original Review",
                        "predicted_sentiment": "Predicted Sentiment",
                        "confidence": "Confidence",
                        "status": "Status",
                    }
                ),
                use_container_width=True,
                hide_index=True,
                height=320,
            )

        csv_bytes = res_df.to_csv(index=False).encode("utf-8")
        source_stem = st.session_state.get("bulk_source_name", "reviews").rsplit(".", 1)[0]
        st.download_button(
            label="Download Predictions as CSV",
            data=csv_bytes,
            file_name=f"{source_stem}_sentiment_predictions.csv",
            mime="text/csv",
        )
