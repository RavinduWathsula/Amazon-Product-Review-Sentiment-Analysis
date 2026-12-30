"""Bulk Review Analysis — 3-Step Visual Pipeline for CSV Batch Inference."""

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


def _render_stepper(step: int) -> None:
    """Render a 3-step visual workflow indicator (1=Upload, 2=Validate, 3=Results)."""
    steps = [
        (1, "Upload CSV", "Drag & drop review file"),
        (2, "Validate & Map", "Choose review text column"),
        (3, "Classify & Export", "Inspect charts & download CSV"),
    ]
    nodes = []
    for num, title, sub in steps:
        if num < step:
            cls = "rs-step rs-step-done"
            badge_style = "background:rgba(34,197,94,0.20);color:#22C55E;"
            badge_txt = "✓"
        elif num == step:
            cls = "rs-step rs-step-active"
            badge_style = "background:linear-gradient(135deg,#8B5CF6,#6366F1);color:#FFFFFF;"
            badge_txt = str(num)
        else:
            cls = "rs-step"
            badge_style = "background:rgba(148,163,184,0.14);color:var(--rs-text-sec);"
            badge_txt = str(num)

        nodes.append(
            f'<div class="{cls}">'
            f'<span class="rs-step-num" style="{badge_style}">{badge_txt}</span>'
            f'<div><div style="font-size:0.83rem;line-height:1.2;">{title}</div>'
            f'<div style="font-size:0.72rem;color:var(--rs-text-muted);">{sub}</div></div>'
            f"</div>"
        )
    st.markdown(f'<div class="rs-stepper">{"".join(nodes)}</div>', unsafe_allow_html=True)


def render_bulk_analysis_page(
    model_manager: ModelManager,
    on_record_activity: Callable[[Dict[str, Any]], None],
    theme_mode: str = "dark",
) -> None:
    """Render the CSV drag-and-drop Bulk Review Analysis studio."""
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

    res_df: Optional[pd.DataFrame] = st.session_state.get("bulk_results_df")
    has_results = res_df is not None and not res_df.empty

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

    active_step = 3 if has_results else (2 if uploaded is not None else 1)
    _render_stepper(active_step)

    if uploaded is None:
        if not has_results:
            render_empty_state(
                title="No CSV File Uploaded Yet",
                description=(
                    "Drop an Amazon reviews CSV file above to validate columns, preview records, "
                    "select the review text column, run batch predictions with the trained pipeline, "
                    "and download the labeled CSV."
                ),
                icon_name="upload",
                hint="Supported columns: e.g., review_text, reviewText, verified_reviews, Text, or comment",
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
                        <strong>File:</strong> <span class="rs-mono">{html.escape(uploaded.name)}</span> &nbsp;·&nbsp;
                        <strong>Rows:</strong> <span class="rs-mono">{len(raw_df):,}</span> &nbsp;·&nbsp;
                        <strong>Valid:</strong> <span class="rs-mono" style="color:var(--rs-positive);">{non_empty_rows:,}</span> &nbsp;·&nbsp;
                        <strong>Blank:</strong> <span class="rs-mono">{missing_rows:,}</span>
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
        st.dataframe(raw_df.head(10), width="stretch", hide_index=True)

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

    # Display persisted bulk results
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

        conf_series = res_df["confidence"].dropna() if "confidence" in res_df.columns else pd.Series(dtype=float)
        avg_conf = f"{conf_series.mean() * 100:.1f}%" if not conf_series.empty else "N/A"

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
            render_kpi_card("Positive Reviews", f"{pos_n:,}", f"{pos_pct:.1f}% of classified", "thumbs_up", t["positive"])
        with k3:
            render_kpi_card("Negative Reviews", f"{neg_n:,}", f"{neg_pct:.1f}% of classified", "thumbs_down", t["negative"])
        with k4:
            render_kpi_card("Avg. Confidence", avg_conf, "Model probability (not certainty)", "target", t["accent_cyan"])

        st.markdown('<div style="height:0.85rem;"></div>', unsafe_allow_html=True)
        c_chart, c_hist = st.columns(2, gap="medium")

        with c_chart:
            render_section_heading("Sentiment Distribution Chart", "Predicted Positive vs. Negative split", "activity")
            fig = go.Figure(
                data=[
                    go.Pie(
                        labels=["Positive", "Negative"],
                        values=[pos_n, neg_n],
                        hole=0.64,
                        marker=dict(
                            colors=[t["positive"], t["negative"]],
                            line=dict(color=t["bg_primary"], width=2),
                        ),
                        textinfo="percent+label",
                        hovertemplate="<b>%{label}</b><br>Count: %{value:,}<br>Share: %{percent}<extra></extra>",
                    )
                ]
            )
            apply_plotly_theme(fig, theme_mode, height=300)
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})

        with c_hist:
            render_section_heading("Confidence Distribution", "Histogram of predicted class probabilities", "target")
            if not conf_series.empty:
                fig_h = go.Figure(
                    data=[
                        go.Histogram(
                            x=(conf_series * 100.0),
                            nbinsx=15,
                            marker_color=t["accent_primary"],
                            opacity=0.85,
                            hovertemplate="Confidence: %{x:.1f}%<br>Reviews: %{y}<extra></extra>",
                        )
                    ]
                )
                fig_h.update_layout(xaxis_title="Confidence (%)", yaxis_title="Reviews")
                apply_plotly_theme(fig_h, theme_mode, height=300)
                st.plotly_chart(fig_h, width="stretch", config={"displayModeBar": False})
            else:
                st.info("Confidence scores are not available for this model.")

        st.markdown('<div style="height:0.65rem;"></div>', unsafe_allow_html=True)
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
            width="stretch",
            hide_index=True,
            height=330,
        )

        csv_bytes = res_df.to_csv(index=False).encode("utf-8")
        source_stem = st.session_state.get("bulk_source_name", "reviews").rsplit(".", 1)[0]
        st.download_button(
            label="Download Predictions as CSV",
            data=csv_bytes,
            file_name=f"{source_stem}_sentiment_predictions.csv",
            mime="text/csv",
        )
