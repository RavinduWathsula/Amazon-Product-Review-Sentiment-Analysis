"""Sentiment Explorer — 2-Column Masonry Card Grid & Interactive Filter Studio."""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
import streamlit as st

from ui.components import (
    render_empty_state,
    render_page_header,
    render_review_card,
    render_section_heading,
)


def _prepare_bulk_for_explorer(bulk_df: pd.DataFrame) -> pd.DataFrame:
    """Standardize bulk prediction results into the explorer schema without inventing fields."""
    work = bulk_df.copy()
    if "original_review" in work.columns:
        work["review_text"] = work["original_review"].fillna("").astype(str).str.strip()
    elif "review_text" not in work.columns:
        text_cols = [c for c in work.columns if work[c].dtype == "object"]
        work["review_text"] = work[text_cols[0]].fillna("").astype(str) if text_cols else ""

    work = work[work["review_text"].str.len() > 0].copy()
    work["sentiment"] = work.get("predicted_sentiment")
    work["word_count"] = work["review_text"].str.split().str.len()
    if "product_name" not in work.columns:
        work["product_name"] = None
    if "review_date" not in work.columns:
        work["review_date"] = pd.NaT
    if "rating_value" not in work.columns:
        work["rating_value"] = np.nan
    return work


def render_explorer_page(df: Optional[pd.DataFrame]) -> None:
    """Render the interactive Sentiment Explorer with 2-column card grid and live sentiment bar."""
    render_page_header(
        title="Sentiment Explorer",
        subtitle="Search, filter, sort, and inspect customer reviews with sentiment badges and confidence.",
        breadcrumb=["ReviewSense AI", "Sentiment Explorer"],
    )

    bulk_raw: Optional[pd.DataFrame] = st.session_state.get("bulk_results_df")
    has_dataset = df is not None and not df.empty
    has_bulk = bulk_raw is not None and not bulk_raw.empty

    if not has_dataset and not has_bulk:
        render_empty_state(
            title="No Reviews Available to Explore Yet",
            description=(
                "Run python main.py on your Amazon product reviews CSV to generate "
                "data/processed/cleaned_reviews.csv, or upload a CSV in Bulk Analysis to explore "
                "predicted customer reviews with confidence scores."
            ),
            icon_name="search",
            hint="Uses actual processed dataset and real model predictions only",
        )
        return

    active_df: pd.DataFrame
    if has_dataset and has_bulk:
        source_choice = st.radio(
            "Review source",
            options=["Processed Dataset", "Latest Bulk Predictions"],
            horizontal=True,
            key="explorer_source_radio",
        )
        active_df = (
            _prepare_bulk_for_explorer(bulk_raw)
            if source_choice == "Latest Bulk Predictions"
            else df.copy()
        )
    elif has_bulk:
        active_df = _prepare_bulk_for_explorer(bulk_raw)
    else:
        active_df = df.copy()

    has_confidence = "confidence" in active_df.columns and active_df["confidence"].notna().any()
    has_dates = "review_date" in active_df.columns and active_df["review_date"].notna().any()
    has_ratings = "rating_value" in active_df.columns and active_df["rating_value"].notna().any()
    has_products = "product_name" in active_df.columns and active_df["product_name"].notna().any()

    # Filter controls bar
    f1, f2, f3 = st.columns([2.2, 1.0, 1.2], gap="small")
    with f1:
        query = st.text_input(
            "Search customer reviews",
            placeholder="Search reviews by keyword, phrase, or product...",
            label_visibility="collapsed",
        )
    with f2:
        sentiment_filter = st.selectbox(
            "Filter by sentiment",
            options=["All Sentiments", "Positive", "Negative"],
            label_visibility="collapsed",
        )
    with f3:
        sort_options = ["Default Order", "Longest First", "Shortest First"]
        if has_confidence:
            sort_options.insert(1, "Highest Confidence")
            sort_options.insert(2, "Lowest Confidence")
        if has_dates:
            sort_options.insert(1, "Newest First")
        if has_ratings:
            sort_options.append("Highest Rating")
            sort_options.append("Lowest Rating")
        sort_by = st.selectbox(
            "Sort reviews",
            options=sort_options,
            label_visibility="collapsed",
        )

    filtered = active_df.copy()
    if sentiment_filter != "All Sentiments":
        filtered = filtered[filtered["sentiment"] == sentiment_filter]

    if query.strip():
        q = query.strip()
        text_match = filtered["review_text"].str.contains(q, case=False, na=False)
        if has_products:
            prod_match = filtered["product_name"].astype(str).str.contains(q, case=False, na=False)
            filtered = filtered[text_match | prod_match]
        else:
            filtered = filtered[text_match]

    if sort_by == "Highest Confidence" and has_confidence:
        filtered = filtered.sort_values("confidence", ascending=False, na_position="last")
    elif sort_by == "Lowest Confidence" and has_confidence:
        filtered = filtered.sort_values("confidence", ascending=True, na_position="last")
    elif sort_by == "Newest First" and has_dates:
        filtered = filtered.sort_values("review_date", ascending=False, na_position="last")
    elif sort_by == "Longest First":
        filtered = filtered.sort_values("word_count", ascending=False)
    elif sort_by == "Shortest First":
        filtered = filtered.sort_values("word_count", ascending=True)
    elif sort_by == "Highest Rating" and has_ratings:
        filtered = filtered.sort_values("rating_value", ascending=False, na_position="last")
    elif sort_by == "Lowest Rating" and has_ratings:
        filtered = filtered.sort_values("rating_value", ascending=True, na_position="last")

    # Filtered Summary Bar + Live Split Meter + Export Button
    pos_filtered = int((filtered["sentiment"] == "Positive").sum())
    neg_filtered = int((filtered["sentiment"] == "Negative").sum())
    labeled_filtered = pos_filtered + neg_filtered
    pos_share = (pos_filtered / labeled_filtered * 100.0) if labeled_filtered > 0 else 0.0
    neg_share = (neg_filtered / labeled_filtered * 100.0) if labeled_filtered > 0 else 0.0

    info_col, dl_col = st.columns([2.3, 1.0], gap="small")
    with info_col:
        st.markdown(
            f"""
            <div style="padding-top:0.2rem;">
                <div style="font-size:0.84rem;color:var(--rs-text-sec);">
                    Showing <strong class="rs-mono" style="color:var(--rs-text);">{len(filtered):,}</strong> of
                    <strong class="rs-mono" style="color:var(--rs-text);">{len(active_df):,}</strong> reviews &nbsp;·&nbsp;
                    <span style="color:var(--rs-positive);font-weight:600;">{pos_filtered:,} Positive ({pos_share:.1f}%)</span> &nbsp;·&nbsp;
                    <span style="color:var(--rs-negative);font-weight:600;">{neg_filtered:,} Negative ({neg_share:.1f}%)</span>
                </div>
                <div class="rs-pulse-track" style="height:6px;margin:0.4rem 0 0 0;">
                    <div style="width:{pos_share:.1f}%;background:var(--rs-positive);"></div>
                    <div style="width:{neg_share:.1f}%;background:var(--rs-negative);"></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with dl_col:
        export_cols = [
            c for c in [
                "review_text", "sentiment", "confidence",
                "product_name", "rating_value", "review_date", "word_count",
            ]
            if c in filtered.columns and filtered[c].notna().any()
        ]
        csv_bytes = filtered[export_cols].to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Filtered Reviews",
            data=csv_bytes,
            file_name="reviewsense_filtered_reviews.csv",
            mime="text/csv",
            width="stretch",
            disabled=filtered.empty,
        )

    if filtered.empty:
        render_empty_state(
            title="No Matching Reviews",
            description="Try adjusting your search keyword or switching the sentiment filter.",
            icon_name="search",
        )
        return

    tab_cards, tab_table = st.tabs(["Review Cards", "Dataset Table"])

    with tab_cards:
        page_size = 12
        total_pages = max(1, (len(filtered) + page_size - 1) // page_size)
        page_num = 1
        if total_pages > 1:
            p_left, _p_right = st.columns([1.2, 3])
            with p_left:
                page_num = st.number_input(
                    f"Page (1–{total_pages})",
                    min_value=1,
                    max_value=total_pages,
                    value=1,
                    step=1,
                )

        start = (page_num - 1) * page_size
        page_slice = filtered.iloc[start : start + page_size].reset_index(drop=True)

        # Render 2-column responsive card grid
        for row_idx in range(0, len(page_slice), 2):
            c_left, c_right = st.columns(2, gap="medium")
            for col_slot, offset in ((c_left, 0), (c_right, 1)):
                idx = row_idx + offset
                if idx >= len(page_slice):
                    continue
                row = page_slice.iloc[idx]
                with col_slot:
                    date_val = row.get("review_date")
                    date_str = date_val.strftime("%Y-%m-%d") if pd.notna(date_val) else None
                    prod_val = row.get("product_name")
                    prod_str = str(prod_val) if pd.notna(prod_val) and str(prod_val).strip() else None
                    rating_val = row.get("rating_value")
                    conf_val = row.get("confidence") if has_confidence else None
                    render_review_card(
                        review_text=str(row["review_text"]),
                        sentiment=row.get("sentiment"),
                        product=prod_str,
                        date_str=date_str,
                        rating=float(rating_val) if pd.notna(rating_val) else None,
                        word_count=int(row["word_count"]),
                        confidence=float(conf_val) if pd.notna(conf_val) else None,
                    )

    with tab_table:
        render_section_heading("Dataset Table", "Structured view of filtered customer reviews", "database")
        display_cols = [
            c for c in [
                "review_text", "sentiment", "confidence",
                "product_name", "rating_value", "review_date", "word_count",
            ]
            if c in filtered.columns and filtered[c].notna().any()
        ]
        display_df = filtered[display_cols].head(500).rename(
            columns={
                "review_text": "Review",
                "sentiment": "Sentiment",
                "confidence": "Confidence",
                "product_name": "Product",
                "rating_value": "Rating",
                "review_date": "Date",
                "word_count": "Words",
            }
        )
        st.dataframe(display_df, width="stretch", hide_index=True, height=460)
