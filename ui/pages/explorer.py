"""Sentiment Explorer — Clear, Interactive Customer Review Search & Filter Studio."""

from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd
import streamlit as st

from ui.components import (
    render_empty_state,
    render_kpi_card,
    render_page_header,
    render_review_card,
    render_section_heading,
)
from ui.styles import get_theme_tokens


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
    """Render a clean, intuitive Sentiment Explorer with KPIs, labeled filters, and uniform cards."""
    theme_mode = st.session_state.get("theme_mode", "dark")
    t = get_theme_tokens(theme_mode)

    render_page_header(
        title="Sentiment Explorer",
        subtitle="Browse, search, and filter real customer reviews by sentiment, product, and rating.",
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

    # Optional data source toggle when both dataset and bulk predictions exist
    if has_dataset and has_bulk:
        source_choice = st.radio(
            "Data Source",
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

    # 1. Clear Labeled Filter Toolbar
    render_section_heading(
        "Filter & Search Controls",
        "Narrow down reviews by keyword, sentiment polarity, product variation, or sort order",
        "search",
    )

    if has_products:
        f1, f2, f3, f4 = st.columns([2.0, 1.0, 1.25, 1.15], gap="small")
    else:
        f1, f2, f4 = st.columns([2.2, 1.1, 1.2], gap="small")
        f3 = None

    with f1:
        query = st.text_input(
            "Search Keyword",
            placeholder="e.g. battery, music, broken, sound...",
            key="exp_search_query",
        )
    with f2:
        sentiment_filter = st.selectbox(
            "Sentiment",
            options=["All Sentiments", "Positive", "Negative"],
            key="exp_sentiment_filter",
        )

    product_filter = "All Products"
    if f3 is not None:
        with f3:
            product_list = sorted(active_df["product_name"].dropna().astype(str).unique().tolist())
            product_filter = st.selectbox(
                "Product / Variation",
                options=["All Products"] + product_list,
                key="exp_product_filter",
            )

    with f4:
        sort_options = ["Default Order", "Longest First", "Shortest First"]
        if has_confidence:
            sort_options.insert(1, "Highest Confidence")
            sort_options.insert(2, "Lowest Confidence")
        if has_dates:
            sort_options.insert(1, "Newest First")
        if has_ratings:
            sort_options.append("Highest Rating")
            sort_options.append("Lowest Rating")
        sort_by = st.selectbox("Sort By", options=sort_options, key="exp_sort_by")

    # Apply filters cleanly
    filtered = active_df.copy()
    if sentiment_filter != "All Sentiments":
        filtered = filtered[filtered["sentiment"] == sentiment_filter]
    if product_filter != "All Products" and has_products:
        filtered = filtered[filtered["product_name"].astype(str) == product_filter]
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

    # Reset pagination when filter signature changes
    filter_sig = (query, sentiment_filter, product_filter, sort_by, len(filtered))
    if st.session_state.get("exp_last_sig") != filter_sig:
        st.session_state["exp_last_sig"] = filter_sig
        st.session_state["exp_page"] = 1

    # 2. Live Filtered KPI Summary Cards
    pos_filtered = int((filtered["sentiment"] == "Positive").sum())
    neg_filtered = int((filtered["sentiment"] == "Negative").sum())
    labeled_filtered = pos_filtered + neg_filtered
    pos_share = (pos_filtered / labeled_filtered * 100.0) if labeled_filtered > 0 else 0.0
    neg_share = (neg_filtered / labeled_filtered * 100.0) if labeled_filtered > 0 else 0.0

    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        render_kpi_card(
            "Matching Reviews",
            f"{len(filtered):,}",
            f"out of {len(active_df):,} total reviews",
            "search",
            t["accent_primary"],
        )
    with k2:
        render_kpi_card(
            "Positive Matches",
            f"{pos_filtered:,}",
            f"{pos_share:.1f}% of filtered",
            "thumbs_up",
            t["positive"],
        )
    with k3:
        render_kpi_card(
            "Negative Matches",
            f"{neg_filtered:,}",
            f"{neg_share:.1f}% of filtered",
            "thumbs_down",
            t["negative"],
        )
    with k4:
        if has_confidence and filtered["confidence"].notna().any():
            avg_c = filtered["confidence"].dropna().mean() * 100.0
            render_kpi_card("Avg. Confidence", f"{avg_c:.1f}%", "Model probability", "target", t["accent_cyan"])
        elif has_ratings and filtered["rating_value"].notna().any():
            avg_r = filtered["rating_value"].dropna().mean()
            render_kpi_card("Avg. Star Rating", f"{avg_r:.2f} / 5", "Across matching reviews", "target", t["accent_cyan"])
        else:
            avg_w = filtered["word_count"].mean() if not filtered.empty else 0.0
            render_kpi_card("Avg. Length", f"{avg_w:.1f} words", "Across matching reviews", "message", t["accent_cyan"])

    # Live Sentiment Balance Bar + Download Button
    st.markdown('<div style="height:0.65rem;"></div>', unsafe_allow_html=True)
    bar_col, dl_col = st.columns([2.5, 1.0], gap="medium")
    with bar_col:
        st.markdown(
            f"""
            <div style="padding-top:0.3rem;">
                <div class="rs-mono" style="display:flex;justify-content:space-between;font-size:0.75rem;margin-bottom:0.3rem;">
                    <span style="color:var(--rs-positive);">Positive · {pos_share:.1f}%</span>
                    <span style="color:var(--rs-negative);">Negative · {neg_share:.1f}%</span>
                </div>
                <div class="rs-pulse-track" style="height:8px;margin:0;">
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
            "Download Filtered CSV",
            data=csv_bytes,
            file_name="reviewsense_filtered_reviews.csv",
            mime="text/csv",
            width="stretch",
            disabled=filtered.empty,
        )

    if filtered.empty:
        render_empty_state(
            title="No Reviews Match Your Filters",
            description="Try clearing your search keyword, choosing 'All Products', or switching Sentiment to 'All Sentiments'.",
            icon_name="search",
        )
        return

    # 3. Tabs: Review Cards (Uniform 2-Col Grid + Prev/Next Pagination) & Dataset Table
    tab_cards, tab_table = st.tabs(["Review Cards", "Dataset Table"])

    with tab_cards:
        page_size = 10
        total_pages = max(1, (len(filtered) + page_size - 1) // page_size)
        curr_page = int(st.session_state.get("exp_page", 1))
        curr_page = max(1, min(curr_page, total_pages))

        start = (curr_page - 1) * page_size
        end = min(start + page_size, len(filtered))
        page_slice = filtered.iloc[start:end].reset_index(drop=True)

        # Clean website-style pagination bar at top
        p_prev, p_mid, p_next = st.columns([0.9, 2.2, 0.9], gap="small")
        with p_prev:
            if st.button("← Previous", key="exp_prev_btn", type="secondary", width="stretch", disabled=(curr_page <= 1)):
                st.session_state["exp_page"] = curr_page - 1
                st.rerun()
        with p_mid:
            st.markdown(
                f'<div class="rs-mono" style="text-align:center;font-size:0.80rem;color:var(--rs-text-sec);padding-top:0.5rem;">'
                f"Showing <strong>{start + 1:,}–{end:,}</strong> of <strong>{len(filtered):,}</strong> &nbsp;|&nbsp; "
                f"Page <strong>{curr_page}</strong> / {total_pages}</div>",
                unsafe_allow_html=True,
            )
        with p_next:
            if st.button("Next →", key="exp_next_btn", type="secondary", width="stretch", disabled=(curr_page >= total_pages)):
                st.session_state["exp_page"] = curr_page + 1
                st.rerun()

        st.markdown('<div style="height:0.4rem;"></div>', unsafe_allow_html=True)

        # 2-column uniform-height review card grid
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
                        highlight_query=query,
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
