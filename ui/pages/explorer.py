"""Sentiment Explorer page for searching, filtering, and exporting reviews."""

from __future__ import annotations

from typing import Optional

import pandas as pd
import streamlit as st

from ui.components import (
    render_empty_state,
    render_page_header,
    render_review_card,
    render_section_heading,
)


def render_explorer_page(df: Optional[pd.DataFrame]) -> None:
    """Render the interactive Sentiment Explorer page."""
    render_page_header(
        title="Sentiment Explorer",
        subtitle="Search, filter, sort, and inspect customer reviews with sentiment labels.",
        breadcrumb=["ReviewSense AI", "Sentiment Explorer"],
    )

    if df is None or df.empty:
        render_empty_state(
            title="No Reviews Dataset Available to Explore",
            description=(
                "Place your Amazon product reviews CSV inside the data/ directory to unlock full-text "
                "search, sentiment filtering, review cards, and CSV export."
            ),
            icon_name="search",
            hint="Supported columns: review text, sentiment or star rating, product, and date",
        )
        return

    # Filter controls bar
    f1, f2, f3 = st.columns([2.2, 1.0, 1.1], gap="small")
    with f1:
        query = st.text_input(
            "Search reviews",
            placeholder="Search by keyword, phrase, or product...",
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
        if "review_date" in df.columns and df["review_date"].notna().any():
            sort_options.insert(1, "Newest First")
        if "rating_value" in df.columns and df["rating_value"].notna().any():
            sort_options.append("Highest Rating")
            sort_options.append("Lowest Rating")
        sort_by = st.selectbox(
            "Sort reviews",
            options=sort_options,
            label_visibility="collapsed",
        )

    filtered = df.copy()
    if sentiment_filter != "All Sentiments":
        filtered = filtered[filtered["sentiment"] == sentiment_filter]

    if query.strip():
        q = query.strip()
        text_match = filtered["review_text"].str.contains(q, case=False, na=False)
        if "product_name" in filtered.columns and filtered["product_name"].notna().any():
            prod_match = filtered["product_name"].astype(str).str.contains(q, case=False, na=False)
            filtered = filtered[text_match | prod_match]
        else:
            filtered = filtered[text_match]

    if sort_by == "Newest First" and "review_date" in filtered.columns:
        filtered = filtered.sort_values("review_date", ascending=False, na_position="last")
    elif sort_by == "Longest First":
        filtered = filtered.sort_values("word_count", ascending=False)
    elif sort_by == "Shortest First":
        filtered = filtered.sort_values("word_count", ascending=True)
    elif sort_by == "Highest Rating" and "rating_value" in filtered.columns:
        filtered = filtered.sort_values("rating_value", ascending=False, na_position="last")
    elif sort_by == "Lowest Rating" and "rating_value" in filtered.columns:
        filtered = filtered.sort_values("rating_value", ascending=True, na_position="last")

    # Summary + Export Row
    info_col, dl_col = st.columns([2.2, 1.0], gap="small")
    with info_col:
        st.markdown(
            f'<div style="font-size:0.86rem;color:var(--rs-text-sec);padding-top:0.45rem;">'
            f"Showing <strong style='color:var(--rs-text);'>{len(filtered):,}</strong> of "
            f"<strong style='color:var(--rs-text);'>{len(df):,}</strong> reviews"
            f"</div>",
            unsafe_allow_html=True,
        )
    with dl_col:
        export_cols = [
            c for c in ["review_text", "sentiment", "product_name", "rating_value", "review_date", "word_count"]
            if c in filtered.columns and filtered[c].notna().any()
        ]
        csv_bytes = filtered[export_cols].to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Filtered CSV",
            data=csv_bytes,
            file_name="reviewsense_filtered_reviews.csv",
            mime="text/csv",
            use_container_width=True,
            disabled=filtered.empty,
        )

    if filtered.empty:
        render_empty_state(
            title="No Matching Reviews",
            description="Try broadening your search keyword or switching the sentiment filter.",
            icon_name="search",
        )
        return

    tab_cards, tab_table = st.tabs(["Review Cards", "Dataset Table"])

    with tab_cards:
        page_size = 12
        total_pages = max(1, (len(filtered) + page_size - 1) // page_size)
        page_num = 1
        if total_pages > 1:
            p_left, p_right = st.columns([1.2, 3])
            with p_left:
                page_num = st.number_input(
                    f"Page (1–{total_pages})",
                    min_value=1,
                    max_value=total_pages,
                    value=1,
                    step=1,
                )

        start = (page_num - 1) * page_size
        page_slice = filtered.iloc[start : start + page_size]

        for _, row in page_slice.iterrows():
            date_val = row.get("review_date")
            date_str = date_val.strftime("%Y-%m-%d") if pd.notna(date_val) else None
            prod_val = row.get("product_name")
            prod_str = str(prod_val) if pd.notna(prod_val) and str(prod_val).strip() else None
            rating_val = row.get("rating_value")
            render_review_card(
                review_text=str(row["review_text"]),
                sentiment=row.get("sentiment"),
                product=prod_str,
                date_str=date_str,
                rating=float(rating_val) if pd.notna(rating_val) else None,
                word_count=int(row["word_count"]),
            )

    with tab_table:
        render_section_heading("Structured Dataset View", "Sortable tabular view of filtered reviews", "database")
        display_cols = [
            c for c in ["review_text", "sentiment", "product_name", "rating_value", "review_date", "word_count"]
            if c in filtered.columns and filtered[c].notna().any()
        ]
        display_df = filtered[display_cols].head(500).rename(
            columns={
                "review_text": "Review",
                "sentiment": "Sentiment",
                "product_name": "Product",
                "rating_value": "Rating",
                "review_date": "Date",
                "word_count": "Words",
            }
        )
        st.dataframe(display_df, use_container_width=True, hide_index=True, height=460)
