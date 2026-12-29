"""Business Insights page — real customer opinion analytics via src/insights.py."""

from __future__ import annotations

from typing import Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ml.analytics import compute_dataset_summary, compute_review_length_patterns
from src.insights import (
    INSIGHTS_LIMITATION_NOTE,
    get_common_words,
    get_sentiment_distribution,
)
from ui.components import (
    render_empty_state,
    render_kpi_card,
    render_page_header,
    render_section_heading,
)
from ui.styles import apply_plotly_theme, get_theme_tokens


def render_business_insights_page(
    df: Optional[pd.DataFrame],
    theme_mode: str = "dark",
) -> None:
    """Render visual business insights derived strictly from the real dataset."""
    t = get_theme_tokens(theme_mode)

    render_page_header(
        title="Business Insights",
        subtitle="Visual customer opinion patterns extracted strictly from your real Amazon review dataset.",
        breadcrumb=["ReviewSense AI", "Business Insights"],
    )

    if df is None or df.empty:
        render_empty_state(
            title="No Dataset Available for Business Insights",
            description=(
                "Place your Amazon product reviews CSV inside data/raw/ and run python main.py "
                "(or upload a labeled CSV in Model Performance) to generate real sentiment ratios, "
                "frequent positive/negative words, and customer opinion patterns."
            ),
            icon_name="lightbulb",
            hint="All charts and statistics are computed exclusively from actual dataset records",
        )
        return

    dist = get_sentiment_distribution(df, sentiment_col="sentiment")
    summary = compute_dataset_summary(df)

    if dist["labeled_reviews"] == 0:
        render_empty_state(
            title="Sentiment Labels Required",
            description=(
                "The loaded dataset does not contain Positive/Negative labels or 1–5 star ratings. "
                "Run python main.py or Bulk Analysis to generate labeled reviews for Business Insights."
            ),
            icon_name="lightbulb",
        )
        return

    pos_pct = dist["positive_percentage"]
    neg_pct = dist["negative_percentage"]
    if pos_pct >= 65.0:
        overall_tone = "Mostly Positive"
        tone_color = t["positive"]
    elif neg_pct >= 55.0:
        overall_tone = "Mostly Negative"
        tone_color = t["negative"]
    else:
        overall_tone = "Mixed / Balanced"
        tone_color = t["accent_cyan"]

    # 1. KPI Summary Row
    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        render_kpi_card(
            "Overall Sentiment",
            overall_tone,
            f"From {dist['labeled_reviews']:,} labeled reviews",
            "lightbulb",
            tone_color,
        )
    with k2:
        render_kpi_card(
            "Positive Percentage",
            f"{pos_pct:.1f}%",
            f"{dist['positive_count']:,} positive reviews",
            "thumbs_up",
            t["positive"],
        )
    with k3:
        render_kpi_card(
            "Negative Percentage",
            f"{neg_pct:.1f}%",
            f"{dist['negative_count']:,} negative reviews",
            "thumbs_down",
            t["negative"],
        )
    with k4:
        render_kpi_card(
            "Total Reviews",
            f"{dist['total_reviews']:,}",
            f"Avg. {summary['avg_word_count']:.0f} words per review",
            "message",
            t["accent_primary"],
        )

    st.markdown('<div style="height:1rem;"></div>', unsafe_allow_html=True)

    # 2. Overall Sentiment Distribution + Review Dataset Summary
    d_left, d_right = st.columns([1.15, 1.15], gap="medium")

    with d_left:
        render_section_heading(
            "Overall Sentiment Distribution",
            "Share of Positive vs. Negative reviews across the processed dataset",
            "activity",
        )
        fig_dist = go.Figure(
            data=[
                go.Pie(
                    labels=["Positive", "Negative"],
                    values=[dist["positive_count"], dist["negative_count"]],
                    hole=0.62,
                    marker=dict(colors=[t["positive"], t["negative"]]),
                    textinfo="percent+label",
                    hovertemplate="<b>%{label}</b><br>Reviews: %{value:,}<br>Share: %{percent}<extra></extra>",
                )
            ]
        )
        fig_dist.add_annotation(
            text=f"<b>{dist['labeled_reviews']:,}</b><br><span style='font-size:11px;'>Labeled</span>",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=15, color=t["text_primary"]),
        )
        apply_plotly_theme(fig_dist, theme_mode, height=300)
        st.plotly_chart(fig_dist, use_container_width=True, config={"displayModeBar": False})
        st.caption(
            "What this shows: The overall balance between positive and negative customer expressions "
            "after excluding neutral 3-star ratings from binary sentiment modeling."
        )

    with d_right:
        render_section_heading(
            "Review Dataset Summary",
            "Key structural statistics computed directly from the active dataset",
            "database",
        )
        unlabeled_n = max(0, dist["total_reviews"] - dist["labeled_reviews"])
        products_str = f"{summary['unique_products']:,}" if summary["unique_products"] > 0 else "Not present in dataset"
        st.markdown(
            f"""
            <div class="rs-card" style="font-size:0.88rem;color:var(--rs-text-sec);line-height:1.9;">
                <div><strong>Total Reviews Loaded:</strong> <span style="color:var(--rs-text);">{dist['total_reviews']:,}</span></div>
                <div><strong>Binary Labeled Reviews:</strong> <span style="color:var(--rs-text);">{dist['labeled_reviews']:,}</span> ({unlabeled_n:,} unlabeled/neutral)</div>
                <div><strong>Positive Share:</strong> <span style="color:var(--rs-positive);font-weight:600;">{pos_pct:.2f}%</span> ({dist['positive_count']:,} reviews)</div>
                <div><strong>Negative Share:</strong> <span style="color:var(--rs-negative);font-weight:600;">{neg_pct:.2f}%</span> ({dist['negative_count']:,} reviews)</div>
                <div><strong>Average Review Length:</strong> {summary['avg_word_count']:.1f} words ({summary['avg_char_count']:.0f} characters)</div>
                <div><strong>Unique Products:</strong> {products_str}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption(
            "What this shows: Actual record volume, class balance, and typical review length in your dataset."
        )

    st.markdown('<div style="height:0.75rem;"></div>', unsafe_allow_html=True)

    # 3. Common Positive & Negative Words (powered by src/insights.py)
    text_col = "cleaned_review" if "cleaned_review" in df.columns else (
        "clean_text" if "clean_text" in df.columns else "review_text"
    )
    w_left, w_right = st.columns(2, gap="medium")

    with w_left:
        render_section_heading(
            "Common Positive Words",
            "Most frequent meaningful terms appearing in positive reviews",
            "thumbs_up",
        )
        pos_words = get_common_words(df, "Positive", text_col=text_col, sentiment_col="sentiment", top_n=12)
        if not pos_words.empty:
            pos_plot = pos_words.iloc[::-1]
            fig_pos = go.Figure(
                go.Bar(
                    x=pos_plot["count"],
                    y=pos_plot["word"],
                    orientation="h",
                    marker_color=t["positive"],
                    hovertemplate="<b>%{y}</b>: %{x:,} occurrences<extra></extra>",
                )
            )
            apply_plotly_theme(fig_pos, theme_mode, height=340)
            st.plotly_chart(fig_pos, use_container_width=True, config={"displayModeBar": False})
            st.caption(
                "What this shows: Words that recur most often in positive reviews after filtering common stopwords."
            )
        else:
            st.info("No positive reviews available for keyword extraction.")

    with w_right:
        render_section_heading(
            "Common Negative Words",
            "Most frequent meaningful terms appearing in negative reviews",
            "thumbs_down",
        )
        neg_words = get_common_words(df, "Negative", text_col=text_col, sentiment_col="sentiment", top_n=12)
        if not neg_words.empty:
            neg_plot = neg_words.iloc[::-1]
            fig_neg = go.Figure(
                go.Bar(
                    x=neg_plot["count"],
                    y=neg_plot["word"],
                    orientation="h",
                    marker_color=t["negative"],
                    hovertemplate="<b>%{y}</b>: %{x:,} occurrences<extra></extra>",
                )
            )
            apply_plotly_theme(fig_neg, theme_mode, height=340)
            st.plotly_chart(fig_neg, use_container_width=True, config={"displayModeBar": False})
            st.caption(
                "What this shows: Words that recur most often in negative reviews — helpful for spotting recurring friction themes."
            )
        else:
            st.info("No negative reviews available for keyword extraction.")

    # 4. Customer Opinion Patterns
    st.markdown('<div style="height:0.65rem;"></div>', unsafe_allow_html=True)
    render_section_heading(
        "Customer Opinion Patterns",
        "Comparison of customer verbosity and review length across Positive vs. Negative feedback",
        "activity",
    )

    length_stats = compute_review_length_patterns(df)
    if not length_stats.empty:
        p1, p2 = st.columns([1.15, 1.25], gap="medium")
        with p1:
            fig_len = go.Figure()
            fig_len.add_trace(
                go.Bar(
                    name="Average Words",
                    x=length_stats["sentiment"],
                    y=length_stats["avg_words"].round(1),
                    marker_color=[
                        t["positive"] if s == "Positive" else t["negative"]
                        for s in length_stats["sentiment"]
                    ],
                    text=[f"{v:.1f} words" for v in length_stats["avg_words"]],
                    textposition="outside",
                )
            )
            fig_len.add_trace(
                go.Bar(
                    name="Median Words",
                    x=length_stats["sentiment"],
                    y=length_stats["median_words"].round(1),
                    marker_color=t["accent_cyan"],
                    text=[f"{v:.1f} words" for v in length_stats["median_words"]],
                    textposition="outside",
                )
            )
            fig_len.update_layout(barmode="group", yaxis_title="Word Count")
            apply_plotly_theme(fig_len, theme_mode, height=290)
            st.plotly_chart(fig_len, use_container_width=True, config={"displayModeBar": False})
            st.caption(
                "What this shows: Customers often write different lengths when praising vs. reporting issues; "
                "comparing mean and median reveals whether long outliers skew the average."
            )

        with p2:
            pretty_stats = length_stats.rename(
                columns={
                    "sentiment": "Sentiment",
                    "review_count": "Reviews",
                    "avg_words": "Avg. Words",
                    "median_words": "Median Words",
                    "avg_chars": "Avg. Characters",
                }
            )
            pretty_stats["Avg. Words"] = pretty_stats["Avg. Words"].round(1)
            pretty_stats["Median Words"] = pretty_stats["Median Words"].round(1)
            pretty_stats["Avg. Characters"] = pretty_stats["Avg. Characters"].round(1)
            st.dataframe(pretty_stats, use_container_width=True, hide_index=True)

    # 5. Explicit Analytical Limitations Disclaimer
    st.markdown('<div style="height:0.85rem;"></div>', unsafe_allow_html=True)
    st.markdown(
        f"""
        <div class="rs-disclaimer">
            <strong>Analytical Scope &amp; Limitations:</strong> {INSIGHTS_LIMITATION_NOTE}
            Automated sentiment analysis cannot capture every aspect of a customer's opinion —
            including sarcasm, mixed feature trade-offs, shipping vs. product distinctions, or
            unstated buyer expectations — and should always be interpreted alongside qualitative review reading.
        </div>
        """,
        unsafe_allow_html=True,
    )
