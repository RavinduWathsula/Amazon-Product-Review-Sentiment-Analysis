"""Business Insights page — real customer opinion analytics and word patterns."""

from __future__ import annotations

from typing import Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ml.analytics import (
    compute_dataset_summary,
    compute_review_length_patterns,
    compute_top_words,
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
    """Render business insights derived strictly from the real dataset."""
    t = get_theme_tokens(theme_mode)

    render_page_header(
        title="Business Insights",
        subtitle="Actionable customer voice patterns extracted from your real review dataset.",
        breadcrumb=["ReviewSense AI", "Business Insights"],
    )

    if df is None or df.empty:
        render_empty_state(
            title="No Dataset Available for Business Insights",
            description=(
                "Connect an Amazon product reviews CSV in data/ (or upload one in Model Performance) "
                "to analyze overall sentiment ratios, recurring positive and negative terms, and "
                "customer writing patterns."
            ),
            icon_name="lightbulb",
            hint="All insights are computed directly from your actual dataset",
        )
        return

    summary = compute_dataset_summary(df)
    if summary["labeled_reviews"] == 0:
        render_empty_state(
            title="Sentiment Labels Required",
            description=(
                "The loaded dataset does not have recognizable Positive/Negative labels or 1–5 star ratings. "
                "Run Bulk Review Analysis or add a sentiment/rating column to unlock Business Insights."
            ),
            icon_name="lightbulb",
        )
        return

    pos_pct = summary["positive_pct"]
    neg_pct = summary["negative_pct"]
    if pos_pct >= 65:
        overall_tone = "Mostly Positive"
        tone_color = t["positive"]
    elif neg_pct >= 55:
        overall_tone = "Mostly Negative"
        tone_color = t["negative"]
    else:
        overall_tone = "Mixed / Balanced"
        tone_color = t["accent_cyan"]

    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        render_kpi_card(
            "Overall Sentiment",
            overall_tone,
            f"Based on {summary['labeled_reviews']:,} labeled reviews",
            "lightbulb",
            tone_color,
        )
    with k2:
        render_kpi_card(
            "Positive Share",
            f"{pos_pct:.1f}%",
            f"{summary['positive_reviews']:,} positive reviews",
            "thumbs_up",
            t["positive"],
        )
    with k3:
        render_kpi_card(
            "Negative Share",
            f"{neg_pct:.1f}%",
            f"{summary['negative_reviews']:,} negative reviews",
            "thumbs_down",
            t["negative"],
        )
    with k4:
        render_kpi_card(
            "Avg. Review Length",
            f"{summary['avg_word_count']:.0f} words",
            f"~{summary['avg_char_count']:.0f} characters per review",
            "message",
            t["accent_primary"],
        )

    st.markdown('<div style="height:1rem;"></div>', unsafe_allow_html=True)

    # Top Positive & Negative Words
    w_left, w_right = st.columns(2, gap="medium")

    with w_left:
        render_section_heading(
            "Common Positive Words",
            "Most frequent meaningful terms appearing in positive reviews",
            "thumbs_up",
        )
        pos_words = compute_top_words(df, "Positive", top_n=12)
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
        else:
            st.info("No positive reviews available for keyword extraction.")

    with w_right:
        render_section_heading(
            "Common Negative Words",
            "Most frequent meaningful terms appearing in negative reviews",
            "thumbs_down",
        )
        neg_words = compute_top_words(df, "Negative", top_n=12)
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
        else:
            st.info("No negative reviews available for keyword extraction.")

    # Review Patterns
    st.markdown('<div style="height:0.6rem;"></div>', unsafe_allow_html=True)
    render_section_heading(
        "Review Patterns by Sentiment",
        "Comparison of customer review length and verbosity across Positive vs. Negative feedback",
        "activity",
    )

    length_stats = compute_review_length_patterns(df)
    if not length_stats.empty:
        p1, p2 = st.columns([1.1, 1.3], gap="medium")
        with p1:
            fig_len = go.Figure(
                go.Bar(
                    x=length_stats["sentiment"],
                    y=length_stats["avg_words"],
                    marker_color=[
                        t["positive"] if s == "Positive" else t["negative"]
                        for s in length_stats["sentiment"]
                    ],
                    text=[f"{v:.1f} words" for v in length_stats["avg_words"]],
                    textposition="outside",
                )
            )
            fig_len.update_layout(yaxis_title="Average Word Count")
            apply_plotly_theme(fig_len, theme_mode, height=280)
            st.plotly_chart(fig_len, use_container_width=True, config={"displayModeBar": False})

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

    # Analytical Disclaimer (explicitly required)
    st.markdown('<div style="height:0.8rem;"></div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="rs-disclaimer">
            <strong>Analytical Note:</strong> Customer sentiment reflects how reviewers express their
            experiences in text (such as shipping, expectations, or specific features), and should be
            used alongside return rates, verified purchase context, pricing, and technical quality
            metrics. <strong>Sentiment alone does not prove that a product is objectively good or bad.</strong>
        </div>
        """,
        unsafe_allow_html=True,
    )
