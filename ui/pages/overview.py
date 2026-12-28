"""Overview Dashboard page for ReviewSense AI."""

from __future__ import annotations

import html
from typing import Any, Dict, List, Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ml.analytics import (
    compute_dataset_summary,
    compute_product_sentiment,
    compute_sentiment_trend,
)
from ml.model_manager import ModelManager
from ui.components import (
    render_empty_state,
    render_kpi_card,
    render_page_header,
    render_section_heading,
    render_sentiment_badge,
)
from ui.styles import apply_plotly_theme, get_theme_tokens


def render_overview_page(
    df: Optional[pd.DataFrame],
    model_manager: ModelManager,
    activity_log: List[Dict[str, Any]],
    theme_mode: str = "dark",
) -> None:
    """Render the executive Overview Dashboard."""
    t = get_theme_tokens(theme_mode)

    render_page_header(
        title="Welcome back to ReviewSense AI",
        subtitle="Your customer sentiment intelligence center.",
        breadcrumb=["ReviewSense AI", "Overview"],
    )

    # Compute real KPI values (never fabricate numbers)
    summary = compute_dataset_summary(df) if df is not None and not df.empty else None
    metrics = model_manager.metrics if model_manager.metrics else None

    session_analyzed = sum(int(item.get("count", 1)) for item in activity_log)
    total_val = (
        f"{summary['total_reviews']:,}"
        if summary is not None
        else (f"{session_analyzed:,}" if session_analyzed > 0 else "—")
    )
    total_sub = (
        "Loaded from project dataset"
        if summary is not None
        else ("Analyzed in this session" if session_analyzed > 0 else "No dataset loaded yet")
    )

    pos_val = f"{summary['positive_reviews']:,}" if summary is not None else "—"
    pos_sub = (
        f"{summary['positive_pct']:.1f}% of labeled reviews"
        if summary is not None and summary["labeled_reviews"] > 0
        else "Awaiting labeled reviews"
    )

    neg_val = f"{summary['negative_reviews']:,}" if summary is not None else "—"
    neg_sub = (
        f"{summary['negative_pct']:.1f}% of labeled reviews"
        if summary is not None and summary["labeled_reviews"] > 0
        else "Awaiting labeled reviews"
    )

    if metrics and "accuracy" in metrics:
        acc_val = f"{metrics['accuracy'] * 100:.2f}%"
        acc_sub = f"Evaluated on {metrics.get('test_samples', 0):,} test samples"
    elif model_manager.is_ready:
        acc_val = "Ready"
        acc_sub = f"{model_manager.model_name} (metrics.json not found)"
    else:
        acc_val = "—"
        acc_sub = "No trained model loaded yet"

    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        render_kpi_card("Total Reviews Analyzed", total_val, total_sub, "message", t["accent_primary"])
    with k2:
        render_kpi_card("Positive Reviews", pos_val, pos_sub, "thumbs_up", t["positive"])
    with k3:
        render_kpi_card("Negative Reviews", neg_val, neg_sub, "thumbs_down", t["negative"])
    with k4:
        render_kpi_card("Model Accuracy", acc_val, acc_sub, "target", t["accent_cyan"])

    st.markdown('<div style="height:1.1rem;"></div>', unsafe_allow_html=True)

    # Empty state if no dataset is loaded yet
    if summary is None or summary["labeled_reviews"] == 0:
        render_empty_state(
            title="Connect Your Amazon Reviews Dataset to Unlock Live Analytics",
            description=(
                "Place your Amazon product reviews CSV inside the data/ folder (or upload a CSV in "
                "Model Performance to train a real Scikit-learn model). All charts on this dashboard "
                "are generated strictly from your actual dataset — never simulated data."
            ),
            icon_name="database",
            hint="Drop a .csv into data/ or train a model from Model Performance",
        )
    else:
        # Row 1: Sentiment Distribution + Sentiment Trend
        c_left, c_right = st.columns([1, 1.45], gap="medium")

        with c_left:
            render_section_heading(
                "Sentiment Distribution",
                "Positive vs. Negative review breakdown",
                "activity",
            )
            fig_donut = go.Figure(
                data=[
                    go.Pie(
                        labels=["Positive", "Negative"],
                        values=[summary["positive_reviews"], summary["negative_reviews"]],
                        hole=0.62,
                        marker=dict(colors=[t["positive"], t["negative"]]),
                        textinfo="percent+label",
                        textfont=dict(size=13),
                        hovertemplate="<b>%{label}</b><br>Reviews: %{value:,}<br>Share: %{percent}<extra></extra>",
                    )
                ]
            )
            fig_donut.add_annotation(
                text=f"<b>{summary['labeled_reviews']:,}</b><br><span style='font-size:11px;'>Labeled</span>",
                x=0.5,
                y=0.5,
                showarrow=False,
                font=dict(size=16, color=t["text_primary"]),
            )
            apply_plotly_theme(fig_donut, theme_mode, height=320)
            st.plotly_chart(fig_donut, use_container_width=True, config={"displayModeBar": False})

        with c_right:
            trend_df, trend_mode = compute_sentiment_trend(df)
            trend_sub = (
                "Monthly Positive vs. Negative review volume"
                if trend_mode == "date"
                else "Sequential batch sentiment trajectory across dataset"
            )
            render_section_heading("Sentiment Trend", trend_sub, "activity")
            if not trend_df.empty:
                fig_trend = go.Figure()
                fig_trend.add_trace(
                    go.Scatter(
                        x=trend_df["period"],
                        y=trend_df["Positive"],
                        name="Positive",
                        mode="lines+markers",
                        line=dict(color=t["positive"], width=2.8),
                        fill="tozeroy",
                        fillcolor="rgba(34, 197, 94, 0.12)",
                    )
                )
                fig_trend.add_trace(
                    go.Scatter(
                        x=trend_df["period"],
                        y=trend_df["Negative"],
                        name="Negative",
                        mode="lines+markers",
                        line=dict(color=t["negative"], width=2.8),
                        fill="tozeroy",
                        fillcolor="rgba(244, 63, 94, 0.10)",
                    )
                )
                apply_plotly_theme(fig_trend, theme_mode, height=320)
                st.plotly_chart(fig_trend, use_container_width=True, config={"displayModeBar": False})
            else:
                render_empty_state(
                    title="Insufficient Trend Data",
                    description="Not enough labeled reviews to compute a sentiment trend.",
                    icon_name="activity",
                )

        # Row 2: Product Breakdown (if supported) + Recent Review Analysis
        product_df = compute_product_sentiment(df, top_n=8)
        if not product_df.empty:
            st.markdown('<div style="height:0.6rem;"></div>', unsafe_allow_html=True)
            render_section_heading(
                "Sentiment Distribution by Product",
                "Top products ranked by review volume",
                "database",
            )
            fig_prod = go.Figure()
            fig_prod.add_trace(
                go.Bar(
                    y=product_df["product_name"].astype(str).str.slice(0, 36),
                    x=product_df["Positive"],
                    name="Positive",
                    orientation="h",
                    marker_color=t["positive"],
                )
            )
            fig_prod.add_trace(
                go.Bar(
                    y=product_df["product_name"].astype(str).str.slice(0, 36),
                    x=product_df["Negative"],
                    name="Negative",
                    orientation="h",
                    marker_color=t["negative"],
                )
            )
            fig_prod.update_layout(barmode="stack")
            apply_plotly_theme(fig_prod, theme_mode, height=340)
            st.plotly_chart(fig_prod, use_container_width=True, config={"displayModeBar": False})

        # Recent Review Analysis Preview
        st.markdown('<div style="height:0.6rem;"></div>', unsafe_allow_html=True)
        render_section_heading(
            "Recent Review Analysis",
            "Latest customer reviews from your dataset",
            "message",
        )
        recent_cols = ["review_text", "sentiment", "word_count"]
        if "product_name" in df.columns and df["product_name"].notna().any():
            recent_cols.insert(1, "product_name")
        if "rating_value" in df.columns and df["rating_value"].notna().any():
            recent_cols.append("rating_value")
        preview = df[recent_cols].head(8).rename(
            columns={
                "review_text": "Review",
                "product_name": "Product",
                "sentiment": "Sentiment",
                "word_count": "Words",
                "rating_value": "Rating",
            }
        )
        st.dataframe(preview, use_container_width=True, hide_index=True)

    # Recent Activity Section (session-level inference & training history)
    st.markdown('<div style="height:0.9rem;"></div>', unsafe_allow_html=True)
    render_section_heading(
        "Recent Activity",
        "Real-time predictions, bulk jobs, and model events in this session",
        "activity",
    )
    if not activity_log:
        st.markdown(
            """
            <div class="rs-card" style="text-align:center;color:var(--rs-text-sec);font-size:0.88rem;">
                No session activity recorded yet. Run a prediction in <strong>AI Review Analyzer</strong>,
                upload a CSV in <strong>Bulk Review Analysis</strong>, or train a model in
                <strong>Model Performance</strong>.
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        for entry in reversed(activity_log[-6:]):
            badge = render_sentiment_badge(entry.get("sentiment")) if entry.get("sentiment") else (
                '<span class="rs-badge rs-badge-accent">Event</span>'
            )
            title = html.escape(str(entry.get("title", "Analysis Event")))
            detail = html.escape(str(entry.get("detail", "")))
            ts = html.escape(str(entry.get("timestamp", "")))
            st.markdown(
                f"""
                <div class="rs-activity-item">
                    <div>
                        <div style="font-weight:600;font-size:0.88rem;color:var(--rs-text);">{title}</div>
                        <div style="font-size:0.80rem;color:var(--rs-text-sec);margin-top:0.18rem;">{detail}</div>
                    </div>
                    <div style="text-align:right;flex-shrink:0;">
                        {badge}
                        <div style="font-size:0.72rem;color:var(--rs-text-muted);margin-top:0.3rem;">{ts}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
