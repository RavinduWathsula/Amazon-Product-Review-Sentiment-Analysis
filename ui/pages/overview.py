"""Overview Dashboard page for ReviewSense AI."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ml.analytics import (
    compute_dataset_summary,
    compute_review_length_patterns,
    compute_sentiment_trend,
    compute_top_words,
)
from ml.model_manager import ModelManager
from ui.components import (
    render_empty_state,
    render_kpi_card,
    render_page_header,
    render_section_heading,
    render_sentiment_badge,
)
from ui.icons import render_icon
from ui.styles import apply_plotly_theme, get_theme_tokens


def render_overview_page(
    df: Optional[pd.DataFrame],
    model_manager: ModelManager,
    activity_log: List[Dict[str, Any]],
    theme_mode: str = "dark",
    dataset_path: Optional[Path] = None,
    schema: Optional[Dict[str, Optional[str]]] = None,
    on_navigate: Optional[Callable[[str], None]] = None,
) -> None:
    """Render the executive Overview Dashboard connected strictly to real data & metrics."""
    t = get_theme_tokens(theme_mode)

    render_page_header(
        title="Welcome to ReviewSense AI",
        subtitle="Your customer sentiment intelligence center.",
        breadcrumb=["ReviewSense AI", "Overview"],
    )

    # 1. KPI Cards (actual dataset + real evaluation metrics only)
    summary = compute_dataset_summary(df) if df is not None and not df.empty else None
    metrics = model_manager.metrics if model_manager.metrics else None

    total_val = f"{summary['total_reviews']:,}" if summary is not None else "—"
    total_sub = (
        f"{summary['labeled_reviews']:,} labeled reviews"
        if summary is not None
        else "No dataset loaded yet"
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
        acc_sub = f"{model_manager.model_name} (run evaluation for score)"
    else:
        acc_val = "—"
        acc_sub = "No trained model loaded yet"

    k1, k2, k3, k4 = st.columns(4, gap="medium")
    with k1:
        render_kpi_card("Total Reviews", total_val, total_sub, "message", t["accent_primary"])
    with k2:
        render_kpi_card("Positive Reviews", pos_val, pos_sub, "thumbs_up", t["positive"])
    with k3:
        render_kpi_card("Negative Reviews", neg_val, neg_sub, "thumbs_down", t["negative"])
    with k4:
        render_kpi_card("Model Accuracy", acc_val, acc_sub, "target", t["accent_cyan"])

    st.markdown('<div style="height:1rem;"></div>', unsafe_allow_html=True)

    # 2. Quick Navigation Cards
    render_section_heading(
        "Quick Navigation",
        "Jump directly into core ReviewSense AI workflows",
        "sparkles",
    )
    quick_items = [
        (
            "AI Review Analyzer",
            "Classify an individual customer review in real time with confidence.",
            "sparkles",
            t["accent_primary"],
        ),
        (
            "Bulk Analysis",
            "Upload a CSV file to predict sentiment across thousands of reviews.",
            "upload",
            t["accent_cyan"],
        ),
        (
            "Sentiment Explorer",
            "Search, filter, sort, and export labeled customer reviews.",
            "search",
            t["positive"],
        ),
        (
            "Model Performance",
            "Inspect real Scikit-learn metrics, confusion matrix, and training.",
            "gauge",
            t["accent_secondary"],
        ),
    ]
    q_cols = st.columns(4, gap="medium")
    for col, (page_name, desc, icon_name, accent) in zip(q_cols, quick_items):
        with col:
            icon_svg = render_icon(icon_name, size=18, color=accent)
            st.markdown(
                f"""
                <div class="rs-card" style="padding:1rem 1.1rem;margin-bottom:0.45rem;min-height:112px;">
                    <div style="display:flex;align-items:center;gap:0.55rem;margin-bottom:0.45rem;">
                        <div style="width:32px;height:32px;border-radius:9px;background:{accent}1F;
                                    border:1px solid {accent}44;display:flex;align-items:center;justify-content:center;">
                            {icon_svg}
                        </div>
                        <span style="font-weight:700;font-size:0.92rem;color:var(--rs-text);">{html.escape(page_name)}</span>
                    </div>
                    <div style="font-size:0.80rem;color:var(--rs-text-sec);line-height:1.45;">{html.escape(desc)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button(
                f"Open {page_name}",
                key=f"quick_nav_{page_name}",
                type="secondary",
                use_container_width=True,
            ):
                if on_navigate is not None:
                    on_navigate(page_name)

    st.markdown('<div style="height:1rem;"></div>', unsafe_allow_html=True)

    # 3. Interactive Analytics Charts (strictly from real dataset)
    if summary is None or summary["labeled_reviews"] == 0:
        render_empty_state(
            title="Connect Your Amazon Reviews Dataset to Unlock Live Analytics",
            description=(
                "Place your Amazon product reviews CSV inside data/raw/ and run python main.py "
                "(or upload a CSV in Model Performance). All charts on this dashboard are generated "
                "exclusively from your real dataset — never simulated data."
            ),
            icon_name="database",
            hint="Run python main.py or drop a labeled CSV into data/",
        )
    else:
        # Row 1: Chart 1 (Positive vs Negative Distribution) + Chart 2 (Sentiment Distribution / Trend)
        c1, c2 = st.columns([1, 1.4], gap="medium")

        with c1:
            render_section_heading(
                "Positive vs. Negative Distribution",
                "Proportion of labeled customer sentiment",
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

        with c2:
            trend_df, trend_mode = compute_sentiment_trend(df)
            trend_sub = (
                "Sentiment volume over time (monthly)"
                if trend_mode == "date"
                else "Sentiment volume across dataset sequence batches"
            )
            render_section_heading("Sentiment Distribution Chart", trend_sub, "activity")
            if not trend_df.empty:
                fig_dist = go.Figure()
                fig_dist.add_trace(
                    go.Bar(
                        x=trend_df["period"],
                        y=trend_df["Positive"],
                        name="Positive",
                        marker_color=t["positive"],
                    )
                )
                fig_dist.add_trace(
                    go.Bar(
                        x=trend_df["period"],
                        y=trend_df["Negative"],
                        name="Negative",
                        marker_color=t["negative"],
                    )
                )
                fig_dist.update_layout(barmode="group", yaxis_title="Reviews")
                apply_plotly_theme(fig_dist, theme_mode, height=320)
                st.plotly_chart(fig_dist, use_container_width=True, config={"displayModeBar": False})
            else:
                render_empty_state(
                    title="Not Enough Reviews for Distribution Chart",
                    description="Add more labeled reviews to visualize sentiment distribution.",
                    icon_name="activity",
                )

        # Row 2: Chart 3 (Review Analysis Summary)
        st.markdown('<div style="height:0.65rem;"></div>', unsafe_allow_html=True)
        render_section_heading(
            "Review Analysis Summary",
            "Comparison of customer review length and verbosity by sentiment",
            "message",
        )
        length_df = compute_review_length_patterns(df)
        if not length_df.empty:
            s_left, s_right = st.columns([1.2, 1.1], gap="medium")
            with s_left:
                fig_len = go.Figure()
                fig_len.add_trace(
                    go.Bar(
                        name="Average Words",
                        x=length_df["sentiment"],
                        y=length_df["avg_words"].round(1),
                        marker_color=[
                            t["positive"] if s == "Positive" else t["negative"]
                            for s in length_df["sentiment"]
                        ],
                        text=[f"{v:.1f}" for v in length_df["avg_words"]],
                        textposition="outside",
                    )
                )
                fig_len.add_trace(
                    go.Bar(
                        name="Median Words",
                        x=length_df["sentiment"],
                        y=length_df["median_words"].round(1),
                        marker_color=t["accent_cyan"],
                        text=[f"{v:.1f}" for v in length_df["median_words"]],
                        textposition="outside",
                    )
                )
                fig_len.update_layout(barmode="group", yaxis_title="Word Count")
                apply_plotly_theme(fig_len, theme_mode, height=290)
                st.plotly_chart(fig_len, use_container_width=True, config={"displayModeBar": False})

            with s_right:
                summary_tbl = length_df.rename(
                    columns={
                        "sentiment": "Sentiment",
                        "review_count": "Reviews",
                        "avg_words": "Avg. Words",
                        "median_words": "Median Words",
                        "avg_chars": "Avg. Chars",
                    }
                )
                summary_tbl["Avg. Words"] = summary_tbl["Avg. Words"].round(1)
                summary_tbl["Median Words"] = summary_tbl["Median Words"].round(1)
                summary_tbl["Avg. Chars"] = summary_tbl["Avg. Chars"].round(1)
                st.dataframe(summary_tbl, use_container_width=True, hide_index=True)

        # Row 3: Chart 4 (Most Common Positive & Negative Words)
        st.markdown('<div style="height:0.65rem;"></div>', unsafe_allow_html=True)
        w_left, w_right = st.columns(2, gap="medium")
        with w_left:
            render_section_heading(
                "Most Common Positive Words",
                "Frequent meaningful terms in positive reviews",
                "thumbs_up",
            )
            pos_words = compute_top_words(df, "Positive", top_n=10)
            if not pos_words.empty:
                pos_plot = pos_words.iloc[::-1]
                fig_pw = go.Figure(
                    go.Bar(
                        x=pos_plot["count"],
                        y=pos_plot["word"],
                        orientation="h",
                        marker_color=t["positive"],
                        hovertemplate="<b>%{y}</b>: %{x:,} occurrences<extra></extra>",
                    )
                )
                apply_plotly_theme(fig_pw, theme_mode, height=300)
                st.plotly_chart(fig_pw, use_container_width=True, config={"displayModeBar": False})
            else:
                st.info("No positive review terms available yet.")

        with w_right:
            render_section_heading(
                "Most Common Negative Words",
                "Frequent meaningful terms in negative reviews",
                "thumbs_down",
            )
            neg_words = compute_top_words(df, "Negative", top_n=10)
            if not neg_words.empty:
                neg_plot = neg_words.iloc[::-1]
                fig_nw = go.Figure(
                    go.Bar(
                        x=neg_plot["count"],
                        y=neg_plot["word"],
                        orientation="h",
                        marker_color=t["negative"],
                        hovertemplate="<b>%{y}</b>: %{x:,} occurrences<extra></extra>",
                    )
                )
                apply_plotly_theme(fig_nw, theme_mode, height=300)
                st.plotly_chart(fig_nw, use_container_width=True, config={"displayModeBar": False})
            else:
                st.info("No negative review terms available yet.")

    # 4. Dataset Information & Model Status Cards
    st.markdown('<div style="height:0.9rem;"></div>', unsafe_allow_html=True)
    info_left, info_right = st.columns(2, gap="medium")

    with info_left:
        render_section_heading(
            "Dataset Information",
            "Active Amazon review dataset metadata",
            "database",
        )
        if summary is not None:
            ds_name = dataset_path.name if dataset_path is not None else "Loaded Dataset"
            text_col_name = (schema or {}).get("text") or "Auto-detected"
            label_col_name = (schema or {}).get("sentiment") or (schema or {}).get("rating") or "Auto-detected"
            st.markdown(
                f"""
                <div class="rs-card" style="font-size:0.86rem;color:var(--rs-text-sec);line-height:1.8;">
                    <div><strong>Source File:</strong> <span style="color:var(--rs-text);">{html.escape(ds_name)}</span></div>
                    <div><strong>Total / Labeled Rows:</strong> {summary['total_reviews']:,} / {summary['labeled_reviews']:,}</div>
                    <div><strong>Detected Text Column:</strong> <code>{html.escape(str(text_col_name))}</code></div>
                    <div><strong>Detected Label Column:</strong> <code>{html.escape(str(label_col_name))}</code></div>
                    <div><strong>Avg. Review Length:</strong> {summary['avg_word_count']:.1f} words ({summary['avg_char_count']:.0f} chars)</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div class="rs-card" style="font-size:0.86rem;color:var(--rs-text-sec);line-height:1.65;">
                    <strong style="color:var(--rs-text);">No dataset currently loaded.</strong><br/>
                    Place your Amazon reviews CSV in <code>data/raw/</code> and run
                    <code>python main.py</code>, or upload a dataset on the
                    <strong>Model Performance</strong> page.
                </div>
                """,
                unsafe_allow_html=True,
            )

    with info_right:
        render_section_heading(
            "Model Status",
            "Trained Scikit-learn pipeline readiness & evaluation summary",
            "cpu",
        )
        if model_manager.is_ready:
            artifact_name = model_manager.model_path.name if model_manager.model_path else "In-memory"
            f1_str = f"{metrics['f1_score'] * 100:.2f}%" if metrics and "f1_score" in metrics else "Not evaluated yet"
            eval_at = str(metrics.get("evaluated_at") or metrics.get("trained_at") or "N/A")[:19].replace("T", " ") if metrics else "N/A"
            st.markdown(
                f"""
                <div class="rs-card" style="font-size:0.86rem;color:var(--rs-text-sec);line-height:1.8;">
                    <div><strong>Status:</strong> <span class="rs-badge rs-badge-pos">Active &amp; Ready</span></div>
                    <div><strong>Estimator:</strong> <span style="color:var(--rs-text);">{html.escape(model_manager.model_name)}</span></div>
                    <div><strong>Artifact:</strong> <code>{html.escape(artifact_name)}</code></div>
                    <div><strong>F1-Score (Test Split):</strong> {html.escape(f1_str)}</div>
                    <div><strong>Last Evaluated:</strong> {html.escape(eval_at)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div class="rs-card" style="font-size:0.86rem;color:var(--rs-text-sec);line-height:1.65;">
                    <div><strong>Status:</strong> <span class="rs-badge rs-badge-info">Not Loaded</span></div>
                    <div style="margin-top:0.5rem;">
                        No trained pipeline was found in <code>models/</code>. Run
                        <code>python main.py</code> or train a real Scikit-learn model on
                        <strong>Model Performance</strong> to enable predictions.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # 5. Recent Review Predictions
    st.markdown('<div style="height:0.9rem;"></div>', unsafe_allow_html=True)
    render_section_heading(
        "Recent Review Predictions",
        "Real-time classifications and bulk jobs executed during this session",
        "activity",
    )
    if not activity_log:
        st.markdown(
            """
            <div class="rs-card" style="text-align:center;color:var(--rs-text-sec);font-size:0.88rem;">
                No predictions recorded in this session yet. Analyze a review in
                <strong>AI Review Analyzer</strong> or process a CSV in <strong>Bulk Analysis</strong>
                to see live prediction history here.
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        for entry in reversed(activity_log[-6:]):
            badge = (
                render_sentiment_badge(entry.get("sentiment"))
                if entry.get("sentiment")
                else '<span class="rs-badge rs-badge-accent">Event</span>'
            )
            title = html.escape(str(entry.get("title", "Prediction")))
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
