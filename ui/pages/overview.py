"""Overview Dashboard page for ReviewSense AI — Executive Bento Layout."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from ml.analytics import (
    compute_dataset_summary,
    compute_product_sentiment,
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

    summary = compute_dataset_summary(df) if df is not None and not df.empty else None
    metrics = model_manager.metrics if model_manager.metrics else None

    # Executive Hero Sentiment Pulse Banner (when real labeled dataset is loaded)
    if summary is not None and summary["labeled_reviews"] > 0:
        pos_pct = summary["positive_pct"]
        neg_pct = summary["negative_pct"]
        ds_label = dataset_path.name if dataset_path is not None else "Active Dataset"
        acc_chip = (
            f'<span class="rs-badge rs-badge-info">Test Accuracy · {metrics["accuracy"] * 100:.2f}%</span>'
            if metrics and "accuracy" in metrics
            else ""
        )
        st.markdown(
            f"""
            <div class="rs-hero">
                <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:0.6rem;">
                    <div class="rs-hero-eyebrow">
                        {render_icon("sparkles", 13, "#C4B5FD")}
                        <span>Live Customer Sentiment Pulse</span>
                    </div>
                    <div style="display:flex;gap:0.45rem;flex-wrap:wrap;">
                        <span class="rs-badge rs-badge-accent">{html.escape(ds_label)}</span>
                        {acc_chip}
                    </div>
                </div>
                <div class="rs-hero-title">
                    {pos_pct:.1f}% Positive Customer Voice Across {summary['labeled_reviews']:,} Verified Reviews
                </div>
                <div style="font-size:0.86rem;color:var(--rs-text-sec);">
                    Real-time snapshot of your processed Amazon review corpus paired with your trained Scikit-learn pipeline.
                </div>
                <div class="rs-pulse-track">
                    <div style="width:{pos_pct:.2f}%;background:linear-gradient(90deg,{t['positive']},#34D399);"></div>
                    <div style="width:{neg_pct:.2f}%;background:linear-gradient(90deg,#FB7185,{t['negative']});"></div>
                </div>
                <div class="rs-mono" style="display:flex;justify-content:space-between;font-size:0.76rem;">
                    <span style="color:{t['positive']};">Positive · {summary['positive_reviews']:,} ({pos_pct:.1f}%)</span>
                    <span style="color:{t['negative']};">Negative · {summary['negative_reviews']:,} ({neg_pct:.1f}%)</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # 1. KPI Cards (actual dataset + real evaluation metrics only)
    total_val = f"{summary['total_reviews']:,}" if summary is not None else "—"
    total_sub = (
        f"{summary['labeled_reviews']:,} labeled binary reviews"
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
        acc_sub = f"F1 {metrics.get('f1_score', 0.0) * 100:.2f}% · {metrics.get('test_samples', 0):,} test rows"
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

    # 2. Quick-Launch Command Cards
    render_section_heading(
        "Quick Launch",
        "Jump directly into ReviewSense AI workflows",
        "sparkles",
    )
    quick_items = [
        ("AI Review Analyzer", "Classify a single review with live confidence gauge & token weights.", "sparkles", t["accent_primary"]),
        ("Bulk Analysis", "Upload a CSV to run batch predictions and export labeled results.", "upload", t["accent_cyan"]),
        ("Sentiment Explorer", "Search, filter, sort, and inspect customer review cards.", "search", t["positive"]),
        ("Model Performance", "Inspect Confusion Matrix, F1-Score, TF-IDF & Logistic Regression.", "gauge", t["accent_secondary"]),
    ]
    q_cols = st.columns(4, gap="medium")
    for col, (page_name, desc, icon_name, accent) in zip(q_cols, quick_items):
        with col:
            icon_svg = render_icon(icon_name, size=18, color=accent)
            st.markdown(
                f"""
                <div class="rs-card" style="padding:1rem 1.1rem;margin-bottom:0.45rem;min-height:112px;border-top:2px solid {accent}88;">
                    <div style="display:flex;align-items:center;gap:0.55rem;margin-bottom:0.45rem;">
                        <div style="width:32px;height:32px;border-radius:9px;background:{accent}1F;
                                    border:1px solid {accent}44;display:flex;align-items:center;justify-content:center;">
                            {icon_svg}
                        </div>
                        <span style="font-weight:700;font-size:0.91rem;color:var(--rs-text);">{html.escape(page_name)}</span>
                    </div>
                    <div style="font-size:0.79rem;color:var(--rs-text-sec);line-height:1.45;">{html.escape(desc)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button(
                f"Open {page_name} →",
                key=f"quick_nav_{page_name}",
                type="secondary",
                width="stretch",
            ):
                if on_navigate is not None:
                    on_navigate(page_name)

    st.markdown('<div style="height:1rem;"></div>', unsafe_allow_html=True)

    # 3. Interactive Analytics Bento Grid (real data only)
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
        c1, c2 = st.columns([1, 1.45], gap="medium")

        with c1:
            render_section_heading(
                "Positive vs. Negative Split",
                "Overall share of labeled customer sentiment",
                "activity",
            )
            fig_donut = go.Figure(
                data=[
                    go.Pie(
                        labels=["Positive", "Negative"],
                        values=[summary["positive_reviews"], summary["negative_reviews"]],
                        hole=0.66,
                        marker=dict(
                            colors=[t["positive"], t["negative"]],
                            line=dict(color=t["bg_primary"], width=2),
                        ),
                        textinfo="percent+label",
                        textfont=dict(size=12),
                        hovertemplate="<b>%{label}</b><br>Reviews: %{value:,}<br>Share: %{percent}<extra></extra>",
                    )
                ]
            )
            fig_donut.add_annotation(
                text=f"<b>{summary['labeled_reviews']:,}</b><br><span style='font-size:11px;'>Reviews</span>",
                x=0.5,
                y=0.5,
                showarrow=False,
                font=dict(size=16, color=t["text_primary"]),
            )
            apply_plotly_theme(fig_donut, theme_mode, height=320)
            st.plotly_chart(fig_donut, width="stretch", config={"displayModeBar": False})

        with c2:
            trend_df, trend_mode = compute_sentiment_trend(df)
            trend_sub = (
                "Monthly Positive vs. Negative sentiment trajectory"
                if trend_mode == "date"
                else "Positive vs. Negative volume across dataset sequence batches"
            )
            render_section_heading("Sentiment Distribution Trend", trend_sub, "activity")
            if not trend_df.empty:
                fig_dist = go.Figure()
                fig_dist.add_trace(
                    go.Scatter(
                        x=trend_df["period"],
                        y=trend_df["Positive"],
                        name="Positive",
                        mode="lines+markers",
                        line=dict(color=t["positive"], width=2.8, shape="spline"),
                        fill="tozeroy",
                        fillcolor="rgba(34, 197, 94, 0.13)",
                    )
                )
                fig_dist.add_trace(
                    go.Scatter(
                        x=trend_df["period"],
                        y=trend_df["Negative"],
                        name="Negative",
                        mode="lines+markers",
                        line=dict(color=t["negative"], width=2.8, shape="spline"),
                        fill="tozeroy",
                        fillcolor="rgba(244, 63, 94, 0.12)",
                    )
                )
                fig_dist.update_layout(yaxis_title="Reviews", hovermode="x unified")
                apply_plotly_theme(fig_dist, theme_mode, height=320)
                st.plotly_chart(fig_dist, width="stretch", config={"displayModeBar": False})

        # Row 2: Product Variation Leaderboard (if product metadata exists) + Review Length Summary
        product_df = compute_product_sentiment(df, top_n=8)
        length_df = compute_review_length_patterns(df)

        st.markdown('<div style="height:0.7rem;"></div>', unsafe_allow_html=True)
        if not product_df.empty:
            p_left, p_right = st.columns([1.35, 1], gap="medium")
            with p_left:
                render_section_heading(
                    "Sentiment by Product / Variation",
                    "Top product variations ranked by review volume",
                    "database",
                )
                fig_prod = go.Figure()
                fig_prod.add_trace(
                    go.Bar(
                        y=product_df["product_name"].astype(str).str.slice(0, 32),
                        x=product_df["Positive"],
                        name="Positive",
                        orientation="h",
                        marker_color=t["positive"],
                    )
                )
                fig_prod.add_trace(
                    go.Bar(
                        y=product_df["product_name"].astype(str).str.slice(0, 32),
                        x=product_df["Negative"],
                        name="Negative",
                        orientation="h",
                        marker_color=t["negative"],
                    )
                )
                fig_prod.update_layout(barmode="stack", xaxis_title="Reviews")
                apply_plotly_theme(fig_prod, theme_mode, height=320)
                st.plotly_chart(fig_prod, width="stretch", config={"displayModeBar": False})

            with p_right:
                render_section_heading(
                    "Review Length Summary",
                    "Average vs. median word count by sentiment",
                    "message",
                )
                if not length_df.empty:
                    fig_len = go.Figure()
                    fig_len.add_trace(
                        go.Bar(
                            name="Avg. Words",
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
                    fig_len.update_layout(barmode="group", yaxis_title="Words")
                    apply_plotly_theme(fig_len, theme_mode, height=320)
                    st.plotly_chart(fig_len, width="stretch", config={"displayModeBar": False})

        # Row 3: Common Positive & Negative Words
        st.markdown('<div style="height:0.7rem;"></div>', unsafe_allow_html=True)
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
                apply_plotly_theme(fig_pw, theme_mode, height=295)
                st.plotly_chart(fig_pw, width="stretch", config={"displayModeBar": False})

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
                apply_plotly_theme(fig_nw, theme_mode, height=295)
                st.plotly_chart(fig_nw, width="stretch", config={"displayModeBar": False})

    # 4. System Telemetry Cards: Dataset Info & Model Status
    st.markdown('<div style="height:0.9rem;"></div>', unsafe_allow_html=True)
    info_left, info_right = st.columns(2, gap="medium")

    with info_left:
        render_section_heading("Dataset Information", "Active Amazon review corpus telemetry", "database")
        if summary is not None:
            ds_name = dataset_path.name if dataset_path is not None else "Loaded Dataset"
            text_col_name = (schema or {}).get("text") or "Auto-detected"
            label_col_name = (schema or {}).get("sentiment") or (schema or {}).get("rating") or "Auto-detected"
            st.markdown(
                f"""
                <div class="rs-card" style="font-size:0.85rem;color:var(--rs-text-sec);line-height:1.85;">
                    <div><strong>Source File:</strong> <span class="rs-mono" style="color:var(--rs-text);">{html.escape(ds_name)}</span></div>
                    <div><strong>Total / Labeled Rows:</strong> <span class="rs-mono">{summary['total_reviews']:,} / {summary['labeled_reviews']:,}</span></div>
                    <div><strong>Detected Text Column:</strong> <code>{html.escape(str(text_col_name))}</code></div>
                    <div><strong>Detected Label Column:</strong> <code>{html.escape(str(label_col_name))}</code></div>
                    <div><strong>Avg. Review Length:</strong> <span class="rs-mono">{summary['avg_word_count']:.1f} words ({summary['avg_char_count']:.0f} chars)</span></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div class="rs-card" style="font-size:0.85rem;color:var(--rs-text-sec);line-height:1.65;">
                    <strong style="color:var(--rs-text);">No dataset currently loaded.</strong><br/>
                    Place your Amazon reviews CSV in <code>data/raw/</code> and run <code>python main.py</code>.
                </div>
                """,
                unsafe_allow_html=True,
            )

    with info_right:
        render_section_heading("Model Status", "Trained Scikit-learn pipeline telemetry", "cpu")
        if model_manager.is_ready:
            artifact_name = model_manager.model_path.name if model_manager.model_path else "In-memory"
            f1_str = f"{metrics['f1_score'] * 100:.2f}%" if metrics and "f1_score" in metrics else "Not evaluated yet"
            eval_at = str(metrics.get("evaluated_at") or metrics.get("trained_at") or "N/A")[:19].replace("T", " ") if metrics else "N/A"
            st.markdown(
                f"""
                <div class="rs-card" style="font-size:0.85rem;color:var(--rs-text-sec);line-height:1.85;">
                    <div><strong>Status:</strong> <span class="rs-badge rs-badge-pos">Active &amp; Ready</span></div>
                    <div><strong>Estimator:</strong> <span style="color:var(--rs-text);font-weight:600;">{html.escape(model_manager.model_name)}</span></div>
                    <div><strong>Artifact:</strong> <code>{html.escape(artifact_name)}</code></div>
                    <div><strong>F1-Score (Test Split):</strong> <span class="rs-mono" style="color:var(--rs-cyan);">{html.escape(f1_str)}</span></div>
                    <div><strong>Last Evaluated:</strong> <span class="rs-mono">{html.escape(eval_at)} UTC</span></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div class="rs-card" style="font-size:0.85rem;color:var(--rs-text-sec);line-height:1.65;">
                    <div><strong>Status:</strong> <span class="rs-badge rs-badge-info">Not Loaded</span></div>
                    <div style="margin-top:0.5rem;">Run <code>python main.py</code> to train and persist <code>models/sentiment_pipeline.pkl</code>.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # 5. Recent Review Predictions
    st.markdown('<div style="height:0.9rem;"></div>', unsafe_allow_html=True)
    render_section_heading(
        "Recent Review Predictions",
        "Live predictions and batch runs recorded in this session",
        "activity",
    )
    if not activity_log:
        st.markdown(
            """
            <div class="rs-card" style="text-align:center;color:var(--rs-text-sec);font-size:0.87rem;">
                No predictions recorded in this session yet. Try <strong>AI Review Analyzer</strong>
                or upload a CSV in <strong>Bulk Analysis</strong>.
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
                        <div style="font-weight:600;font-size:0.87rem;color:var(--rs-text);">{title}</div>
                        <div style="font-size:0.79rem;color:var(--rs-text-sec);margin-top:0.16rem;">{detail}</div>
                    </div>
                    <div style="text-align:right;flex-shrink:0;">
                        {badge}
                        <div class="rs-mono" style="font-size:0.71rem;color:var(--rs-text-muted);margin-top:0.28rem;">{ts}</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
