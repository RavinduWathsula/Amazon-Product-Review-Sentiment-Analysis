"""Reusable UI components for ReviewSense AI."""

from __future__ import annotations

import html
from typing import Dict, List, Optional, Tuple

import streamlit as st

from ui.icons import render_icon
from ui.styles import get_theme_tokens

NAV_ITEMS: List[Tuple[str, str, str]] = [
    ("Overview", "overview", "Overview"),
    ("AI Review Analyzer", "sparkles", "AI Review Analyzer"),
    ("Bulk Analysis", "upload", "Bulk Analysis"),
    ("Sentiment Explorer", "search", "Sentiment Explorer"),
    ("Model Performance", "gauge", "Model Performance"),
    ("Business Insights", "lightbulb", "Business Insights"),
    ("About Project", "info", "About Project"),
]

NAV_LABELS_WITH_ICONS: Dict[str, str] = {
    "Overview": "Overview",
    "AI Review Analyzer": "AI Review Analyzer",
    "Bulk Analysis": "Bulk Analysis",
    "Sentiment Explorer": "Sentiment Explorer",
    "Model Performance": "Model Performance",
    "Business Insights": "Business Insights",
    "About Project": "About Project",
}


def render_sidebar(
    active_page: str,
    theme_mode: str,
    model_ready: bool,
    dataset_ready: bool,
    dataset_count: int = 0,
) -> Tuple[str, str]:
    """Render the collapsible brand sidebar with navigation, status, theme switcher, and footer."""
    selected_page = active_page
    selected_theme = theme_mode

    with st.sidebar:
        logo_svg = render_icon("logo", size=36)
        st.markdown(
            f"""
            <div class="rs-brand">
                {logo_svg}
                <div>
                    <div class="rs-brand-name">ReviewSense AI</div>
                    <div class="rs-brand-tag">Understand Every Customer Opinion.</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            '<div style="font-size:0.70rem;font-weight:700;text-transform:uppercase;'
            'letter-spacing:0.08em;color:var(--rs-text-muted);margin:0.2rem 0 0.45rem 0.25rem;">'
            "Workspace</div>",
            unsafe_allow_html=True,
        )

        for key, _icon_name, label in NAV_ITEMS:
            is_active = key == active_page
            btn_type = "primary" if is_active else "secondary"
            prefix = "▸ " if is_active else "   "
            if st.button(
                f"{prefix}{label}",
                key=f"nav_{key}",
                type=btn_type,
                use_container_width=True,
            ):
                selected_page = key

        st.markdown('<div style="height:0.75rem;"></div>', unsafe_allow_html=True)

        # System Readiness Panel
        model_dot = "#22C55E" if model_ready else "#F59E0B"
        model_status = "Ready" if model_ready else "Not Loaded"
        data_dot = "#22C55E" if dataset_ready else "#94A3B8"
        data_status = f"{dataset_count:,} rows" if dataset_ready else "Empty"

        st.markdown(
            f"""
            <div style="font-size:0.70rem;font-weight:700;text-transform:uppercase;
                        letter-spacing:0.08em;color:var(--rs-text-muted);margin:0 0 0.4rem 0.25rem;">
                System Status
            </div>
            <div class="rs-status-pill">
                <span><span class="rs-dot" style="background:{model_dot};"></span>ML Model</span>
                <strong style="color:var(--rs-text);">{model_status}</strong>
            </div>
            <div class="rs-status-pill">
                <span><span class="rs-dot" style="background:{data_dot};"></span>Dataset</span>
                <strong style="color:var(--rs-text);">{data_status}</strong>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div style="height:0.55rem;"></div>', unsafe_allow_html=True)

        # Theme Switcher
        st.markdown(
            '<div style="font-size:0.70rem;font-weight:700;text-transform:uppercase;'
            'letter-spacing:0.08em;color:var(--rs-text-muted);margin:0 0 0.35rem 0.25rem;">'
            "Appearance</div>",
            unsafe_allow_html=True,
        )
        theme_choice = st.radio(
            "Theme",
            options=["Dark", "Light"],
            index=0 if theme_mode == "dark" else 1,
            horizontal=True,
            label_visibility="collapsed",
            key="rs_theme_radio",
        )
        selected_theme = "light" if theme_choice == "Light" else "dark"

        # Sidebar Footer
        st.markdown(
            """
            <div class="rs-sidebar-footer">
                <div style="font-weight:600;color:var(--rs-text-sec);">ReviewSense AI v1.0</div>
                <div>Amazon Product Review Sentiment Intelligence</div>
                <div style="margin-top:0.25rem;opacity:0.8;">Week 3 ML Internship Platform</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    return selected_page, selected_theme


def render_page_header(
    title: str,
    subtitle: str,
    breadcrumb: Optional[List[str]] = None,
    model_ready: Optional[bool] = None,
    model_name: Optional[str] = None,
) -> None:
    """Render a polished SaaS top header with ReviewSense AI logo text, title, description, and model status."""
    status_state = st.session_state.get("rs_model_status", {})
    is_ready = status_state.get("ready", False) if model_ready is None else model_ready
    active_model = status_state.get("name", "Not Loaded") if model_name is None else model_name

    crumb_html = ""
    if breadcrumb:
        parts = []
        for idx, item in enumerate(breadcrumb):
            safe_item = html.escape(item)
            if idx == len(breadcrumb) - 1:
                parts.append(f'<span class="active">{safe_item}</span>')
            else:
                parts.append(f"<span>{safe_item}</span>")
        crumb_html = f'<div class="rs-breadcrumb">{" / ".join(parts)}</div>'

    pill_cls = "rs-model-pill-ready" if is_ready else "rs-model-pill-idle"
    dot_color = "#22C55E" if is_ready else "#F59E0B"
    pill_text = f"Model Active · {html.escape(str(active_model))}" if is_ready else "Model Status · Not Loaded"
    logo_svg = render_icon("logo", size=20)

    st.markdown(
        f"""
        <div class="rs-topbar">
            <div>
                <div class="rs-topbar-brand">{logo_svg}<span>ReviewSense AI</span></div>
                {crumb_html}
                <h1 class="rs-page-title">{html.escape(title)}</h1>
                <p class="rs-page-subtitle">{html.escape(subtitle)}</p>
            </div>
            <div class="rs-model-pill {pill_cls}">
                <span class="rs-dot" style="background:{dot_color};margin-right:0;"></span>
                <span>{pill_text}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str,
    value: str,
    subtitle: str,
    icon_name: str,
    accent: str = "#8B5CF6",
) -> None:
    """Render an animated glass KPI card with Lucide-style SVG icon."""
    icon_svg = render_icon(icon_name, size=19, color=accent)
    st.markdown(
        f"""
        <div class="rs-kpi-card">
            <div class="rs-kpi-top">
                <span class="rs-kpi-label">{html.escape(label)}</span>
                <div class="rs-kpi-icon" style="background:{accent}1F;border:1px solid {accent}44;">
                    {icon_svg}
                </div>
            </div>
            <div class="rs-kpi-value">{html.escape(value)}</div>
            <div class="rs-kpi-sub">{html.escape(subtitle)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_section_heading(title: str, subtitle: str = "", icon_name: Optional[str] = None) -> None:
    """Render a consistent card/section header."""
    icon_html = render_icon(icon_name, size=17, color="#8B5CF6") if icon_name else ""
    desc_html = f'<div class="rs-section-desc">{html.escape(subtitle)}</div>' if subtitle else ""
    st.markdown(
        f"""
        <div class="rs-section-title">{icon_html}<span>{html.escape(title)}</span></div>
        {desc_html}
        """,
        unsafe_allow_html=True,
    )


def render_empty_state(
    title: str,
    description: str,
    icon_name: str = "database",
    hint: Optional[str] = None,
) -> None:
    """Render a polished empty state when no real dataset or trained model is loaded."""
    icon_svg = render_icon(icon_name, size=26, color="#8B5CF6")
    hint_html = (
        f'<div style="margin-top:0.9rem;display:inline-block;padding:0.42rem 0.9rem;'
        f'border-radius:999px;background:rgba(34,211,238,0.10);border:1px solid rgba(34,211,238,0.28);'
        f'font-size:0.80rem;color:var(--rs-cyan);">{html.escape(hint)}</div>'
        if hint
        else ""
    )
    st.markdown(
        f"""
        <div class="rs-empty-state">
            <div class="rs-empty-icon">{icon_svg}</div>
            <div class="rs-empty-title">{html.escape(title)}</div>
            <div class="rs-empty-desc">{html.escape(description)}</div>
            {hint_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sentiment_badge(sentiment: Optional[str]) -> str:
    """Return HTML markup for a Positive / Negative / Unlabeled pill badge."""
    if sentiment == "Positive":
        return f'<span class="rs-badge rs-badge-pos">{render_icon("thumbs_up", 13, "#22C55E")} Positive</span>'
    if sentiment == "Negative":
        return f'<span class="rs-badge rs-badge-neg">{render_icon("thumbs_down", 13, "#F43F5E")} Negative</span>'
    return '<span class="rs-badge rs-badge-info">Unlabeled</span>'


def render_review_card(
    review_text: str,
    sentiment: Optional[str],
    product: Optional[str] = None,
    date_str: Optional[str] = None,
    rating: Optional[float] = None,
    word_count: Optional[int] = None,
    confidence: Optional[float] = None,
) -> None:
    """Render a structured review card for the Sentiment Explorer (real metadata only)."""
    badge = render_sentiment_badge(sentiment)
    safe_text = html.escape(review_text)
    if len(safe_text) > 420:
        safe_text = safe_text[:417] + "..."

    conf_badge = ""
    if confidence is not None and confidence == confidence:
        conf_badge = (
            f'<span class="rs-badge rs-badge-info">'
            f"Confidence: {confidence * 100:.1f}%</span>"
        )

    meta_parts: List[str] = []
    if product:
        meta_parts.append(f"<span><strong>Product:</strong> {html.escape(str(product))}</span>")
    if rating is not None and rating == rating:
        meta_parts.append(f"<span><strong>Rating:</strong> {rating:.1f} / 5</span>")
    if date_str:
        meta_parts.append(f"<span><strong>Date:</strong> {html.escape(date_str)}</span>")
    if word_count is not None:
        meta_parts.append(f"<span><strong>Length:</strong> {word_count} words</span>")

    meta_html = "".join(meta_parts)
    st.markdown(
        f"""
        <div class="rs-review-card">
            <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:0.5rem;">
                {badge}
                {conf_badge}
            </div>
            <div class="rs-review-text">{safe_text}</div>
            <div class="rs-review-meta">{meta_html}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_prediction_result_card(
    sentiment: str,
    confidence: Optional[float],
    probabilities: Dict[str, float],
    model_name: str,
    latency_ms: float,
    theme_mode: str = "dark",
) -> None:
    """Render the animated hero prediction result card on AI Review Analyzer."""
    t = get_theme_tokens(theme_mode)
    is_pos = sentiment == "Positive"
    banner_cls = "rs-result-pos" if is_pos else "rs-result-neg"
    color = t["positive"] if is_pos else t["negative"]
    icon_svg = render_icon("thumbs_up" if is_pos else "thumbs_down", size=28, color=color)

    conf_html = ""
    if confidence is not None:
        pct = confidence * 100.0
        pos_p = probabilities.get("Positive", 0.0) * 100.0
        neg_p = probabilities.get("Negative", 0.0) * 100.0
        conf_html = f"""
        <div style="margin-top:1rem;">
            <div style="display:flex;justify-content:space-between;font-size:0.84rem;color:var(--rs-text-sec);">
                <span>Model Confidence</span>
                <strong style="color:{color};font-size:0.95rem;">{pct:.1f}%</strong>
            </div>
            <div class="rs-conf-track">
                <div class="rs-conf-fill" style="width:{pct:.1f}%;background:linear-gradient(90deg,{color},{t['accent_cyan']});"></div>
            </div>
            <div style="display:flex;justify-content:space-between;font-size:0.76rem;color:var(--rs-text-muted);margin-top:0.45rem;">
                <span>Positive probability: {pos_p:.1f}%</span>
                <span>Negative probability: {neg_p:.1f}%</span>
            </div>
        </div>
        """
    else:
        conf_html = (
            '<div style="margin-top:0.85rem;font-size:0.82rem;color:var(--rs-text-sec);">'
            "Confidence probability is not exposed by this estimator.</div>"
        )

    st.markdown(
        f"""
        <div class="rs-result-banner {banner_cls}">
            <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:0.8rem;">
                <div style="display:flex;align-items:center;gap:0.95rem;">
                    <div style="width:52px;height:52px;border-radius:14px;background:{color}22;
                                border:1px solid {color}55;display:flex;align-items:center;justify-content:center;">
                        {icon_svg}
                    </div>
                    <div>
                        <div style="font-size:0.76rem;text-transform:uppercase;letter-spacing:0.08em;color:var(--rs-text-sec);font-weight:600;">
                            Predicted Customer Sentiment
                        </div>
                        <div style="font-size:1.75rem;font-weight:800;color:{color};letter-spacing:-0.02em;line-height:1.15;">
                            {sentiment.upper()}
                        </div>
                    </div>
                </div>
                <div style="text-align:right;font-size:0.78rem;color:var(--rs-text-sec);">
                    <div><strong>Model:</strong> {html.escape(model_name)}</div>
                    <div><strong>Latency:</strong> {latency_ms:.1f} ms</div>
                </div>
            </div>
            {conf_html}
        </div>
        """,
        unsafe_allow_html=True,
    )
