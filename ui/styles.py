"""Design system, Dark/Light themes, glassmorphism, and responsive CSS."""

from __future__ import annotations

from typing import Dict

import streamlit as st

DARK_THEME: Dict[str, str] = {
    "bg_primary": "#0B1020",
    "bg_secondary": "#11182B",
    "bg_elevated": "rgba(17, 24, 43, 0.78)",
    "bg_card_hover": "rgba(24, 34, 60, 0.90)",
    "border": "rgba(148, 163, 184, 0.14)",
    "border_strong": "rgba(139, 92, 246, 0.35)",
    "accent_primary": "#8B5CF6",
    "accent_secondary": "#6366F1",
    "accent_cyan": "#22D3EE",
    "positive": "#22C55E",
    "negative": "#F43F5E",
    "text_primary": "#F8FAFC",
    "text_secondary": "#94A3B8",
    "text_muted": "#64748B",
    "shadow": "0 12px 32px rgba(2, 6, 23, 0.45)",
    "plotly_template": "plotly_dark",
    "chart_grid": "rgba(148, 163, 184, 0.10)",
    "chart_font": "#CBD5E1",
}

LIGHT_THEME: Dict[str, str] = {
    "bg_primary": "#F1F5F9",
    "bg_secondary": "#FFFFFF",
    "bg_elevated": "rgba(255, 255, 255, 0.90)",
    "bg_card_hover": "rgba(255, 255, 255, 1.0)",
    "border": "rgba(15, 23, 42, 0.10)",
    "border_strong": "rgba(139, 92, 246, 0.40)",
    "accent_primary": "#7C3AED",
    "accent_secondary": "#4F46E5",
    "accent_cyan": "#0891B2",
    "positive": "#16A34A",
    "negative": "#E11D48",
    "text_primary": "#0F172A",
    "text_secondary": "#475569",
    "text_muted": "#64748B",
    "shadow": "0 8px 24px rgba(15, 23, 42, 0.08)",
    "plotly_template": "plotly_white",
    "chart_grid": "rgba(15, 23, 42, 0.08)",
    "chart_font": "#334155",
}


def get_theme_tokens(theme_mode: str = "dark") -> Dict[str, str]:
    """Return palette tokens for the selected theme."""
    return LIGHT_THEME if theme_mode == "light" else DARK_THEME


def inject_global_styles(theme_mode: str = "dark") -> None:
    """Inject the ReviewSense AI design system CSS into Streamlit."""
    t = get_theme_tokens(theme_mode)
    is_dark = theme_mode != "light"
    bg_gradient = (
        f"radial-gradient(circle at 12% 8%, rgba(139, 92, 246, 0.13), transparent 38%), "
        f"radial-gradient(circle at 88% 12%, rgba(34, 211, 238, 0.09), transparent 34%), "
        f"{t['bg_primary']}"
        if is_dark
        else f"radial-gradient(circle at 12% 8%, rgba(124, 58, 237, 0.07), transparent 40%), {t['bg_primary']}"
    )

    css = f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    :root {{
        --rs-bg-primary: {t['bg_primary']};
        --rs-bg-secondary: {t['bg_secondary']};
        --rs-bg-elevated: {t['bg_elevated']};
        --rs-bg-hover: {t['bg_card_hover']};
        --rs-border: {t['border']};
        --rs-border-strong: {t['border_strong']};
        --rs-accent: {t['accent_primary']};
        --rs-accent-2: {t['accent_secondary']};
        --rs-cyan: {t['accent_cyan']};
        --rs-positive: {t['positive']};
        --rs-negative: {t['negative']};
        --rs-text: {t['text_primary']};
        --rs-text-sec: {t['text_secondary']};
        --rs-text-muted: {t['text_muted']};
        --rs-shadow: {t['shadow']};
    }}

    /* Prevent horizontal overflow across all viewports */
    html, body, [data-testid="stAppViewContainer"], .main {{
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif !important;
        color: var(--rs-text) !important;
        overflow-x: hidden !important;
        max-width: 100vw !important;
    }}

    [data-testid="stAppViewContainer"] {{
        background: {bg_gradient} !important;
    }}

    [data-testid="stHeader"] {{
        background: transparent !important;
    }}

    .block-container {{
        padding-top: 1.5rem !important;
        padding-bottom: 3rem !important;
        max-width: 1360px !important;
    }}

    /* Sidebar Styling */
    [data-testid="stSidebar"] {{
        background: {t['bg_secondary']} !important;
        border-right: 1px solid var(--rs-border) !important;
    }}
    [data-testid="stSidebar"] > div:first-child {{
        padding-top: 1.1rem;
    }}

    /* Sidebar Navigation Buttons */
    [data-testid="stSidebar"] .stButton > button {{
        width: 100%;
        justify-content: flex-start !important;
        text-align: left !important;
        background: transparent !important;
        color: var(--rs-text-sec) !important;
        border: 1px solid transparent !important;
        border-radius: 10px !important;
        padding: 0.62rem 0.9rem !important;
        font-weight: 500 !important;
        font-size: 0.92rem !important;
        transition: all 0.2s ease !important;
        margin-bottom: 0.18rem !important;
    }}
    [data-testid="stSidebar"] .stButton > button:hover {{
        background: rgba(139, 92, 246, 0.10) !important;
        color: var(--rs-text) !important;
        border-color: rgba(139, 92, 246, 0.22) !important;
        transform: translateX(2px);
    }}
    [data-testid="stSidebar"] .stButton > button[kind="primary"] {{
        background: linear-gradient(135deg, rgba(139, 92, 246, 0.22), rgba(99, 102, 241, 0.18)) !important;
        color: var(--rs-text) !important;
        border: 1px solid rgba(139, 92, 246, 0.45) !important;
        border-left: 3px solid var(--rs-accent) !important;
        font-weight: 600 !important;
        box-shadow: 0 4px 14px rgba(139, 92, 246, 0.16) !important;
    }}

    /* Primary & Secondary Action Buttons in Main Content */
    .main .stButton > button[kind="primary"],
    .main .stDownloadButton > button {{
        background: linear-gradient(135deg, var(--rs-accent), var(--rs-accent-2)) !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 10px !important;
        padding: 0.58rem 1.25rem !important;
        font-weight: 600 !important;
        letter-spacing: 0.01em;
        box-shadow: 0 6px 18px rgba(99, 102, 241, 0.28) !important;
        transition: all 0.2s ease !important;
    }}
    .main .stButton > button[kind="primary"]:hover,
    .main .stDownloadButton > button:hover {{
        transform: translateY(-1px);
        box-shadow: 0 10px 24px rgba(139, 92, 246, 0.36) !important;
        filter: brightness(1.06);
    }}
    .main .stButton > button[kind="secondary"] {{
        background: var(--rs-bg-elevated) !important;
        color: var(--rs-text) !important;
        border: 1px solid var(--rs-border) !important;
        border-radius: 10px !important;
        padding: 0.55rem 1.1rem !important;
        font-weight: 500 !important;
        transition: all 0.2s ease !important;
    }}
    .main .stButton > button[kind="secondary"]:hover {{
        border-color: var(--rs-border-strong) !important;
        background: var(--rs-bg-hover) !important;
        transform: translateY(-1px);
    }}

    /* Inputs & Textareas */
    textarea, input[type="text"], .stSelectbox > div > div {{
        background: var(--rs-bg-secondary) !important;
        color: var(--rs-text) !important;
        border: 1px solid var(--rs-border) !important;
        border-radius: 12px !important;
    }}
    textarea:focus, input[type="text"]:focus {{
        border-color: var(--rs-accent) !important;
        box-shadow: 0 0 0 2px rgba(139, 92, 246, 0.20) !important;
    }}

    /* File Uploader */
    [data-testid="stFileUploader"] {{
        background: var(--rs-bg-elevated);
        border: 1.5px dashed var(--rs-border-strong);
        border-radius: 16px;
        padding: 1rem;
        transition: border-color 0.2s ease;
    }}
    [data-testid="stFileUploader"]:hover {{
        border-color: var(--rs-cyan);
    }}

    /* Animations */
    @keyframes rsFadeSlideUp {{
        from {{ opacity: 0; transform: translateY(10px); }}
        to {{ opacity: 1; transform: translateY(0); }}
    }}
    @keyframes rsResultPop {{
        0% {{ opacity: 0; transform: scale(0.97) translateY(8px); }}
        100% {{ opacity: 1; transform: scale(1) translateY(0); }}
    }}

    /* Brand Header in Sidebar */
    .rs-brand {{
        display: flex;
        align-items: center;
        gap: 0.72rem;
        padding: 0.2rem 0.25rem 0.9rem 0.25rem;
        border-bottom: 1px solid var(--rs-border);
        margin-bottom: 0.85rem;
    }}
    .rs-brand-name {{
        font-size: 1.08rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        color: var(--rs-text);
        line-height: 1.15;
    }}
    .rs-brand-tag {{
        font-size: 0.72rem;
        color: var(--rs-text-sec);
        line-height: 1.25;
    }}

    /* Page Header & Top SaaS Bar */
    .rs-topbar {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 0.9rem;
        background: linear-gradient(135deg, var(--rs-bg-elevated), rgba(139, 92, 246, 0.06));
        backdrop-filter: blur(14px);
        -webkit-backdrop-filter: blur(14px);
        border: 1px solid var(--rs-border);
        border-radius: 18px;
        padding: 1.15rem 1.4rem;
        margin-bottom: 1.45rem;
        box-shadow: var(--rs-shadow);
        animation: rsFadeSlideUp 0.32s ease-out;
    }}
    .rs-topbar-brand {{
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
        font-size: 0.76rem;
        font-weight: 700;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        color: var(--rs-cyan);
        margin-bottom: 0.32rem;
    }}
    .rs-model-pill {{
        display: inline-flex;
        align-items: center;
        gap: 0.5rem;
        padding: 0.46rem 0.88rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        border: 1px solid var(--rs-border);
        background: var(--rs-bg-secondary);
        color: var(--rs-text);
        white-space: nowrap;
    }}
    .rs-model-pill-ready {{
        border-color: rgba(34, 197, 94, 0.38);
        background: rgba(34, 197, 94, 0.10);
        color: var(--rs-positive);
    }}
    .rs-model-pill-idle {{
        border-color: rgba(148, 163, 184, 0.28);
        background: rgba(148, 163, 184, 0.08);
        color: var(--rs-text-sec);
    }}
    .rs-page-header {{
        margin-bottom: 1.4rem;
        animation: rsFadeSlideUp 0.35s ease-out;
    }}
    .rs-breadcrumb {{
        font-size: 0.76rem;
        color: var(--rs-text-muted);
        margin-bottom: 0.28rem;
        display: flex;
        align-items: center;
        gap: 0.4rem;
        letter-spacing: 0.02em;
    }}
    .rs-breadcrumb span.active {{
        color: var(--rs-cyan);
        font-weight: 600;
    }}
    .rs-page-title {{
        font-size: clamp(1.45rem, 2.3vw, 1.95rem);
        font-weight: 800;
        letter-spacing: -0.025em;
        color: var(--rs-text);
        margin: 0;
        line-height: 1.2;
    }}
    .rs-page-subtitle {{
        font-size: 0.92rem;
        color: var(--rs-text-sec);
        margin-top: 0.28rem;
        margin-bottom: 0;
    }}

    /* Glass Chart Containers */
    [data-testid="stPlotlyChart"] {{
        background: var(--rs-bg-elevated);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid var(--rs-border);
        border-radius: 16px;
        padding: 0.55rem 0.65rem;
        box-shadow: var(--rs-shadow);
        transition: border-color 0.22s ease;
    }}
    [data-testid="stPlotlyChart"]:hover {{
        border-color: var(--rs-border-strong);
    }}

    /* Glass Cards & KPI Cards */
    .rs-card {{
        background: var(--rs-bg-elevated);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid var(--rs-border);
        border-radius: 16px;
        padding: 1.25rem 1.35rem;
        box-shadow: var(--rs-shadow);
        transition: transform 0.22s ease, border-color 0.22s ease, box-shadow 0.22s ease;
        animation: rsFadeSlideUp 0.4s ease-out;
    }}
    .rs-card:hover {{
        border-color: var(--rs-border-strong);
    }}

    .rs-kpi-card {{
        background: var(--rs-bg-elevated);
        backdrop-filter: blur(12px);
        border: 1px solid var(--rs-border);
        border-radius: 16px;
        padding: 1.2rem 1.25rem;
        box-shadow: var(--rs-shadow);
        transition: transform 0.22s ease, border-color 0.22s ease, background 0.22s ease;
        animation: rsFadeSlideUp 0.38s ease-out;
        height: 100%;
    }}
    .rs-kpi-card:hover {{
        transform: translateY(-3px);
        border-color: var(--rs-border-strong);
        background: var(--rs-bg-hover);
    }}
    .rs-kpi-top {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 0.7rem;
    }}
    .rs-kpi-label {{
        font-size: 0.80rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: var(--rs-text-sec);
    }}
    .rs-kpi-icon {{
        width: 36px;
        height: 36px;
        border-radius: 10px;
        display: flex;
        align-items: center;
        justify-content: center;
    }}
    .rs-kpi-value {{
        font-size: clamp(1.55rem, 2.2vw, 2.05rem);
        font-weight: 800;
        letter-spacing: -0.03em;
        color: var(--rs-text);
        line-height: 1.15;
    }}
    .rs-kpi-sub {{
        font-size: 0.80rem;
        color: var(--rs-text-sec);
        margin-top: 0.4rem;
    }}

    /* Section Header */
    .rs-section-title {{
        font-size: 1.05rem;
        font-weight: 700;
        color: var(--rs-text);
        display: flex;
        align-items: center;
        gap: 0.5rem;
        margin-bottom: 0.25rem;
    }}
    .rs-section-desc {{
        font-size: 0.84rem;
        color: var(--rs-text-sec);
        margin-bottom: 0.9rem;
    }}

    /* Sentiment Badges */
    .rs-badge {{
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        padding: 0.26rem 0.72rem;
        border-radius: 999px;
        font-size: 0.76rem;
        font-weight: 700;
        letter-spacing: 0.03em;
        text-transform: uppercase;
    }}
    .rs-badge-pos {{
        background: rgba(34, 197, 94, 0.14);
        color: var(--rs-positive);
        border: 1px solid rgba(34, 197, 94, 0.35);
    }}
    .rs-badge-neg {{
        background: rgba(244, 63, 94, 0.14);
        color: var(--rs-negative);
        border: 1px solid rgba(244, 63, 94, 0.35);
    }}
    .rs-badge-info {{
        background: rgba(34, 211, 238, 0.12);
        color: var(--rs-cyan);
        border: 1px solid rgba(34, 211, 238, 0.32);
    }}
    .rs-badge-accent {{
        background: rgba(139, 92, 246, 0.14);
        color: var(--rs-accent);
        border: 1px solid rgba(139, 92, 246, 0.32);
    }}

    /* Prediction Result Hero Banner */
    .rs-result-banner {{
        border-radius: 18px;
        padding: 1.5rem 1.6rem;
        animation: rsResultPop 0.36s cubic-bezier(0.22, 1, 0.36, 1);
        margin-top: 0.8rem;
        margin-bottom: 1rem;
    }}
    .rs-result-pos {{
        background: linear-gradient(135deg, rgba(34, 197, 94, 0.15), rgba(17, 24, 43, 0.65));
        border: 1px solid rgba(34, 197, 94, 0.42);
        box-shadow: 0 12px 32px rgba(34, 197, 94, 0.10);
    }}
    .rs-result-neg {{
        background: linear-gradient(135deg, rgba(244, 63, 94, 0.15), rgba(17, 24, 43, 0.65));
        border: 1px solid rgba(244, 63, 94, 0.42);
        box-shadow: 0 12px 32px rgba(244, 63, 94, 0.10);
    }}

    /* Confidence Bar */
    .rs-conf-track {{
        width: 100%;
        height: 10px;
        border-radius: 999px;
        background: rgba(148, 163, 184, 0.16);
        overflow: hidden;
        margin-top: 0.5rem;
    }}
    .rs-conf-fill {{
        height: 100%;
        border-radius: 999px;
        transition: width 0.55s ease-out;
    }}

    /* Review Explorer Card */
    .rs-review-card {{
        background: var(--rs-bg-elevated);
        border: 1px solid var(--rs-border);
        border-radius: 14px;
        padding: 1.05rem 1.2rem;
        margin-bottom: 0.75rem;
        transition: border-color 0.2s ease, transform 0.2s ease;
    }}
    .rs-review-card:hover {{
        border-color: var(--rs-border-strong);
        transform: translateY(-2px);
    }}
    .rs-review-text {{
        color: var(--rs-text);
        font-size: 0.92rem;
        line-height: 1.55;
        margin: 0.55rem 0 0.65rem 0;
        word-wrap: break-word;
    }}
    .rs-review-meta {{
        display: flex;
        flex-wrap: wrap;
        gap: 0.85rem;
        font-size: 0.78rem;
        color: var(--rs-text-sec);
    }}

    /* Empty State */
    .rs-empty-state {{
        background: var(--rs-bg-elevated);
        border: 1px dashed var(--rs-border-strong);
        border-radius: 18px;
        padding: 2.3rem 1.8rem;
        text-align: center;
        margin: 0.8rem 0 1.2rem 0;
        animation: rsFadeSlideUp 0.35s ease-out;
    }}
    .rs-empty-icon {{
        width: 54px;
        height: 54px;
        margin: 0 auto 0.9rem auto;
        border-radius: 14px;
        background: rgba(139, 92, 246, 0.14);
        border: 1px solid rgba(139, 92, 246, 0.30);
        display: flex;
        align-items: center;
        justify-content: center;
    }}
    .rs-empty-title {{
        font-size: 1.12rem;
        font-weight: 700;
        color: var(--rs-text);
        margin-bottom: 0.4rem;
    }}
    .rs-empty-desc {{
        font-size: 0.90rem;
        color: var(--rs-text-sec);
        max-width: 560px;
        margin: 0 auto;
        line-height: 1.55;
    }}

    /* Activity Item */
    .rs-activity-item {{
        display: flex;
        align-items: flex-start;
        justify-content: space-between;
        gap: 0.9rem;
        padding: 0.78rem 0.95rem;
        border-radius: 12px;
        background: rgba(148, 163, 184, 0.05);
        border: 1px solid var(--rs-border);
        margin-bottom: 0.55rem;
    }}

    /* Disclaimer Banner */
    .rs-disclaimer {{
        background: rgba(34, 211, 238, 0.08);
        border: 1px solid rgba(34, 211, 238, 0.28);
        border-left: 3px solid var(--rs-cyan);
        border-radius: 12px;
        padding: 0.95rem 1.15rem;
        font-size: 0.86rem;
        color: var(--rs-text-sec);
        line-height: 1.55;
    }}

    /* Sidebar Footer */
    .rs-sidebar-footer {{
        margin-top: 1.2rem;
        padding-top: 0.9rem;
        border-top: 1px solid var(--rs-border);
        font-size: 0.75rem;
        color: var(--rs-text-muted);
        line-height: 1.45;
    }}
    .rs-status-pill {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 0.42rem 0.65rem;
        border-radius: 9px;
        background: rgba(148, 163, 184, 0.07);
        border: 1px solid var(--rs-border);
        font-size: 0.76rem;
        color: var(--rs-text-sec);
        margin-bottom: 0.4rem;
    }}
    .rs-dot {{
        width: 8px;
        height: 8px;
        border-radius: 50%;
        display: inline-block;
        margin-right: 0.4rem;
    }}

    /* Responsive adjustments */
    @media (max-width: 768px) {{
        .block-container {{
            padding-left: 0.9rem !important;
            padding-right: 0.9rem !important;
            padding-top: 1rem !important;
        }}
        .rs-kpi-card {{
            margin-bottom: 0.65rem;
        }}
        .rs-result-banner {{
            padding: 1.15rem 1.1rem;
        }}
    }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)


def apply_plotly_theme(fig, theme_mode: str = "dark", height: int = 340):
    """Apply consistent transparent SaaS styling to any Plotly figure."""
    t = get_theme_tokens(theme_mode)
    fig.update_layout(
        template=t["plotly_template"],
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=height,
        margin=dict(l=16, r=16, t=34, b=24),
        font=dict(family="Inter, sans-serif", color=t["chart_font"], size=12),
        legend=dict(
            bgcolor="rgba(0,0,0,0)",
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
        ),
        xaxis=dict(gridcolor=t["chart_grid"], zerolinecolor=t["chart_grid"]),
        yaxis=dict(gridcolor=t["chart_grid"], zerolinecolor=t["chart_grid"]),
    )
    return fig
