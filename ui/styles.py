"""Premium SaaS design system, Dark/Light themes, glassmorphism, and responsive CSS."""

from __future__ import annotations

from typing import Dict

import streamlit as st

DARK_THEME: Dict[str, str] = {
    "bg_primary": "#0B1020",
    "bg_secondary": "#11182B",
    "bg_elevated": "rgba(17, 24, 43, 0.78)",
    "bg_card_hover": "rgba(22, 31, 56, 0.94)",
    "border": "rgba(148, 163, 184, 0.14)",
    "border_strong": "rgba(139, 92, 246, 0.42)",
    "accent_primary": "#8B5CF6",
    "accent_secondary": "#6366F1",
    "accent_cyan": "#22D3EE",
    "positive": "#22C55E",
    "negative": "#F43F5E",
    "text_primary": "#F8FAFC",
    "text_secondary": "#94A3B8",
    "text_muted": "#64748B",
    "shadow": "0 14px 36px rgba(2, 6, 23, 0.48)",
    "plotly_template": "plotly_dark",
    "chart_grid": "rgba(148, 163, 184, 0.10)",
    "chart_font": "#CBD5E1",
}

LIGHT_THEME: Dict[str, str] = {
    "bg_primary": "#F1F5F9",
    "bg_secondary": "#FFFFFF",
    "bg_elevated": "rgba(255, 255, 255, 0.92)",
    "bg_card_hover": "rgba(255, 255, 255, 1.0)",
    "border": "rgba(15, 23, 42, 0.10)",
    "border_strong": "rgba(124, 58, 237, 0.42)",
    "accent_primary": "#7C3AED",
    "accent_secondary": "#4F46E5",
    "accent_cyan": "#0891B2",
    "positive": "#16A34A",
    "negative": "#E11D48",
    "text_primary": "#0F172A",
    "text_secondary": "#475569",
    "text_muted": "#64748B",
    "shadow": "0 10px 28px rgba(15, 23, 42, 0.08)",
    "plotly_template": "plotly_white",
    "chart_grid": "rgba(15, 23, 42, 0.08)",
    "chart_font": "#334155",
}


def get_theme_tokens(theme_mode: str = "dark") -> Dict[str, str]:
    """Return palette tokens for the selected theme."""
    return LIGHT_THEME if theme_mode == "light" else DARK_THEME


def inject_global_styles(theme_mode: str = "dark") -> None:
    """Inject the executive ReviewSense AI SaaS design system CSS."""
    t = get_theme_tokens(theme_mode)
    is_dark = theme_mode != "light"

    bg_layers = (
        f"radial-gradient(ellipse 70% 45% at 15% -5%, rgba(139, 92, 246, 0.16), transparent 60%), "
        f"radial-gradient(ellipse 55% 40% at 92% 4%, rgba(34, 211, 238, 0.11), transparent 55%), "
        f"radial-gradient(rgba(148, 163, 184, 0.07) 1px, transparent 1px), "
        f"{t['bg_primary']}"
        if is_dark
        else f"radial-gradient(ellipse 70% 45% at 15% -5%, rgba(124, 58, 237, 0.08), transparent 60%), "
             f"radial-gradient(rgba(15, 23, 42, 0.05) 1px, transparent 1px), "
             f"{t['bg_primary']}"
    )

    css = f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&family=Plus+Jakarta+Sans:wght@600;700;800&display=swap');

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

    /* Base typography & zero horizontal overflow */
    html, body, [data-testid="stAppViewContainer"], .main {{
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
        color: var(--rs-text) !important;
        overflow-x: hidden !important;
        max-width: 100vw !important;
    }}

    h1, h2, h3, .rs-page-title, .rs-kpi-value, .rs-hero-title {{
        font-family: 'Plus Jakarta Sans', 'Inter', sans-serif !important;
    }}

    code, .rs-mono {{
        font-family: 'JetBrains Mono', monospace !important;
        font-size: 0.84em;
    }}

    [data-testid="stAppViewContainer"] {{
        background: {bg_layers} !important;
        background-size: auto, auto, 26px 26px, auto !important;
    }}

    [data-testid="stHeader"] {{
        background: transparent !important;
    }}

    .block-container {{
        padding-top: 1.25rem !important;
        padding-bottom: 3.2rem !important;
        max-width: 1380px !important;
    }}

    /* Sidebar — True SaaS Website Navigation Feel */
    [data-testid="stSidebar"] {{
        background: linear-gradient(180deg, {t['bg_secondary']} 0%, {t['bg_primary']} 100%) !important;
        border-right: 1px solid var(--rs-border) !important;
    }}
    [data-testid="stSidebar"] > div:first-child {{
        padding-top: 0.6rem !important;
        padding-left: 0.75rem !important;
        padding-right: 0.75rem !important;
    }}
    /* Tighten Streamlit's default vertical spacing inside sidebar */
    [data-testid="stSidebar"] [data-testid="stVerticalBlock"] {{
        gap: 0.22rem !important;
    }}
    [data-testid="stSidebar"] .stElementContainer {{
        margin-bottom: 0 !important;
    }}
    .rs-nav-group {{
        font-size: 0.66rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.11em;
        color: var(--rs-text-muted);
        margin: 0.78rem 0 0.22rem 0.55rem;
    }}

    /* Force true left-aligned website nav links (override Streamlit's centered button flex) */
    [data-testid="stSidebar"] .stButton > button {{
        width: 100% !important;
        min-height: 38px !important;
        height: auto !important;
        display: flex !important;
        flex-direction: row !important;
        align-items: center !important;
        justify-content: flex-start !important;
        gap: 0.62rem !important;
        text-align: left !important;
        background: transparent !important;
        color: var(--rs-text-sec) !important;
        border: 1px solid transparent !important;
        border-radius: 10px !important;
        padding: 0.46rem 0.75rem !important;
        font-weight: 500 !important;
        font-size: 0.87rem !important;
        letter-spacing: -0.005em !important;
        box-shadow: none !important;
        transition: background 0.16s ease, color 0.16s ease, border-color 0.16s ease !important;
    }}
    [data-testid="stSidebar"] .stButton > button > div,
    [data-testid="stSidebar"] .stButton > button [data-testid="stMarkdownContainer"] {{
        display: flex !important;
        align-items: center !important;
        justify-content: flex-start !important;
        text-align: left !important;
        width: auto !important;
        margin: 0 !important;
    }}
    [data-testid="stSidebar"] .stButton > button p {{
        text-align: left !important;
        margin: 0 !important;
        font-size: 0.87rem !important;
        line-height: 1.3 !important;
    }}
    [data-testid="stSidebar"] .stButton > button:hover {{
        background: rgba(148, 163, 184, 0.09) !important;
        color: var(--rs-text) !important;
        border-color: transparent !important;
    }}
    [data-testid="stSidebar"] .stButton > button[kind="primary"] {{
        position: relative !important;
        background: linear-gradient(90deg, rgba(139, 92, 246, 0.22) 0%, rgba(99, 102, 241, 0.08) 100%) !important;
        color: var(--rs-text) !important;
        border: 1px solid rgba(139, 92, 246, 0.34) !important;
        border-left: 3px solid var(--rs-cyan) !important;
        font-weight: 600 !important;
        box-shadow: 0 4px 14px rgba(99, 102, 241, 0.14) !important;
    }}
    [data-testid="stSidebar"] .stButton > button[kind="primary"]:hover {{
        background: linear-gradient(90deg, rgba(139, 92, 246, 0.28) 0%, rgba(99, 102, 241, 0.12) 100%) !important;
    }}
    .rs-nav-divider {{
        height: 1px;
        background: var(--rs-border);
        margin: 0.6rem 0.25rem;
    }}

    /* Main Content Buttons */
    .main .stButton > button[kind="primary"],
    .main .stDownloadButton > button {{
        background: linear-gradient(135deg, var(--rs-accent), var(--rs-accent-2)) !important;
        color: #FFFFFF !important;
        border: 1px solid rgba(255, 255, 255, 0.12) !important;
        border-radius: 11px !important;
        padding: 0.58rem 1.25rem !important;
        font-weight: 600 !important;
        letter-spacing: 0.01em;
        box-shadow: 0 8px 22px rgba(99, 102, 241, 0.30) !important;
        transition: all 0.2s ease !important;
    }}
    .main .stButton > button[kind="primary"]:hover,
    .main .stDownloadButton > button:hover {{
        transform: translateY(-1.5px);
        box-shadow: 0 12px 28px rgba(139, 92, 246, 0.40) !important;
        filter: brightness(1.06);
    }}
    .main .stButton > button[kind="secondary"] {{
        background: var(--rs-bg-elevated) !important;
        color: var(--rs-text) !important;
        border: 1px solid var(--rs-border) !important;
        border-radius: 11px !important;
        padding: 0.52rem 1.05rem !important;
        font-weight: 500 !important;
        transition: all 0.18s ease !important;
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
        box-shadow: 0 0 0 3px rgba(139, 92, 246, 0.18) !important;
    }}

    /* File Uploader */
    [data-testid="stFileUploader"] {{
        background: var(--rs-bg-elevated);
        border: 1.5px dashed var(--rs-border-strong);
        border-radius: 16px;
        padding: 1.05rem;
        transition: border-color 0.2s ease, background 0.2s ease;
    }}
    [data-testid="stFileUploader"]:hover {{
        border-color: var(--rs-cyan);
        background: var(--rs-bg-hover);
    }}

    /* Subtle Keyframe Animations */
    @keyframes rsFadeSlideUp {{
        from {{ opacity: 0; transform: translateY(8px); }}
        to {{ opacity: 1; transform: translateY(0); }}
    }}
    @keyframes rsResultPop {{
        0% {{ opacity: 0; transform: scale(0.975) translateY(6px); }}
        100% {{ opacity: 1; transform: scale(1) translateY(0); }}
    }}
    @keyframes rsPulseDot {{
        0%, 100% {{ box-shadow: 0 0 0 0 rgba(34, 197, 94, 0.55); }}
        50% {{ box-shadow: 0 0 0 6px rgba(34, 197, 94, 0); }}
    }}

    /* Brand Card in Sidebar */
    .rs-brand {{
        display: flex;
        align-items: center;
        gap: 0.72rem;
        padding: 0.55rem 0.65rem;
        border-radius: 14px;
        background: linear-gradient(135deg, rgba(139, 92, 246, 0.12), rgba(34, 211, 238, 0.06));
        border: 1px solid var(--rs-border);
        margin-bottom: 0.65rem;
    }}
    .rs-brand-name {{
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 1.05rem;
        font-weight: 800;
        letter-spacing: -0.02em;
        color: var(--rs-text);
        line-height: 1.15;
    }}
    .rs-brand-tag {{
        font-size: 0.70rem;
        color: var(--rs-text-sec);
        line-height: 1.25;
        margin-top: 0.1rem;
    }}

    /* Polished Top Bar */
    .rs-topbar {{
        position: relative;
        overflow: hidden;
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 0.9rem;
        background: linear-gradient(135deg, var(--rs-bg-elevated) 0%, rgba(139, 92, 246, 0.08) 100%);
        backdrop-filter: blur(16px);
        -webkit-backdrop-filter: blur(16px);
        border: 1px solid var(--rs-border);
        border-radius: 18px;
        padding: 1.15rem 1.45rem;
        margin-bottom: 1.35rem;
        box-shadow: var(--rs-shadow);
        animation: rsFadeSlideUp 0.28s ease-out;
    }}
    .rs-topbar::before {{
        content: "";
        position: absolute;
        top: 0;
        left: 0;
        right: 0;
        height: 2px;
        background: linear-gradient(90deg, var(--rs-accent), var(--rs-accent-2), var(--rs-cyan));
        opacity: 0.85;
    }}
    .rs-topbar-brand {{
        display: inline-flex;
        align-items: center;
        gap: 0.45rem;
        font-size: 0.74rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: var(--rs-cyan);
        margin-bottom: 0.28rem;
    }}
    .rs-model-pill {{
        display: inline-flex;
        align-items: center;
        gap: 0.5rem;
        padding: 0.46rem 0.92rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        border: 1px solid var(--rs-border);
        background: var(--rs-bg-secondary);
        color: var(--rs-text);
        white-space: nowrap;
    }}
    .rs-model-pill-ready {{
        border-color: rgba(34, 197, 94, 0.40);
        background: rgba(34, 197, 94, 0.10);
        color: var(--rs-positive);
    }}
    .rs-model-pill-idle {{
        border-color: rgba(148, 163, 184, 0.28);
        background: rgba(148, 163, 184, 0.08);
        color: var(--rs-text-sec);
    }}
    .rs-dot-live {{
        animation: rsPulseDot 2.2s infinite;
    }}
    .rs-breadcrumb {{
        font-size: 0.74rem;
        color: var(--rs-text-muted);
        margin-bottom: 0.24rem;
        display: flex;
        align-items: center;
        gap: 0.4rem;
    }}
    .rs-breadcrumb span.active {{
        color: var(--rs-cyan);
        font-weight: 600;
    }}
    .rs-page-title {{
        font-size: clamp(1.42rem, 2.2vw, 1.92rem);
        font-weight: 800;
        letter-spacing: -0.025em;
        color: var(--rs-text);
        margin: 0;
        line-height: 1.2;
    }}
    .rs-page-subtitle {{
        font-size: 0.91rem;
        color: var(--rs-text-sec);
        margin-top: 0.26rem;
        margin-bottom: 0;
    }}

    /* Executive Hero Banner (Overview) */
    .rs-hero {{
        position: relative;
        overflow: hidden;
        background: linear-gradient(135deg, rgba(139, 92, 246, 0.14) 0%, rgba(17, 24, 43, 0.88) 55%, rgba(34, 211, 238, 0.10) 100%);
        border: 1px solid rgba(139, 92, 246, 0.30);
        border-radius: 20px;
        padding: 1.45rem 1.65rem;
        margin-bottom: 1.25rem;
        box-shadow: var(--rs-shadow);
    }}
    .rs-hero-eyebrow {{
        display: inline-flex;
        align-items: center;
        gap: 0.42rem;
        padding: 0.26rem 0.72rem;
        border-radius: 999px;
        background: rgba(139, 92, 246, 0.18);
        border: 1px solid rgba(139, 92, 246, 0.38);
        color: #C4B5FD;
        font-size: 0.71rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        margin-bottom: 0.65rem;
    }}
    .rs-hero-title {{
        font-size: clamp(1.35rem, 2.2vw, 1.85rem);
        font-weight: 800;
        letter-spacing: -0.025em;
        color: var(--rs-text);
        margin: 0 0 0.35rem 0;
        line-height: 1.2;
    }}
    .rs-pulse-track {{
        width: 100%;
        height: 11px;
        border-radius: 999px;
        background: rgba(148, 163, 184, 0.16);
        overflow: hidden;
        display: flex;
        margin: 0.7rem 0 0.45rem 0;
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
        transition: border-color 0.22s ease, transform 0.22s ease;
    }}
    [data-testid="stPlotlyChart"]:hover {{
        border-color: var(--rs-border-strong);
    }}

    /* Glass Cards */
    .rs-card {{
        position: relative;
        background: var(--rs-bg-elevated);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid var(--rs-border);
        border-radius: 16px;
        padding: 1.2rem 1.3rem;
        box-shadow: var(--rs-shadow);
        transition: transform 0.2s ease, border-color 0.2s ease, background 0.2s ease;
        animation: rsFadeSlideUp 0.34s ease-out;
    }}
    .rs-card:hover {{
        border-color: var(--rs-border-strong);
    }}

    /* KPI Cards with top accent hairline */
    .rs-kpi-card {{
        position: relative;
        overflow: hidden;
        background: var(--rs-bg-elevated);
        backdrop-filter: blur(12px);
        border: 1px solid var(--rs-border);
        border-radius: 16px;
        padding: 1.15rem 1.25rem;
        box-shadow: var(--rs-shadow);
        transition: transform 0.2s ease, border-color 0.2s ease, background 0.2s ease;
        animation: rsFadeSlideUp 0.34s ease-out;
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
        margin-bottom: 0.65rem;
    }}
    .rs-kpi-label {{
        font-size: 0.76rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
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
        font-size: clamp(1.5rem, 2.1vw, 2.02rem);
        font-weight: 800;
        font-variant-numeric: tabular-nums;
        letter-spacing: -0.03em;
        color: var(--rs-text);
        line-height: 1.15;
    }}
    .rs-kpi-sub {{
        font-size: 0.79rem;
        color: var(--rs-text-sec);
        margin-top: 0.38rem;
    }}

    /* Pipeline Stepper (Bulk Analysis / Architecture) */
    .rs-stepper {{
        display: grid;
        grid-template-columns: repeat(3, 1fr);
        gap: 0.75rem;
        margin-bottom: 1.15rem;
    }}
    .rs-step {{
        display: flex;
        align-items: center;
        gap: 0.65rem;
        padding: 0.75rem 0.95rem;
        border-radius: 13px;
        background: var(--rs-bg-elevated);
        border: 1px solid var(--rs-border);
        font-size: 0.82rem;
        color: var(--rs-text-sec);
    }}
    .rs-step-active {{
        border-color: rgba(139, 92, 246, 0.55);
        background: linear-gradient(135deg, rgba(139, 92, 246, 0.14), var(--rs-bg-elevated));
        color: var(--rs-text);
        font-weight: 600;
    }}
    .rs-step-done {{
        border-color: rgba(34, 197, 94, 0.42);
        background: rgba(34, 197, 94, 0.08);
        color: var(--rs-text);
    }}
    .rs-step-num {{
        width: 26px;
        height: 26px;
        border-radius: 8px;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-weight: 700;
        font-size: 0.76rem;
        flex-shrink: 0;
    }}

    /* Architecture Blueprint Flow (4 steps) */
    .rs-arch-grid {{
        display: grid;
        grid-template-columns: repeat(4, 1fr);
        gap: 0.8rem;
        margin: 0.5rem 0 1.1rem 0;
    }}
    .rs-arch-node {{
        background: var(--rs-bg-elevated);
        border: 1px solid var(--rs-border);
        border-radius: 14px;
        padding: 1rem 1.05rem;
        transition: border-color 0.2s ease, transform 0.2s ease;
    }}
    .rs-arch-node:hover {{
        border-color: var(--rs-border-strong);
        transform: translateY(-2px);
    }}

    /* Section Header */
    .rs-section-title {{
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 1.02rem;
        font-weight: 700;
        color: var(--rs-text);
        display: flex;
        align-items: center;
        gap: 0.5rem;
        margin-bottom: 0.2rem;
    }}
    .rs-section-desc {{
        font-size: 0.83rem;
        color: var(--rs-text-sec);
        margin-bottom: 0.82rem;
    }}

    /* Sentiment & Signal Badges */
    .rs-badge {{
        display: inline-flex;
        align-items: center;
        gap: 0.34rem;
        padding: 0.25rem 0.70rem;
        border-radius: 999px;
        font-size: 0.74rem;
        font-weight: 700;
        letter-spacing: 0.03em;
        text-transform: uppercase;
    }}
    .rs-badge-pos {{
        background: rgba(34, 197, 94, 0.14);
        color: var(--rs-positive);
        border: 1px solid rgba(34, 197, 94, 0.36);
    }}
    .rs-badge-neg {{
        background: rgba(244, 63, 94, 0.14);
        color: var(--rs-negative);
        border: 1px solid rgba(244, 63, 94, 0.36);
    }}
    .rs-badge-info {{
        background: rgba(34, 211, 238, 0.12);
        color: var(--rs-cyan);
        border: 1px solid rgba(34, 211, 238, 0.32);
    }}
    .rs-badge-accent {{
        background: rgba(139, 92, 246, 0.14);
        color: var(--rs-accent);
        border: 1px solid rgba(139, 92, 246, 0.34);
    }}
    .rs-token-chip {{
        display: inline-flex;
        align-items: center;
        gap: 0.3rem;
        padding: 0.24rem 0.62rem;
        border-radius: 8px;
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.76rem;
        font-weight: 500;
        margin: 0.18rem 0.25rem 0.18rem 0;
    }}

    /* Prediction Result Hero Banner */
    .rs-result-banner {{
        border-radius: 18px;
        padding: 1.35rem 1.5rem;
        animation: rsResultPop 0.34s cubic-bezier(0.22, 1, 0.36, 1);
        margin-bottom: 0.9rem;
    }}
    .rs-result-pos {{
        background: linear-gradient(135deg, rgba(34, 197, 94, 0.16), rgba(17, 24, 43, 0.72));
        border: 1px solid rgba(34, 197, 94, 0.44);
        box-shadow: 0 12px 32px rgba(34, 197, 94, 0.12);
    }}
    .rs-result-neg {{
        background: linear-gradient(135deg, rgba(244, 63, 94, 0.16), rgba(17, 24, 43, 0.72));
        border: 1px solid rgba(244, 63, 94, 0.44);
        box-shadow: 0 12px 32px rgba(244, 63, 94, 0.12);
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
        transition: width 0.5s ease-out;
    }}

    /* Review Explorer Card (with sentiment accent strip) */
    .rs-review-card {{
        background: var(--rs-bg-elevated);
        border: 1px solid var(--rs-border);
        border-radius: 14px;
        padding: 1.05rem 1.15rem;
        margin-bottom: 0.8rem;
        transition: border-color 0.2s ease, transform 0.2s ease, background 0.2s ease;
        height: 100%;
    }}
    .rs-review-card:hover {{
        border-color: var(--rs-border-strong);
        background: var(--rs-bg-hover);
        transform: translateY(-2px);
    }}
    .rs-review-text {{
        color: var(--rs-text);
        font-size: 0.90rem;
        line-height: 1.56;
        margin: 0.6rem 0 0.7rem 0;
        word-wrap: break-word;
    }}
    .rs-review-meta {{
        display: flex;
        flex-wrap: wrap;
        gap: 0.75rem;
        font-size: 0.76rem;
        color: var(--rs-text-sec);
        padding-top: 0.55rem;
        border-top: 1px solid var(--rs-border);
    }}

    /* Empty State */
    .rs-empty-state {{
        background: var(--rs-bg-elevated);
        border: 1px dashed var(--rs-border-strong);
        border-radius: 18px;
        padding: 2.2rem 1.7rem;
        text-align: center;
        margin: 0.75rem 0 1.1rem 0;
        animation: rsFadeSlideUp 0.32s ease-out;
    }}
    .rs-empty-icon {{
        width: 54px;
        height: 54px;
        margin: 0 auto 0.85rem auto;
        border-radius: 14px;
        background: rgba(139, 92, 246, 0.14);
        border: 1px solid rgba(139, 92, 246, 0.32);
        display: flex;
        align-items: center;
        justify-content: center;
    }}
    .rs-empty-title {{
        font-family: 'Plus Jakarta Sans', sans-serif;
        font-size: 1.10rem;
        font-weight: 700;
        color: var(--rs-text);
        margin-bottom: 0.38rem;
    }}
    .rs-empty-desc {{
        font-size: 0.89rem;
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
        background: rgba(34, 211, 238, 0.07);
        border: 1px solid rgba(34, 211, 238, 0.26);
        border-left: 3px solid var(--rs-cyan);
        border-radius: 12px;
        padding: 0.95rem 1.15rem;
        font-size: 0.85rem;
        color: var(--rs-text-sec);
        line-height: 1.58;
    }}

    /* Sidebar Footer */
    .rs-sidebar-footer {{
        margin-top: 1rem;
        padding-top: 0.85rem;
        border-top: 1px solid var(--rs-border);
        font-size: 0.73rem;
        color: var(--rs-text-muted);
        line-height: 1.45;
    }}
    .rs-status-pill {{
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 0.42rem 0.65rem;
        border-radius: 9px;
        background: rgba(148, 163, 184, 0.06);
        border: 1px solid var(--rs-border);
        font-size: 0.75rem;
        color: var(--rs-text-sec);
        margin-bottom: 0.36rem;
    }}
    .rs-dot {{
        width: 8px;
        height: 8px;
        border-radius: 50%;
        display: inline-block;
        margin-right: 0.4rem;
    }}

    /* Responsive Breakpoints */
    @media (max-width: 900px) {{
        .rs-arch-grid {{
            grid-template-columns: repeat(2, 1fr);
        }}
        .rs-stepper {{
            grid-template-columns: 1fr;
        }}
    }}
    @media (max-width: 768px) {{
        .block-container {{
            padding-left: 0.85rem !important;
            padding-right: 0.85rem !important;
            padding-top: 0.9rem !important;
        }}
        .rs-kpi-card {{
            margin-bottom: 0.65rem;
        }}
        .rs-arch-grid {{
            grid-template-columns: 1fr;
        }}
    }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)


def apply_plotly_theme(fig, theme_mode: str = "dark", height: int = 330):
    """Apply consistent transparent SaaS styling to any Plotly figure."""
    t = get_theme_tokens(theme_mode)
    fig.update_layout(
        template=t["plotly_template"],
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        height=height,
        margin=dict(l=14, r=14, t=30, b=22),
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
