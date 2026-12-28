"""AI Review Analyzer page — the flagship real-time prediction experience."""

from __future__ import annotations

import html
from datetime import datetime
from typing import Any, Callable, Dict, List

import plotly.graph_objects as go
import streamlit as st

from ml.model_manager import ModelManager, PredictionResult
from ui.components import (
    render_empty_state,
    render_page_header,
    render_prediction_result_card,
    render_section_heading,
)
from ui.styles import apply_plotly_theme, get_theme_tokens

EXAMPLE_REVIEWS: Dict[str, str] = {
    "Positive Example": (
        "Exceeded every expectation. The build quality feels sturdy, setup took less than "
        "five minutes, and battery life easily lasts all week. Easily one of the best value "
        "purchases I have made on Amazon this year."
    ),
    "Negative Example": (
        "Very disappointed with this item. It stopped working after just four days of light "
        "use, the packaging arrived damaged, and customer support never responded to my "
        "replacement request. Definitely not worth the price."
    ),
    "Detailed Review": (
        "Delivery was fast and the design looks sleek on my desk, though the instruction manual "
        "was a bit unclear at first. Once configured, performance has been smooth, quiet, and "
        "completely reliable for daily work."
    ),
}


def render_analyzer_page(
    model_manager: ModelManager,
    on_record_activity: Callable[[Dict[str, Any]], None],
    theme_mode: str = "dark",
) -> None:
    """Render the interactive AI Review Analyzer page."""
    t = get_theme_tokens(theme_mode)

    render_page_header(
        title="AI Review Analyzer",
        subtitle="Classify individual customer reviews in real time using your trained Scikit-learn model.",
        breadcrumb=["ReviewSense AI", "AI Review Analyzer"],
    )

    if "analyzer_text" not in st.session_state:
        st.session_state["analyzer_text"] = ""
    if "analyzer_last_result" not in st.session_state:
        st.session_state["analyzer_last_result"] = None

    # Model readiness notice if no real model exists yet
    if not model_manager.is_ready:
        render_empty_state(
            title="Trained Sentiment Model Not Found",
            description=(
                "ReviewSense AI only generates real predictions from a trained Scikit-learn model — "
                "never simulated outputs. Place your trained .joblib or .pkl model inside the models/ "
                "folder, or train a model on your Amazon reviews CSV in the Model Performance page."
            ),
            icon_name="cpu",
            hint="Go to Model Performance to train on a CSV, or drop your model into models/",
        )

    # Example Review Quick-Load Buttons
    render_section_heading(
        "Customer Review Input",
        "Paste an Amazon product review or load a realistic example below.",
        "sparkles",
    )

    ex_cols = st.columns(len(EXAMPLE_REVIEWS), gap="small")
    for col, (label, sample_text) in zip(ex_cols, EXAMPLE_REVIEWS.items()):
        with col:
            if st.button(label, key=f"ex_{label}", type="secondary", use_container_width=True):
                st.session_state["analyzer_text"] = sample_text
                st.session_state["analyzer_last_result"] = None
                st.rerun()

    review_text = st.text_area(
        "Review text",
        key="analyzer_text",
        height=175,
        placeholder="Type or paste a customer product review here to analyze its sentiment...",
        label_visibility="collapsed",
    )

    char_count = len(review_text)
    word_count = len(review_text.split()) if review_text.strip() else 0

    meta_left, meta_right = st.columns([2, 1])
    with meta_left:
        st.markdown(
            f'<div style="font-size:0.80rem;color:var(--rs-text-sec);margin-top:-0.35rem;">'
            f"Characters: <strong style='color:var(--rs-text);'>{char_count:,}</strong> &nbsp;·&nbsp; "
            f"Words: <strong style='color:var(--rs-text);'>{word_count:,}</strong>"
            f"</div>",
            unsafe_allow_html=True,
        )
    with meta_right:
        status_label = f"Engine: {model_manager.model_name}" if model_manager.is_ready else "Engine: Not Loaded"
        st.markdown(
            f'<div style="font-size:0.78rem;color:var(--rs-text-muted);text-align:right;margin-top:-0.35rem;">'
            f"{html.escape(status_label)}</div>",
            unsafe_allow_html=True,
        )

    st.markdown('<div style="height:0.45rem;"></div>', unsafe_allow_html=True)
    btn_analyze, btn_clear, _spacer = st.columns([1.4, 0.8, 2.5], gap="small")

    analyze_clicked = False
    with btn_analyze:
        analyze_clicked = st.button(
            "Analyze Sentiment",
            type="primary",
            use_container_width=True,
            disabled=not model_manager.is_ready,
        )
    with btn_clear:
        if st.button("Clear", type="secondary", use_container_width=True):
            st.session_state["analyzer_text"] = ""
            st.session_state["analyzer_last_result"] = None
            st.rerun()

    if analyze_clicked:
        if not review_text.strip():
            st.warning("Please enter a customer review before running sentiment analysis.")
        else:
            with st.spinner("Running trained Scikit-learn sentiment pipeline..."):
                try:
                    result = model_manager.predict_single(review_text)
                    st.session_state["analyzer_last_result"] = result
                    snippet = review_text.strip()[:72] + ("..." if len(review_text.strip()) > 72 else "")
                    on_record_activity(
                        {
                            "title": "Single Review Analyzed",
                            "detail": f'"{snippet}"',
                            "sentiment": result.sentiment,
                            "count": 1,
                            "timestamp": datetime.now().strftime("%H:%M:%S"),
                        }
                    )
                    st.toast(f"Classification complete: {result.sentiment.upper()}")
                except Exception as exc:
                    st.error(f"Prediction failed: {exc}")

    # Render Prediction Output
    result: PredictionResult | None = st.session_state.get("analyzer_last_result")
    if result is not None:
        render_prediction_result_card(
            sentiment=result.sentiment,
            confidence=result.confidence,
            probabilities=result.probabilities,
            model_name=result.model_name,
            latency_ms=result.latency_ms,
            theme_mode=theme_mode,
        )

        # Two-column breakdown: Review Summary & Model Signal Breakdown
        col_sum, col_info = st.columns([1, 1.15], gap="medium")

        with col_sum:
            render_section_heading("Review Summary", "Text statistics & preprocessing output", "message")
            cleaned_preview = html.escape(result.cleaned_text[:220] + ("..." if len(result.cleaned_text) > 220 else ""))
            st.markdown(
                f"""
                <div class="rs-card">
                    <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:0.75rem;margin-bottom:0.9rem;">
                        <div>
                            <div style="font-size:0.73rem;color:var(--rs-text-muted);text-transform:uppercase;">Characters</div>
                            <div style="font-size:1.2rem;font-weight:700;color:var(--rs-text);">{result.char_count:,}</div>
                        </div>
                        <div>
                            <div style="font-size:0.73rem;color:var(--rs-text-muted);text-transform:uppercase;">Words</div>
                            <div style="font-size:1.2rem;font-weight:700;color:var(--rs-text);">{result.word_count:,}</div>
                        </div>
                        <div>
                            <div style="font-size:0.73rem;color:var(--rs-text-muted);text-transform:uppercase;">Clean Tokens</div>
                            <div style="font-size:1.2rem;font-weight:700;color:var(--rs-text);">{result.token_count:,}</div>
                        </div>
                    </div>
                    <div style="font-size:0.76rem;color:var(--rs-text-muted);margin-bottom:0.25rem;text-transform:uppercase;">
                        Preprocessed Input Sent to Model
                    </div>
                    <div style="font-size:0.84rem;color:var(--rs-text-sec);background:rgba(148,163,184,0.06);
                                border:1px solid var(--rs-border);border-radius:10px;padding:0.65rem 0.8rem;line-height:1.5;">
                        {cleaned_preview or "—"}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with col_info:
            render_section_heading(
                "Model Prediction Information",
                "Estimator metadata & top contributing terms",
                "cpu",
            )
            if result.top_signals:
                words = [w for w, _ in reversed(result.top_signals)]
                weights = [val for _, val in reversed(result.top_signals)]
                colors = [t["positive"] if val >= 0 else t["negative"] for val in weights]

                fig_sig = go.Figure(
                    go.Bar(
                        x=weights,
                        y=words,
                        orientation="h",
                        marker_color=colors,
                        hovertemplate="Term: <b>%{y}</b><br>Contribution: %{x:.3f}<extra></extra>",
                    )
                )
                fig_sig.update_layout(
                    xaxis_title="Weight (+ Positive / − Negative)",
                    yaxis_title="",
                )
                apply_plotly_theme(fig_sig, theme_mode, height=230)
                st.plotly_chart(fig_sig, use_container_width=True, config={"displayModeBar": False})
            else:
                model_file = model_manager.model_path.name if model_manager.model_path else "In-memory"
                st.markdown(
                    f"""
                    <div class="rs-card">
                        <div style="font-size:0.86rem;color:var(--rs-text-sec);line-height:1.7;">
                            <div><strong>Estimator:</strong> {html.escape(result.model_name)}</div>
                            <div><strong>Artifact:</strong> {html.escape(model_file)}</div>
                            <div><strong>Inference Time:</strong> {result.latency_ms:.2f} ms</div>
                            <div style="margin-top:0.45rem;color:var(--rs-text-muted);font-size:0.80rem;">
                                Per-term linear coefficients are shown automatically for linear TF-IDF models
                                such as Logistic Regression.
                            </div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
