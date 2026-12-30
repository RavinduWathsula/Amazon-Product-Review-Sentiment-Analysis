"""AI Review Analyzer — Creative Split-Screen Real-Time Sentiment Studio."""

from __future__ import annotations

import html
from datetime import datetime
from typing import Any, Callable, Dict, List, Tuple

import plotly.graph_objects as go
import streamlit as st

from ml.model_manager import ModelManager
from src.model_training import DEFAULT_MODEL_PATH
from src.prediction import predict_sentiment
from ui.components import (
    render_empty_state,
    render_page_header,
    render_prediction_result_card,
    render_section_heading,
)
from ui.icons import render_icon
from ui.styles import apply_plotly_theme, get_theme_tokens

# Example customer review inputs only — never hardcoded predictions
EXAMPLE_REVIEWS: Dict[str, str] = {
    "Positive Example": "This product is amazing. The quality is excellent.",
    "Negative Example": "Very disappointing. The product stopped working.",
    "Detailed Review": (
        "Delivery was fast and the design looks sleek on my desk, though the instruction manual "
        "was a bit unclear at first. Once configured, performance has been smooth, quiet, and "
        "completely reliable for daily work."
    ),
}


def _build_prediction_explanation(
    sentiment: str,
    confidence: float | None,
    confidence_note: str,
    top_signals: List[Tuple[str, float]],
    model_name: str,
) -> str:
    """Generate a transparent explanation grounded strictly in the model's actual output."""
    parts = [
        f"The trained <strong>{html.escape(model_name)}</strong> pipeline transformed your cleaned "
        f"review into TF-IDF unigram/bigram features and classified it as "
        f"<strong>{html.escape(sentiment.upper())}</strong>."
    ]
    if confidence is not None:
        parts.append(
            f"The classifier assigned a predicted class probability of "
            f"<strong>{confidence * 100:.1f}%</strong>. {html.escape(confidence_note)}"
        )
    if top_signals:
        pos_terms = [w for w, wt in top_signals if wt > 0][:3]
        neg_terms = [w for w, wt in top_signals if wt < 0][:3]
        signal_bits = []
        if pos_terms:
            signal_bits.append(
                f"positive-leaning terms ({', '.join(f'<code>{html.escape(t)}</code>' for t in pos_terms)})"
            )
        if neg_terms:
            signal_bits.append(
                f"negative-leaning terms ({', '.join(f'<code>{html.escape(t)}</code>' for t in neg_terms)})"
            )
        if signal_bits:
            parts.append(
                "Key vocabulary weights influencing this decision included " + " and ".join(signal_bits) + "."
            )
    return " ".join(parts)


def _render_confidence_gauge(confidence: float, sentiment: str, theme_mode: str) -> go.Figure:
    """Create a sleek semicircular Plotly radial confidence gauge."""
    t = get_theme_tokens(theme_mode)
    bar_color = t["positive"] if sentiment == "Positive" else t["negative"]
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=round(confidence * 100.0, 1),
            number={"suffix": "%", "font": {"size": 30, "color": bar_color}},
            title={"text": "Model Confidence", "font": {"size": 12, "color": t["text_secondary"]}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": t["text_muted"]},
                "bar": {"color": bar_color, "thickness": 0.30},
                "bgcolor": "rgba(148, 163, 184, 0.12)",
                "borderwidth": 0,
                "steps": [
                    {"range": [0, 50], "color": "rgba(148, 163, 184, 0.08)"},
                    {"range": [50, 75], "color": "rgba(139, 92, 246, 0.12)"},
                    {"range": [75, 100], "color": "rgba(34, 211, 238, 0.12)"},
                ],
            },
        )
    )
    apply_plotly_theme(fig, theme_mode, height=220)
    fig.update_layout(margin=dict(l=18, r=18, t=34, b=10))
    return fig


def render_analyzer_page(
    model_manager: ModelManager,
    on_record_activity: Callable[[Dict[str, Any]], None],
    theme_mode: str = "dark",
) -> None:
    """Render the split-screen AI Review Analyzer Studio connected to src/prediction.py."""
    t = get_theme_tokens(theme_mode)

    render_page_header(
        title="Analyze Customer Sentiment",
        subtitle="Discover what customers really think.",
        breadcrumb=["ReviewSense AI", "AI Review Analyzer"],
    )

    if "analyzer_text" not in st.session_state:
        st.session_state["analyzer_text"] = ""
    if "analyzer_last_result" not in st.session_state:
        st.session_state["analyzer_last_result"] = None

    if not model_manager.is_ready:
        render_empty_state(
            title="Trained Sentiment Model Not Found",
            description=(
                "ReviewSense AI only generates real predictions from your saved Scikit-learn pipeline "
                "(models/sentiment_pipeline.pkl) — never hardcoded outputs. Run python main.py with "
                "your Amazon reviews CSV, or train a model on the Model Performance page."
            ),
            icon_name="cpu",
            hint="Run python main.py or open Model Performance to train & save your model",
        )

    def _load_example(sample: str) -> None:
        st.session_state["analyzer_text"] = sample
        st.session_state["analyzer_last_result"] = None

    def _clear_analyzer() -> None:
        st.session_state["analyzer_text"] = ""
        st.session_state["analyzer_last_result"] = None

    # Split-Screen Studio: Left = Composer, Right = Live Sentiment Intelligence Readout
    col_compose, col_readout = st.columns([1.22, 1.0], gap="large")

    with col_compose:
        render_section_heading(
            "Review Composer",
            "Paste a real Amazon product review or load a quick test prompt.",
            "sparkles",
        )

        ex_cols = st.columns(len(EXAMPLE_REVIEWS), gap="small")
        for col, (label, sample_text) in zip(ex_cols, EXAMPLE_REVIEWS.items()):
            with col:
                st.button(
                    label,
                    key=f"ex_{label}",
                    type="secondary",
                    width="stretch",
                    on_click=_load_example,
                    args=(sample_text,),
                )

        review_text = st.text_area(
            "Review text",
            key="analyzer_text",
            height=195,
            placeholder="Type or paste a customer product review here to analyze its sentiment...",
            label_visibility="collapsed",
        )

        char_count = len(review_text)
        word_count = len(review_text.split()) if review_text.strip() else 0
        read_sec = max(1, int(round(word_count / 3.5))) if word_count > 0 else 0

        st.markdown(
            f"""
            <div class="rs-mono" style="display:flex;justify-content:space-between;flex-wrap:wrap;gap:0.5rem;
                        font-size:0.77rem;color:var(--rs-text-sec);margin:-0.3rem 0 0.7rem 0;">
                <span>Chars: <strong style="color:var(--rs-text);">{char_count:,}</strong> &middot;
                      Words: <strong style="color:var(--rs-text);">{word_count:,}</strong> &middot;
                      Est. read: <strong style="color:var(--rs-text);">{read_sec}s</strong></span>
                <span style="color:var(--rs-text-muted);">Engine: {html.escape(model_manager.model_name)}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        b_go, b_clr = st.columns([1.6, 0.85], gap="small")
        with b_go:
            analyze_clicked = st.button(
                "Analyze Sentiment",
                type="primary",
                width="stretch",
                disabled=not model_manager.is_ready,
            )
        with b_clr:
            st.button(
                "Clear",
                type="secondary",
                width="stretch",
                on_click=_clear_analyzer,
            )

        if analyze_clicked:
            if not review_text.strip():
                st.warning("Please enter a customer review before clicking Analyze Sentiment.")
            else:
                with st.spinner("Running saved Scikit-learn sentiment pipeline..."):
                    try:
                        active_model_path = model_manager.model_path or DEFAULT_MODEL_PATH
                        if model_manager.pipeline is not None:
                            pred_dict = predict_sentiment(
                                review_text,
                                pipeline=model_manager.pipeline,
                                model_path=active_model_path,
                            )
                        else:
                            pred_dict = predict_sentiment(
                                review_text,
                                model_path=active_model_path,
                            )

                        pred_dict["top_signals"] = model_manager._extract_top_signals(pred_dict["cleaned_review"])
                        pred_dict["char_count"] = len(pred_dict["original_review"])
                        pred_dict["word_count"] = len(pred_dict["original_review"].split())
                        pred_dict["token_count"] = len(pred_dict["cleaned_review"].split())
                        st.session_state["analyzer_last_result"] = pred_dict

                        snippet = pred_dict["original_review"][:72] + (
                            "..." if len(pred_dict["original_review"]) > 72 else ""
                        )
                        on_record_activity(
                            {
                                "title": "Single Review Analyzed",
                                "detail": f'"{snippet}"',
                                "sentiment": pred_dict["sentiment"],
                                "count": 1,
                                "timestamp": datetime.now().strftime("%H:%M:%S"),
                            }
                        )
                        st.toast(f"Classification complete: {pred_dict['sentiment'].upper()}")
                    except FileNotFoundError as exc:
                        st.error(f"Saved model not found: {exc}")
                    except ValueError as exc:
                        st.warning(str(exc))
                    except Exception as exc:
                        st.error(f"Prediction failed: {exc}")

    # Right Panel: Live Intelligence Readout
    result: Dict[str, Any] | None = st.session_state.get("analyzer_last_result")
    with col_readout:
        render_section_heading(
            "Live Sentiment Readout",
            "Real-time verdict & probability gauge from your trained model",
            "target",
        )
        if result is None:
            st.markdown(
                f"""
                <div class="rs-card" style="min-height:295px;display:flex;flex-direction:column;
                            align-items:center;justify-content:center;text-align:center;padding:2rem 1.5rem;">
                    <div class="rs-empty-icon" style="margin-bottom:0.8rem;">
                        {render_icon("sparkles", 26, "#8B5CF6")}
                    </div>
                    <div style="font-family:'Plus Jakarta Sans',sans-serif;font-weight:700;font-size:1.05rem;color:var(--rs-text);">
                        Ready to Analyze
                    </div>
                    <div style="font-size:0.84rem;color:var(--rs-text-sec);max-width:320px;margin-top:0.35rem;line-height:1.55;">
                        Enter a customer review on the left or click an example button, then hit
                        <strong>Analyze Sentiment</strong> to inspect the live prediction, confidence gauge,
                        and token-level model weights.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            render_prediction_result_card(
                sentiment=result["sentiment"],
                confidence=result.get("confidence"),
                probabilities=result.get("probabilities", {}),
                model_name=result.get("model_name", model_manager.model_name),
                latency_ms=float(result.get("latency_ms", 0.0)),
                theme_mode=theme_mode,
            )
            if result.get("confidence") is not None:
                fig_gauge = _render_confidence_gauge(
                    float(result["confidence"]),
                    result["sentiment"],
                    theme_mode,
                )
                st.plotly_chart(fig_gauge, width="stretch", config={"displayModeBar": False})

    # Full-width Deep Diagnostics Section (after prediction)
    if result is not None:
        st.markdown('<div style="height:0.55rem;"></div>', unsafe_allow_html=True)

        explanation_html = _build_prediction_explanation(
            sentiment=result["sentiment"],
            confidence=result.get("confidence"),
            confidence_note=result.get("confidence_note", ""),
            top_signals=result.get("top_signals", []),
            model_name=result.get("model_name", model_manager.model_name),
        )
        st.markdown(
            f"""
            <div class="rs-disclaimer" style="margin-bottom:1rem;">
                <strong style="color:var(--rs-text);">Prediction Explanation:</strong><br/>
                {explanation_html}
            </div>
            """,
            unsafe_allow_html=True,
        )

        col_rev, col_sig = st.columns([1.05, 1.15], gap="medium")

        with col_rev:
            render_section_heading("Original vs. Cleaned Review", "Submitted text and model-ready tokens", "message")
            orig_html = html.escape(result.get("original_review", ""))
            clean_preview = html.escape(
                result.get("cleaned_review", "")[:240]
                + ("..." if len(result.get("cleaned_review", "")) > 240 else "")
            )
            signals = result.get("top_signals", [])
            chips_html = ""
            if signals:
                chips = []
                for term, wt in signals:
                    if wt >= 0:
                        chips.append(
                            f'<span class="rs-token-chip" style="background:rgba(34,197,94,0.13);'
                            f'border:1px solid rgba(34,197,94,0.34);color:{t["positive"]};">'
                            f'+ {html.escape(term)} ({wt:+.2f})</span>'
                        )
                    else:
                        chips.append(
                            f'<span class="rs-token-chip" style="background:rgba(244,63,94,0.13);'
                            f'border:1px solid rgba(244,63,94,0.34);color:{t["negative"]};">'
                            f'− {html.escape(term)} ({wt:+.2f})</span>'
                        )
                chips_html = (
                    '<div style="margin-top:0.85rem;">'
                    '<div style="font-size:0.71rem;color:var(--rs-text-muted);text-transform:uppercase;margin-bottom:0.32rem;">'
                    'Detected Signal Tokens</div>'
                    + "".join(chips)
                    + "</div>"
                )

            st.markdown(
                f"""
                <div class="rs-card">
                    <div style="font-size:0.72rem;color:var(--rs-text-muted);text-transform:uppercase;margin-bottom:0.28rem;">
                        Original Customer Review
                    </div>
                    <div style="font-size:0.91rem;color:var(--rs-text);line-height:1.55;margin-bottom:0.85rem;">
                        &ldquo;{orig_html}&rdquo;
                    </div>
                    <div style="font-size:0.72rem;color:var(--rs-text-muted);text-transform:uppercase;margin-bottom:0.25rem;">
                        Preprocessed Model Input
                    </div>
                    <div class="rs-mono" style="font-size:0.80rem;color:var(--rs-text-sec);background:rgba(148,163,184,0.06);
                                border:1px solid var(--rs-border);border-radius:10px;padding:0.6rem 0.75rem;line-height:1.48;">
                        {clean_preview or "—"}
                    </div>
                    {chips_html}
                </div>
                """,
                unsafe_allow_html=True,
            )

        with col_sig:
            render_section_heading(
                "Model Feature Contributions",
                "Top TF-IDF weights driving this classification",
                "cpu",
            )
            signals = result.get("top_signals", [])
            if signals:
                words = [w for w, _ in reversed(signals)]
                weights = [val for _, val in reversed(signals)]
                colors = [t["positive"] if val >= 0 else t["negative"] for val in weights]

                fig_sig = go.Figure(
                    go.Bar(
                        x=weights,
                        y=words,
                        orientation="h",
                        marker_color=colors,
                        hovertemplate="Term: <b>%{y}</b><br>Weight: %{x:.3f}<extra></extra>",
                    )
                )
                fig_sig.update_layout(
                    xaxis_title="Linear Contribution (+ Positive / − Negative)",
                    yaxis_title="",
                )
                apply_plotly_theme(fig_sig, theme_mode, height=275)
                st.plotly_chart(fig_sig, width="stretch", config={"displayModeBar": False})
            else:
                model_file = model_manager.model_path.name if model_manager.model_path else "sentiment_pipeline.pkl"
                st.markdown(
                    f"""
                    <div class="rs-card" style="font-size:0.85rem;color:var(--rs-text-sec);line-height:1.78;">
                        <div><strong>Estimator:</strong> {html.escape(str(result.get('model_name', 'Pipeline')))}</div>
                        <div><strong>Artifact:</strong> <code>{html.escape(model_file)}</code></div>
                        <div><strong>Inference Time:</strong> <span class="rs-mono">{float(result.get('latency_ms', 0.0)):.2f} ms</span></div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
