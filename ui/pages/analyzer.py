"""AI Review Analyzer page — real-time prediction powered by src/prediction.py."""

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


def render_analyzer_page(
    model_manager: ModelManager,
    on_record_activity: Callable[[Dict[str, Any]], None],
    theme_mode: str = "dark",
) -> None:
    """Render the interactive AI Review Analyzer page connected to src/prediction.py."""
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

    # Model readiness notice if no real saved model exists yet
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

    # Example Review Quick-Load Buttons
    render_section_heading(
        "Customer Review Input",
        "Enter an Amazon product review below or load an example review to test the trained model.",
        "sparkles",
    )

    def _load_example(sample: str) -> None:
        st.session_state["analyzer_text"] = sample
        st.session_state["analyzer_last_result"] = None

    def _clear_analyzer() -> None:
        st.session_state["analyzer_text"] = ""
        st.session_state["analyzer_last_result"] = None

    ex_cols = st.columns(len(EXAMPLE_REVIEWS), gap="small")
    for col, (label, sample_text) in zip(ex_cols, EXAMPLE_REVIEWS.items()):
        with col:
            st.button(
                label,
                key=f"ex_{label}",
                type="secondary",
                use_container_width=True,
                on_click=_load_example,
                args=(sample_text,),
            )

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
        st.button(
            "Clear",
            type="secondary",
            use_container_width=True,
            on_click=_clear_analyzer,
        )

    if analyze_clicked:
        if not review_text.strip():
            st.warning("Please enter a customer review before clicking Analyze Sentiment.")
        else:
            with st.spinner("Running saved Scikit-learn sentiment pipeline..."):
                try:
                    # Delegate real prediction to src/prediction.py using the actual saved model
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

                    # Extract linear model feature weights for transparent explanation if supported
                    top_signals = model_manager._extract_top_signals(pred_dict["cleaned_review"])
                    pred_dict["top_signals"] = top_signals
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

    # Render Prediction Output
    result: Dict[str, Any] | None = st.session_state.get("analyzer_last_result")
    if result is not None:
        render_prediction_result_card(
            sentiment=result["sentiment"],
            confidence=result.get("confidence"),
            probabilities=result.get("probabilities", {}),
            model_name=result.get("model_name", model_manager.model_name),
            latency_ms=float(result.get("latency_ms", 0.0)),
            theme_mode=theme_mode,
        )

        # Prediction Explanation Card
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

        # Two-column breakdown: Original & Cleaned Review + Model Signal Weights
        col_rev, col_sig = st.columns([1.05, 1.15], gap="medium")

        with col_rev:
            render_section_heading("Original Review & Text Summary", "Submitted review and cleaned tokens", "message")
            orig_html = html.escape(result.get("original_review", ""))
            clean_preview = html.escape(
                result.get("cleaned_review", "")[:240]
                + ("..." if len(result.get("cleaned_review", "")) > 240 else "")
            )
            st.markdown(
                f"""
                <div class="rs-card">
                    <div style="font-size:0.74rem;color:var(--rs-text-muted);text-transform:uppercase;margin-bottom:0.3rem;">
                        Original Customer Review
                    </div>
                    <div style="font-size:0.92rem;color:var(--rs-text);line-height:1.55;margin-bottom:0.9rem;">
                        &ldquo;{orig_html}&rdquo;
                    </div>
                    <div style="display:grid;grid-template-columns:repeat(3,1fr);gap:0.75rem;margin-bottom:0.85rem;">
                        <div>
                            <div style="font-size:0.72rem;color:var(--rs-text-muted);text-transform:uppercase;">Characters</div>
                            <div style="font-size:1.15rem;font-weight:700;color:var(--rs-text);">{result.get('char_count', 0):,}</div>
                        </div>
                        <div>
                            <div style="font-size:0.72rem;color:var(--rs-text-muted);text-transform:uppercase;">Words</div>
                            <div style="font-size:1.15rem;font-weight:700;color:var(--rs-text);">{result.get('word_count', 0):,}</div>
                        </div>
                        <div>
                            <div style="font-size:0.72rem;color:var(--rs-text-muted);text-transform:uppercase;">Clean Tokens</div>
                            <div style="font-size:1.15rem;font-weight:700;color:var(--rs-text);">{result.get('token_count', 0):,}</div>
                        </div>
                    </div>
                    <div style="font-size:0.72rem;color:var(--rs-text-muted);text-transform:uppercase;margin-bottom:0.25rem;">
                        Preprocessed Input
                    </div>
                    <div style="font-size:0.82rem;color:var(--rs-text-sec);background:rgba(148,163,184,0.06);
                                border:1px solid var(--rs-border);border-radius:10px;padding:0.6rem 0.75rem;line-height:1.45;">
                        {clean_preview or "—"}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with col_sig:
            render_section_heading(
                "Model Feature Contributions",
                "Top TF-IDF terms influencing this prediction",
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
                apply_plotly_theme(fig_sig, theme_mode, height=265)
                st.plotly_chart(fig_sig, use_container_width=True, config={"displayModeBar": False})
            else:
                model_file = model_manager.model_path.name if model_manager.model_path else "sentiment_pipeline.pkl"
                st.markdown(
                    f"""
                    <div class="rs-card">
                        <div style="font-size:0.86rem;color:var(--rs-text-sec);line-height:1.75;">
                            <div><strong>Estimator:</strong> {html.escape(str(result.get('model_name', 'Pipeline')))}</div>
                            <div><strong>Artifact:</strong> <code>{html.escape(model_file)}</code></div>
                            <div><strong>Inference Time:</strong> {float(result.get('latency_ms', 0.0)):.2f} ms</div>
                            <div style="margin-top:0.45rem;color:var(--rs-text-muted);font-size:0.80rem;">
                                Per-term linear feature weights appear automatically when using a TF-IDF + Logistic Regression pipeline.
                            </div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
