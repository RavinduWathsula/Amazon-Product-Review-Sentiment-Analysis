"""About Project page for ReviewSense AI."""

from __future__ import annotations

import streamlit as st

from ui.components import render_page_header, render_section_heading


def render_about_page() -> None:
    """Render project documentation, architecture, and integration guide."""
    render_page_header(
        title="About ReviewSense AI",
        subtitle="Week 3 Machine Learning Internship Project — Amazon Product Review Sentiment Intelligence.",
        breadcrumb=["ReviewSense AI", "About Project"],
    )

    c1, c2 = st.columns([1.25, 1], gap="medium")

    with c1:
        render_section_heading("Project Overview", "From ML prototype to commercial SaaS interface", "info")
        st.markdown(
            """
            <div class="rs-card" style="line-height:1.68;font-size:0.91rem;color:var(--rs-text-sec);">
                <p style="margin-top:0;">
                    <strong style="color:var(--rs-text);">ReviewSense AI</strong> transforms an Amazon
                    Product Review Sentiment Analysis machine learning project into an executive-ready
                    sentiment intelligence platform.
                </p>
                <p>
                    Customer reviews are cleaned, vectorized with TF-IDF, and classified into
                    <strong style="color:var(--rs-positive);">Positive</strong> and
                    <strong style="color:var(--rs-negative);">Negative</strong> sentiments using a real
                    trained <strong>Scikit-learn</strong> model — supporting single-review diagnostics,
                    high-volume CSV batch analysis, interactive exploration, model evaluation, and
                    real-dataset business insights.
                </p>
                <p style="margin-bottom:0;">
                    All machine learning pipeline stages live in modular, reusable Python modules
                    (<code>src/</code> + <code>main.py</code>), cleanly separated from the Streamlit
                    presentation layer (<code>ui/</code> + <code>app.py</code>).
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c2:
        render_section_heading("Technology Stack", "Core libraries powering ReviewSense AI", "cpu")
        st.markdown(
            """
            <div class="rs-card" style="line-height:1.85;font-size:0.89rem;color:var(--rs-text-sec);">
                <div><span class="rs-badge rs-badge-accent">Python</span> &nbsp; Core application & ML logic</div>
                <div style="margin-top:0.4rem;"><span class="rs-badge rs-badge-info">Streamlit</span> &nbsp; Interactive SaaS web interface</div>
                <div style="margin-top:0.4rem;"><span class="rs-badge rs-badge-pos">Scikit-learn</span> &nbsp; TF-IDF + Classification & Metrics</div>
                <div style="margin-top:0.4rem;"><span class="rs-badge rs-badge-accent">Pandas & NumPy</span> &nbsp; Data wrangling & batch analytics</div>
                <div style="margin-top:0.4rem;"><span class="rs-badge rs-badge-info">Plotly & Matplotlib</span> &nbsp; Interactive data visualizations</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<div style="height:0.9rem;"></div>', unsafe_allow_html=True)
    render_section_heading(
        "Connecting Your Existing Dataset & Trained Model",
        "Zero-friction auto-discovery for Week 3 ML artifacts",
        "database",
    )
    st.markdown(
        """
        <div class="rs-card" style="font-size:0.89rem;color:var(--rs-text-sec);line-height:1.7;">
            <ol style="margin:0;padding-left:1.25rem;">
                <li><strong>Dataset:</strong> Drop your Amazon reviews <code>.csv</code> file into
                    <code>data/raw/</code> and run <code>python main.py</code> to clean text, exclude
                    neutral 3-star ratings, and save <code>data/processed/cleaned_reviews.csv</code>.</li>
                <li><strong>Trained Model &amp; Reports:</strong> Running <code>python main.py</code>
                    trains the TF-IDF + Logistic Regression pipeline on the 80% training split, saves
                    <code>models/sentiment_pipeline.pkl</code>, and writes real evaluation reports and
                    charts into <code>outputs/reports/</code> and <code>outputs/charts/</code>.</li>
                <li><strong>Or Train Directly in the App:</strong> Open <strong>Model Performance</strong>,
                    upload any labeled Amazon reviews CSV, and click <em>Train &amp; Evaluate Model</em> to
                    train and evaluate a Scikit-learn pipeline directly in the dashboard.</li>
            </ol>
        </div>
        """,
        unsafe_allow_html=True,
    )
