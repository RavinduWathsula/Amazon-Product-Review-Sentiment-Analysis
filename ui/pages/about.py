"""About Project page — Visual Architecture Blueprint & Internship Profile."""

from __future__ import annotations

import streamlit as st

from ui.components import render_page_header, render_section_heading


def render_about_page() -> None:
    """Render project documentation, visual architecture blueprint, and quick-start guide."""
    render_page_header(
        title="About ReviewSense AI",
        subtitle="Codomax Digital Solutions — Week 3 Machine Learning Internship Project.",
        breadcrumb=["ReviewSense AI", "About Project"],
    )

    # Visual 4-Stage Architecture Blueprint
    render_section_heading(
        "System Architecture Blueprint",
        "End-to-end separation between reusable Python ML modules and the Streamlit SaaS UI",
        "cpu",
    )
    st.markdown(
        """
        <div class="rs-arch-grid">
            <div class="rs-arch-node" style="border-top:2px solid #8B5CF6;">
                <div class="rs-mono" style="font-size:0.70rem;color:#A78BFA;font-weight:700;">STAGE 01 · DATA</div>
                <div style="font-weight:700;font-size:0.93rem;color:var(--rs-text);margin:0.25rem 0;">Ingestion &amp; Hygiene</div>
                <div style="font-size:0.79rem;color:var(--rs-text-sec);line-height:1.45;">
                    <code>src/data_loader.py</code> &amp; <code>src/text_preprocessing.py</code> load raw CSVs,
                    remove missing/duplicates, and map 1–5 ratings.
                </div>
            </div>
            <div class="rs-arch-node" style="border-top:2px solid #22D3EE;">
                <div class="rs-mono" style="font-size:0.70rem;color:#22D3EE;font-weight:700;">STAGE 02 · NLP</div>
                <div style="font-weight:700;font-size:0.93rem;color:var(--rs-text);margin:0.25rem 0;">Leak-Free TF-IDF</div>
                <div style="font-size:0.79rem;color:var(--rs-text-sec);line-height:1.45;">
                    <code>src/feature_extraction.py</code> fits unigram + bigram TF-IDF strictly on the 80%
                    training split.
                </div>
            </div>
            <div class="rs-arch-node" style="border-top:2px solid #6366F1;">
                <div class="rs-mono" style="font-size:0.70rem;color:#818CF8;font-weight:700;">STAGE 03 · MODEL</div>
                <div style="font-weight:700;font-size:0.93rem;color:var(--rs-text);margin:0.25rem 0;">Logistic Regression</div>
                <div style="font-size:0.79rem;color:var(--rs-text-sec);line-height:1.45;">
                    <code>src/model_training.py</code> &amp; <code>src/evaluation.py</code> train, save
                    <code>sentiment_pipeline.pkl</code>, and compute real test metrics.
                </div>
            </div>
            <div class="rs-arch-node" style="border-top:2px solid #22C55E;">
                <div class="rs-mono" style="font-size:0.70rem;color:#22C55E;font-weight:700;">STAGE 04 · SAAS UI</div>
                <div style="font-weight:700;font-size:0.93rem;color:var(--rs-text);margin:0.25rem 0;">Streamlit Intelligence</div>
                <div style="font-size:0.79rem;color:var(--rs-text-sec);line-height:1.45;">
                    <code>app.py</code> &amp; <code>ui/</code> deliver live inference, CSV batch jobs,
                    exploration, and business insights.
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns([1.25, 1], gap="medium")

    with c1:
        render_section_heading("Project Overview", "From ML prototype to commercial SaaS interface", "info")
        st.markdown(
            """
            <div class="rs-card" style="line-height:1.7;font-size:0.90rem;color:var(--rs-text-sec);">
                <p style="margin-top:0;">
                    <strong style="color:var(--rs-text);">ReviewSense AI</strong> transforms an Amazon
                    Product Review Sentiment Analysis machine learning project into an executive-ready
                    sentiment intelligence platform built by <strong style="color:var(--rs-text);">Ravindu Wathsula</strong>
                    during the Week 3 Machine Learning Internship at
                    <strong style="color:var(--rs-cyan);">Codomax Digital Solutions</strong>.
                </p>
                <p>
                    Customer reviews are cleaned, vectorized with TF-IDF, and classified into
                    <strong style="color:var(--rs-positive);">Positive</strong> and
                    <strong style="color:var(--rs-negative);">Negative</strong> sentiments using a real
                    trained <strong>Scikit-learn</strong> Logistic Regression pipeline — with zero
                    hardcoded predictions or fabricated metrics.
                </p>
                <p style="margin-bottom:0;">
                    All machine learning stages live in modular Python modules
                    (<code>src/</code> + <code>main.py</code>), cleanly decoupled from the Streamlit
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
            <div class="rs-card" style="line-height:1.95;font-size:0.88rem;color:var(--rs-text-sec);">
                <div><span class="rs-badge rs-badge-accent">Python</span> &nbsp; Core pipeline &amp; application logic</div>
                <div style="margin-top:0.35rem;"><span class="rs-badge rs-badge-info">Streamlit</span> &nbsp; Executive SaaS web interface</div>
                <div style="margin-top:0.35rem;"><span class="rs-badge rs-badge-pos">Scikit-learn</span> &nbsp; TF-IDF + Logistic Regression &amp; Metrics</div>
                <div style="margin-top:0.35rem;"><span class="rs-badge rs-badge-accent">Pandas &amp; NumPy</span> &nbsp; Data wrangling &amp; analytics</div>
                <div style="margin-top:0.35rem;"><span class="rs-badge rs-badge-info">Plotly &amp; Matplotlib</span> &nbsp; Interactive &amp; exported charts</div>
                <div style="margin-top:0.35rem;"><span class="rs-badge rs-badge-pos">Joblib</span> &nbsp; Pipeline serialization &amp; reload</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<div style="height:0.9rem;"></div>', unsafe_allow_html=True)
    render_section_heading(
        "Workflow & CLI Commands",
        "Run the complete ML pipeline or launch the web application in two commands",
        "database",
    )
    st.markdown(
        """
        <div class="rs-card" style="font-size:0.88rem;color:var(--rs-text-sec);line-height:1.75;">
            <ol style="margin:0;padding-left:1.25rem;">
                <li><strong>Dataset:</strong> Place your Amazon reviews <code>.csv</code> inside
                    <code>data/raw/</code> and run <code>python main.py</code> to clean text, exclude
                    neutral 3-star ratings, and save <code>data/processed/cleaned_reviews.csv</code>.</li>
                <li><strong>Trained Model &amp; Reports:</strong> <code>python main.py</code> trains the
                    TF-IDF + Logistic Regression pipeline on the 80% training split, saves
                    <code>models/sentiment_pipeline.pkl</code>, and writes real evaluation reports and
                    charts into <code>outputs/reports/</code> and <code>outputs/charts/</code>.</li>
                <li><strong>Launch Dashboard:</strong> Run <code>streamlit run app.py</code> to explore
                    all 7 interactive intelligence pages.</li>
            </ol>
        </div>
        """,
        unsafe_allow_html=True,
    )
