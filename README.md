# ReviewSense AI
**Understand Every Customer Opinion.**

ReviewSense AI transforms the Week 3 **Amazon Product Review Sentiment Analysis** machine learning project into a commercial-grade AI sentiment intelligence web application built with **Python, Streamlit, Scikit-learn, Pandas, NumPy, Matplotlib, and Plotly**.

## Project Structure

```text
Task 03/
├── app.py                      # Main Streamlit application entrypoint
├── requirements.txt            # Python dependencies
├── .streamlit/config.toml      # Deep Navy base theme & Streamlit config
├── data/                       # Place Amazon product reviews CSV here
├── models/                     # Place trained .joblib/.pkl model & metrics.json here
├── ml/                         # Reusable ML package (decoupled from UI)
│   ├── preprocessing.py        # Text cleaning & column auto-detection
│   ├── model_manager.py        # Auto-discovery, loading & real-time inference
│   ├── trainer.py              # TF-IDF + Logistic Regression / Naive Bayes training & metrics
│   └── analytics.py            # Real-dataset KPIs, trends, products & word analytics
└── ui/                         # Modular Streamlit UI package
    ├── icons.py                # Lucide-style inline SVG icons
    ├── styles.py               # Dark (#0B1020) / Light theme, glassmorphism, animations
    ├── components.py           # Sidebar, header, breadcrumbs, KPI cards, empty states
    └── pages/                  # Seven dedicated page modules
        ├── overview.py
        ├── analyzer.py
        ├── bulk_analysis.py
        ├── explorer.py
        ├── model_performance.py
        ├── business_insights.py
        └── about.py
```

## Quick Start

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the application:
   ```bash
   streamlit run app.py
   ```
3. Connect your Week 3 dataset and/or trained model:
   - Drop your Amazon reviews `.csv` into `data/`
   - Drop your trained Scikit-learn `.joblib` or `.pkl` model (and optional `metrics.json`) into `models/`
   - Or open **Model Performance** inside the app, upload any labeled Amazon reviews CSV, and train/evaluate a real Scikit-learn pipeline directly.
