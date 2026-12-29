# ReviewSense AI — Amazon Product Review Sentiment Analysis

> **Understand Every Customer Opinion.**

An end-to-end Machine Learning and AI SaaS web application that classifies Amazon product reviews into **Positive** and **Negative** sentiments using a Scikit-learn **TF-IDF + Logistic Regression** pipeline, paired with a modern **Streamlit** analytics dashboard.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-TF--IDF%20%2B%20Logistic%20Regression-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-SaaS%20Dashboard-FF4B4B?logo=streamlit&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-Interactive%20Charts-3F4F75?logo=plotly&logoColor=white)

---

## 1. Project Overview

**ReviewSense AI** transforms raw e-commerce customer reviews into structured, actionable sentiment intelligence. The project is architected with a strict separation between its reusable Machine Learning pipeline (`src/` and `main.py`) and its interactive web presentation layer (`ui/` and `app.py`).

Every prediction, evaluation metric, and business insight is generated exclusively from real datasets and trained Scikit-learn artifacts — never hardcoded or simulated.

---

## 2. Internship Information

| Detail | Description |
| :--- | :--- |
| **Organization** | Codomax Digital Solutions |
| **Program** | Machine Learning Internship — Week 3 Project |
| **Project Name** | ReviewSense AI |
| **Project Title** | Amazon Product Review Sentiment Analysis |
| **Author** | Ravindu Wathsula |

---

## 3. Problem Statement

E-commerce platforms such as Amazon receive thousands of unstructured text reviews daily. Manually reading reviews to understand customer satisfaction, recurring product defects, and opinion trends is slow, inconsistent, and difficult to scale.

Organizations need an automated, transparent, and leak-free Natural Language Processing (NLP) workflow capable of:
- Cleaning noisy user-generated review text.
- Classifying customer sentiment accurately into **Positive** and **Negative** categories.
- Evaluating model performance honestly on unseen data.
- Presenting real-time predictions, bulk CSV analysis, and business insights through an accessible web interface.

---

## 4. Project Objectives

1. Build a modular, reusable Python Machine Learning pipeline for binary sentiment classification.
2. Enforce strict data hygiene and zero data leakage (stratified train/test split **before** TF-IDF vectorization).
3. Train, evaluate, and persist a reproducible **TF-IDF + Logistic Regression** Scikit-learn `Pipeline`.
4. Generate real evaluation reports, confusion matrix visualizations, and customer word-pattern insights.
5. Deliver a commercial-grade, responsive **Streamlit** SaaS dashboard supporting single-review inference, bulk CSV classification, review exploration, model performance inspection, and business insights.

---

## 5. Technologies Used

- **Language**: Python
- **Data Processing**: Pandas, NumPy
- **Machine Learning & NLP**: Scikit-learn (`TfidfVectorizer`, `LogisticRegression`, `Pipeline`, `train_test_split`, `sklearn.metrics`), Joblib
- **Data Visualization**: Plotly, Matplotlib
- **Web Application**: Streamlit (custom Dark/Light SaaS design system)

---

## 6. Dataset Description & Source

ReviewSense AI is designed to work with real **Amazon Product Review CSV datasets** (such as public Amazon Product Reviews datasets from Kaggle or Amazon Customer Reviews exports) placed inside `data/raw/`.

- **Dynamic Column Detection**: Rather than hardcoding column names, `src/data_loader.py` dynamically inspects headers and contents to identify review text (e.g., `reviewText`, `review_text`, `Text`, `reviews.text`) and rating/sentiment columns (e.g., `overall`, `Score`, `rating`, `sentiment`).
- **Binary Sentiment Mapping** (when 1–5 star ratings are provided):
  - **4 and 5 stars** → `Positive`
  - **1 and 2 stars** → `Negative`
  - **3 stars** → Treated as `Neutral` and excluded from binary training
- **Existing Labels**: If a dataset already contains binary `Positive`/`Negative` labels, they are validated and reused without inventing labels.
- **Data Integrity**: Original files in `data/raw/` are never overwritten; cleaned datasets are saved separately to `data/processed/cleaned_reviews.csv`.

---

## 7. Project Structure

```text
Task 03/
├── app.py                          # Main Streamlit web application entrypoint
├── main.py                         # End-to-end CLI Machine Learning pipeline runner
├── requirements.txt                # Project Python dependencies
├── README.md                       # Project documentation
├── .gitignore                      # Git ignore rules
├── .streamlit/
│   └── config.toml                 # Streamlit theme & server configuration
├── data/
│   ├── raw/                        # Original unmodified Amazon review CSV datasets
│   └── processed/                  # Cleaned & labeled datasets (cleaned_reviews.csv)
├── models/                         # Saved trained pipeline (sentiment_pipeline.pkl)
├── outputs/
│   ├── charts/                     # Saved Matplotlib charts (confusion_matrix.png)
│   └── reports/                    # Saved evaluation_metrics.json, classification_report.txt, business_insights.json
├── src/                            # Modular core ML pipeline package
│   ├── __init__.py
│   ├── data_loader.py              # CSV loading, encoding fallback, inspection & validation
│   ├── text_preprocessing.py       # Text cleaning, deduplication & binary label creation
│   ├── feature_extraction.py       # Leak-free TF-IDF vectorizer configuration & helpers
│   ├── model_training.py           # Stratified 80/20 split, Pipeline training, save & load
│   ├── evaluation.py               # Real test-set metrics, reports & confusion matrix PNG
│   ├── prediction.py               # Single & bulk inference with predict_proba() confidence
│   └── insights.py                 # Real dataset sentiment ratios & frequent terms
├── ml/                             # Reusable dashboard ML adapter utilities
└── ui/                             # Modular Streamlit SaaS UI package
    ├── icons.py                    # Lucide-style inline SVG icon set
    ├── styles.py                   # Dark Navy (#0B1020) / Light theme & glassmorphism CSS
    ├── components.py               # Sidebar, top bar, KPI cards, review cards, empty states
    └── pages/                      # Dedicated page modules
        ├── overview.py
        ├── analyzer.py
        ├── bulk_analysis.py
        ├── explorer.py
        ├── model_performance.py
        ├── business_insights.py
        └── about.py
```

---

## 8. Text Preprocessing Methodology

Implemented in [`src/text_preprocessing.py`](src/text_preprocessing.py):

1. **Missing Value Removal**: Drops rows with missing, empty, or whitespace-only review text.
2. **Original Text Preservation**: Retains unmodified customer text in `original_review` for display, auditing, and export.
3. **Noise Removal**: Unescapes HTML entities, strips HTML tags and URLs, and removes extraneous special characters while preserving internal contractions (e.g., `don't`).
4. **Consistent Normalization**: Applies Unicode NFKC normalization, lowercasing, and whitespace collapsing into `cleaned_review`.
5. **Deduplication**: Removes duplicate reviews based on normalized `cleaned_review` text (keeping the first occurrence).
6. **Binary Label Preparation**: Maps 4–5 star ratings to `Positive`, 1–2 star ratings to `Negative`, and excludes 3-star neutral reviews. Exports the cleaned dataset to `data/processed/cleaned_reviews.csv` along with a full cleaning summary.

---

## 9. TF-IDF Feature Extraction

Implemented in [`src/feature_extraction.py`](src/feature_extraction.py) using Scikit-learn's `TfidfVectorizer`:

- **N-gram Support**: Unigrams and bigrams (`ngram_range=(1, 2)`) to capture both individual sentiment words and two-word phrases (e.g., *"not good"*, *"fast delivery"*).
- **Vocabulary Control**: Configurable `max_features=15000`, `min_df=2`, `max_df=0.95`, and `sublinear_tf=True` for stable linear feature scaling.
- **Negation Preservation**: Avoids aggressive default stopword removal during vectorization so negation cues remain intact.
- **Leakage Prevention**: Fitted **exclusively** on the training split (`X_train`) and applied via `.transform()` to held-out test and production reviews.

---

## 10. Logistic Regression Model

Implemented in [`src/model_training.py`](src/model_training.py):

- Combines `TfidfVectorizer` and `LogisticRegression` inside a unified `sklearn.pipeline.Pipeline` (`[("tfidf", ...), ("classifier", ...)]`).
- Configured with `solver="lbfgs"`, `max_iter=1000`, and `random_state=42` for convergence and reproducibility.
- **Class Imbalance Handling**: Automatically enables `class_weight="balanced"` when the minority sentiment class represents less than 40% of the training set.
- **Persistence**: Saves the complete fitted pipeline via `joblib` to `models/sentiment_pipeline.pkl`.

---

## 11. Training & Testing Methodology

1. Raw data is loaded and preprocessed into binary `Positive` / `Negative` records (`data/processed/cleaned_reviews.csv`).
2. `split_dataset()` partitions the cleaned text and labels **before** feature extraction using `train_test_split(..., test_size=0.2, stratify=y, random_state=42)`:
   - **80% Training Set**: Used exclusively to fit TF-IDF and train Logistic Regression.
   - **20% Testing Set**: Strictly held out until final evaluation.
3. Stratification verifies that both classes are present and preserves exact class proportions across training and testing splits.

---

## 12. Evaluation Metrics

Implemented in [`src/evaluation.py`](src/evaluation.py) using actual predictions on the unseen 20% test split:

- **Accuracy**: Overall proportion of correctly classified test reviews.
- **Precision**: Share of predicted Positive reviews that are truly Positive.
- **Recall**: Share of actual Positive reviews correctly identified by the model.
- **F1-Score**: Harmonic mean of Precision and Recall (critical for imbalanced review datasets).
- **Confusion Matrix**: 2×2 breakdown of actual vs. predicted sentiments, exported to `outputs/charts/confusion_matrix.png`.
- **Classification Report**: Per-class precision, recall, F1-score, and support, exported to `outputs/reports/classification_report.txt` and `outputs/reports/evaluation_metrics.json`.

> **Note on Results**: Performance numbers are intentionally **not hardcoded** in this README. Exact metrics are computed dynamically when you run `python main.py` on your real Amazon review dataset and are automatically displayed on the **Model Performance** page.

---

## 13. Dashboard Features

Built with Streamlit in [`app.py`](app.py) and [`ui/`](ui/):

- **Overview**: Executive KPI cards (Total Reviews, Positive, Negative, Model Accuracy), Quick Navigation cards, interactive Plotly charts (Positive vs. Negative donut, sentiment distribution, review length summary, top positive/negative words), Dataset Information, Model Status, and Recent Review Predictions.
- **AI Review Analyzer**: Large review text area with character/word counter, example review loaders, real-time classification via `src/prediction.py`, animated Positive/Negative result banner, `predict_proba()` confidence bar with interpretation disclaimer, original review card, prediction explanation, and top TF-IDF feature contribution chart.
- **Bulk Analysis**: Drag-and-drop CSV upload, encoding & column validation, dataset preview, chunked batch inference via `predict_multiple_reviews()`, KPI summary, Plotly distribution chart, results table, and CSV export.
- **Sentiment Explorer**: Keyword search, Positive/Negative filtering, dynamic sorting (by confidence, date, rating, or review length), paginated Review Cards with sentiment & confidence badges, Dataset Table view, and filtered CSV download.
- **Model Performance**: Real Accuracy, Precision, Recall, and F1-Score cards, interactive Confusion Matrix, Classification Report table, TF-IDF & Logistic Regression specifications, beginner-friendly metric guide, and an in-app training studio.
- **Business Insights**: Real dataset sentiment distribution, dataset summary, common positive/negative word charts, customer verbosity patterns, and explicit analytical limitations noting that automated sentiment analysis cannot capture every nuance of customer opinion.
- **About Project**: Architecture overview, tech stack summary, and integration instructions.

---

## 14. Installation Instructions

1. **Clone the repository**:
   ```bash
   git clone https://github.com/RavinduWathsula/Amazon-Product-Review-Sentiment-Analysis.git
   cd Amazon-Product-Review-Sentiment-Analysis
   ```

2. **Create and activate a virtual environment (recommended)**:
   ```powershell
   # Windows PowerShell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
   ```bash
   # macOS / Linux
   python3 -m venv .venv
   source .venv/bin/activate
   ```

3. **Install required dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

---

## 15. How to Run the ML Pipeline

1. Place your Amazon Product Reviews CSV dataset inside `data/raw/`.
2. Execute the complete 11-step ML workflow:
   ```bash
   python main.py
   ```
3. Optional CLI arguments for custom headers or very large CSVs:
   ```bash
   python main.py --file amazon_reviews.csv --text-col reviewText --label-col overall --nrows 50000
   ```

This generates:
- `data/processed/cleaned_reviews.csv`
- `models/sentiment_pipeline.pkl`
- `outputs/reports/evaluation_metrics.json`
- `outputs/reports/classification_report.txt`
- `outputs/reports/business_insights.json`
- `outputs/charts/confusion_matrix.png`

---

## 16. How to Run the Streamlit Application

```bash
streamlit run app.py
```

Open the local URL displayed in your terminal (typically `http://localhost:8501`). If the model or dataset has not been generated yet, ReviewSense AI displays clean empty states guiding you to run `python main.py` or upload a dataset.

---

## 17. Example Predictions

Once your model is trained with `python main.py`, entering sample customer reviews into **AI Review Analyzer** (or calling `predict_sentiment()` in `src/prediction.py`) produces structured predictions from the saved pipeline:

| Example Input Review | Expected Model Output Format |
| :--- | :--- |
| *"This product is amazing. The quality is excellent."* | `sentiment`: Predicted class (`Positive` / `Negative`) + `confidence` from `predict_proba()` + contributing TF-IDF terms |
| *"Very disappointing. The product stopped working."* | `sentiment`: Predicted class (`Positive` / `Negative`) + `confidence` from `predict_proba()` + contributing TF-IDF terms |

> **Confidence Disclaimer**: Returned probabilities represent the Logistic Regression classifier's estimated class confidence — **not** a guaranteed measure of real-world correctness. Predictions are always computed dynamically by the saved model.

---

## 18. Screenshots

> Add your screenshots inside an `assets/` or `outputs/charts/` folder after running `python main.py` and `streamlit run app.py`:

| View | Preview |
| :--- | :--- |
| **Overview Dashboard** | `![Overview Dashboard](assets/overview.png)` |
| **AI Review Analyzer** | `![AI Review Analyzer](assets/analyzer.png)` |
| **Bulk Review Analysis** | `![Bulk Review Analysis](assets/bulk_analysis.png)` |
| **Model Performance & Confusion Matrix** | `![Confusion Matrix](outputs/charts/confusion_matrix.png)` |

---

## 19. Future Improvements

- **Transformer-Based Models**: Integrate fine-tuned transformer classifiers (e.g., DistilBERT / RoBERTa) alongside Logistic Regression for deeper sarcasm and nuance detection.
- **3-Class & Aspect-Based Sentiment**: Expand binary classification to include Neutral sentiment and extract aspect-level opinions (e.g., *battery life*, *shipping*, *build quality*).
- **REST API Deployment**: Expose `src/prediction.py` through a FastAPI microservice with request logging and rate limiting.
- **Cross-Validation & Hyperparameter Tuning**: Add GridSearchCV / StratifiedKFold model comparison in `src/model_training.py`.
- **Automated Model Monitoring**: Track vocabulary drift and confidence distribution shifts on newly uploaded review batches.

---

## 20. Author

**Ravindu Wathsula**  
Machine Learning Intern — Codomax Digital Solutions  
GitHub: [https://github.com/RavinduWathsula](https://github.com/RavinduWathsula)
