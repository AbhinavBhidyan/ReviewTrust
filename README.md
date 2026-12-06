# ReviewTrust — AI-Powered Product Review Fraud Detection & Trust Analysis Platform

**Author:** Abhinav Bhidyan (Roll No.: 500124400 · B.Tech CSE — Data Science, UPES, Dehradun)  
**Project Status:** Phases 1–5 Complete (Supervised ML + Transformer NLP + Evidence-Grounded Gemini GenAI + 6-Page Streamlit App + QA & Evaluation)

---

## 1. Project Overview & Objectives

ReviewTrust is an explainable AI-powered platform for analyzing suspicious product and service reviews. Rather than treating LLM text generation or single uncalibrated scores as absolute fraud verdicts, ReviewTrust separates signals into deterministic JSON **Evidence Packets** and enforces programmatic citation and numerical verification before presenting insights.

- **Phase 1 — Reproducible ML Baseline:** Automated dataset download, Unicode/HTML preprocessing, hotel-grouped anti-leakage splitting (`seed=42`), TF-IDF + Logistic Regression (`models/reviewtrust_logreg_v1.joblib`, **90.34%** Ott held-out test accuracy), and CLI inference.
- **Phase 2 — Advanced NLP & Evidence Engine:** Transformer sentiment (`cardiffnlp/twitter-roberta-base-sentiment-latest`), Sentence Transformer semantic similarity (`sentence-transformers/all-MiniLM-L6-v2`), regex linguistic signals, star-rating vs. sentiment consistency checks, mandatory hotel-to-product domain-shift warnings, and schema-validated Evidence Packets (`schema_version = "1.0.0"`). See [`docs/phase2_technical_report.md`](docs/phase2_technical_report.md).
- **Phase 3 — Evidence-Grounded Generative AI:** Official `google-genai` SDK integration (verified live on `gemini-3.1-flash-lite`), Pydantic schema outputs for review risk explanations, product-level summarization, and experimental comparative summaries, backed by programmatic citation/numeric/prohibited-claim verification (`src/genai/citation_verifier.py`), prompt-injection delimiters, SHA-256 caching, and NLP-only graceful fallback. See [`docs/phase3_technical_report.md`](docs/phase3_technical_report.md).
- **Phase 4 — Interactive Full-Stack Streamlit Dashboard:** Six-page analytics web application (`app/streamlit_app.py`) covering **Dashboard**, **Single Review**, **Bulk Analysis**, **Similarity Explorer**, **GenAI Insights** (explicit button triggers only), and **Model Evaluation**. See [`docs/phase4_technical_report.md`](docs/phase4_technical_report.md).
- **Phase 5 — Scientific Evaluation & Quality Assurance:** Comprehensive audit, out-of-domain retail stress test (`16` reviews), controlled `18`-pair semantic similarity study, sarcasm/truncation sentiment evaluation, tightened citation tolerance (`±0.005`), adversarial QA suite (`8/8`), UI layout/contrast fixes, performance profiling, and `63` passing Pytest tests. See [`docs/phase5_quality_assurance_report.md`](docs/phase5_quality_assurance_report.md).

> **Legacy Heuristic Reference:** The original v2 rule prototype is preserved untouched at [`reviewtrust.py`](reviewtrust.py) and archived at [`legacy/reviewtrust_v2.py`](legacy/reviewtrust_v2.py); it is kept strictly separate from the ML/NLP/GenAI pipeline.

---

## 2. Dataset Source, Redistribution Permissions & Reproducibility

- **Selected Benchmark:** [Ott Deceptive Opinion Spam Corpus v1.4](https://myleott.com/op_spam_v1.4.zip) (`op_spam_v1.4.zip`, Ott et al., ACL 2011 & NAACL-HLT 2013), distributed under **Creative Commons Attribution-NonCommercial-ShareAlike 3.0 Unported (CC BY-NC-SA 3.0)**.
- **License & Git Exclusion Policy:** Because Ott v1.4 carries a **CC BY-NC-SA 3.0** license and large binary artifacts bloat version control, `data/raw/*`, `data/processed/*`, `data/splits/*`, and `models/*.joblib` are excluded via [`.gitignore`](.gitignore) (preserving `.gitkeep` placeholders and [`models/model_metadata.json`](models/model_metadata.json)). Hugging Face caches (`.cache/`), virtual environments (`.venv/`), and `.env` are likewise excluded.
- **Reproducible Local Regeneration:** Running `python main.py --stage all` downloads the official Ott v1.4 archive directly from `myleott.com`, reproduces the exact hotel-grouped `1,118 / 240 / 238` splits (`seed=42`), trains `reviewtrust_logreg_v1.joblib`, and verifies evaluation artifacts. See [`docs/dataset_documentation.md`](docs/dataset_documentation.md).
- **Dataset Counts & Caveats:**
  - `1,600` raw Chicago hotel reviews (`800` deceptive MTurk, `800` truthful TripAdvisor/travel-site) → deduplicated to **`1,596` unique reviews** (`800` deceptive, `796` truthful; `4` exact duplicates removed).
  - Hotel-grouped splits (`14 / 3 / 3` hotels): **Train `1,118`** (`560/558`), **Validation `240`** (`120/120`), **Test `238`** (`120/118`, unseen hotels: `hardrock`, `intercontinental`, `omni`), with `0` hotel or text overlap and max train–test TF-IDF cosine similarity of `0.2368`.
  - **Domain Caveat:** Ott v1.4 contains simulated hotel reviews without reviewer IDs or timestamps; strong Ott performance does **not** establish validated accuracy on real-world e-commerce products.

---

## 3. Repository Architecture

```text
ReviewTrust/
├── app/                         # Phase 4 six-page Streamlit web application
│   ├── streamlit_app.py         # Explicit st.navigation entrypoint
│   ├── components/              # Sidebar, KPI cards, Plotly charts, tables, Evidence viewer
│   ├── pages/                   # Dashboard, Single Review, Bulk Analysis, Similarity, GenAI, Model Eval
│   ├── services/                # Cached analyzer wrappers, CSV validation, session state
│   └── styles/theme.css         # Custom navy/teal SaaS styling
├── docs/                        # Dataset documentation & Phase 2–5 technical/QA reports
├── src/
│   ├── data/                    # Official download, preprocessing & anti-leakage splitting
│   ├── features/                # Word (1-2) + Char-WB (3-5) TF-IDF builder (40k features)
│   ├── models/                  # Training, held-out evaluation & inference wrapper
│   ├── nlp/                     # RoBERTa sentiment, MiniLM similarity, linguistic & rating checks
│   ├── analysis/                # Unified analyze_reviews engine, Evidence Packet & GenAI orchestrator
│   ├── genai/                   # google-genai client, prompts, schemas, citation verifier, comparator
│   ├── evaluation/              # Phase 5 scientific evaluation & performance benchmark suite
│   └── utils/config.py          # Central paths, model IDs & reproducibility constants
├── models/                      # model_metadata.json (trained .joblib regenerated locally)
├── reports/                     # Saved evaluation metrics, error analysis, demo JSONs & figures/
├── tests/                       # 63 automated Pytest unit, integration, AppTest & QA tests
├── .streamlit/config.toml       # CORS, XSRF & localhost security configuration
├── .env.example                 # Safe configuration template (no secrets)
├── main.py                      # End-to-end Phase 1 CLI pipeline entrypoint
└── requirements.txt             # Python dependencies
```

---

## 4. Models, Methodology & Evaluation Results

### Models & Pipeline Stack
1. **Supervised Fraud Baseline (`reviewtrust-tfidf-logreg-v1.0.0`):** Word `(1,2)` + `char_wb` `(3,5)` TF-IDF (`40,000` features, `sublinear_tf=True`, fit on train only) + balanced L2 Logistic Regression (`C=1.0`, `lbfgs`). Emits uncalibrated probabilities (`uncalibrated_logistic_regression_probability`).
2. **Transformer Sentiment (`cardiffnlp/twitter-roberta-base-sentiment-latest`):** Batched CPU 3-class sentiment classification (`negative`, `neutral`, `positive`, capped at `512` tokens with truncation tracking).
3. **Semantic Similarity (`sentence-transformers/all-MiniLM-L6-v2`):** Chunked upper-triangular pairwise cosine similarity (`>= 0.95` very high, `0.85–0.95` potential paraphrase, `0.70–0.85` moderate), strictly excluding self-comparisons.
4. **Evidence-Grounded GenAI (`gemini-3.1-flash-lite` via `google-genai`):** Structured JSON generation conditioned solely on validated Evidence Packets (`schema_version = "1.0.0"`), delimited with `<UNTRUSTED_REVIEW_DATA>` guards and checked by [`src/genai/citation_verifier.py`](src/genai/citation_verifier.py).

### Phase 1 Held-Out Ott Test Results (`n = 238`, Unseen Hotels)
| Metric | Score | Confusion Matrix (`n = 238`) | Count |
| :--- | :--- | :--- | :--- |
| **Accuracy** | **90.34%** (`0.9034`) | True Negative (`truthful`) | **106** |
| **Precision (`deceptive`)** | **90.08%** (`0.9008`) | False Positive | **12** |
| **Recall (`deceptive`)** | **90.83%** (`0.9083`) | False Negative | **11** |
| **F1-Score (`deceptive`)** | **90.46%** (`0.9046`) | True Positive (`deceptive`) | **109** |
| **ROC-AUC / PR-AUC** | **96.57% / 96.81%** | **Macro F1** | **90.33%** |

### Phase 5 Evaluation & Software QA Summary
- **Controlled Semantic Similarity (`18` manually constructed pairs):** Threshold `0.70` achieved Precision **`87.50%`**, Recall **`77.78%`**, F1 **`82.35%`**; threshold `0.85+` achieved **`100.00%`** Precision (`66.67%` Recall). Exploratory grouping signal only.
- **GenAI & Citation Verification:** **`5/5`** live bounded explanations accepted (`0` rejected), Product & Comparative summaries verified (`True`), and **`8/8`** adversarial citation cases passed (including prompt-injection test `INJ_001`).
- **Warm-Cache Performance (macOS ARM64 CPU):** Single review **`39.48 ms`** · 7-review demo **`115.38 ms`** · 35-review batch **`596.41 ms`**.
- **Automated Regression Suite:** **`63 passed, 0 failed, 0 skipped`** (`pytest -v`).

---

## 5. Installation, Data/Model Setup & Launch Instructions

```bash
# 1. Clone the repository and create a virtual environment (Python 3.11+ / 3.13)
git clone https://github.com/AbhinavBhidyan/ReviewTrust.git
cd ReviewTrust
python3 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment variables (optional; omit key to run in NLP-only mode)
cp .env.example .env
# Edit .env locally and set GEMINI_API_KEY=<your_google_ai_studio_key>

# 4. Download Ott v1.4 dataset, build splits & train models/reviewtrust_logreg_v1.joblib
python main.py --stage all

# 5. Launch the 6-page Streamlit web dashboard (http://127.0.0.1:8501)
streamlit run app/streamlit_app.py
```

### Additional CLI & Verification Commands
```bash
# Phase 1 single-review CLI prediction
python -m src.models.predict --text "Clean room, friendly staff, two blocks from transit."

# Phase 2 unified NLP + Evidence Packet demo
python -m src.analysis.review_analyzer --demo

# Phase 3 Gemini GenAI demo (uses NLP-only fallback if GEMINI_API_KEY is unset)
python -m src.analysis.genai_pipeline --demo

# Phase 5 scientific evaluation & full Pytest QA suite
python -m src.evaluation.phase5_eval
pytest -v
```

---

## 6. Known Limitations & Planned Phase 6+ Scope

1. **Hotel-to-Retail Domain Shift:** Uncalibrated Ott hotel classifier predictions on e-commerce products are exploratory indicators (`DOMAIN_SHIFT_WARNING` is emitted on all non-hotel analyses).
2. **Missing Behavioral Metadata:** Reviewer IDs, timestamps, account age, and verified-purchase signals are unavailable in text/CSV inputs.
3. **Verification Scope:** Programmatic checks verify IDs, signal provenance, numeric fidelity (`±0.005`), and prohibited verdict claims, but cannot exhaustively guarantee semantic hallucination freedom.
4. **Planned Future Work:** Probability calibration (Platt/isotonic scaling), labelled multi-domain retail datasets, behavioral/temporal features, and containerized cloud deployment.
