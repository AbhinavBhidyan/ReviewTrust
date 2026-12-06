# ReviewTrust — Phase 4 Technical Report (Streamlit Web Application)

**Author:** Abhinav Bhidyan (B.Tech CSE — Data Science, UPES)  
**Scope:** Phase 4 of 6 — Full-Stack Streamlit Analytics Application  
**Stack:** `streamlit==1.67.0`, `plotly==7.2.0`, `pandas==3.1.1`, `scikit-learn==1.9.1`, `transformers==5.24.1`, `sentence-transformers==6.3.0`, `google-genai==3.6.1`

---

## 1. Application Architecture & Navigation

Built using Streamlit's explicit `st.navigation(...)` multipage router in `app/streamlit_app.py`:

```text
app/
├── streamlit_app.py               # Entrypoint, theme loading, session init, st.navigation
├── components/
│   ├── navigation.py              # Sidebar status, active data/Gemini indicator, reset button
│   ├── metric_cards.py            # Hero header, rounded KPI cards, badges, domain-shift banner
│   ├── charts.py                  # Interactive Plotly charts & confusion matrix heatmap
│   ├── review_tables.py           # Search/facet filtering and formatted DataFrame renderer
│   └── evidence_viewer.py         # Safe Evidence Packet & citation-verified Gemini viewer
├── pages/
│   ├── dashboard.py               # Overview KPIs, empty/demo state, interactive Plotly charts
│   ├── single_review.py           # Individual review analyzer + optional batch comparison + GenAI
│   ├── bulk_analysis.py           # CSV upload/template, demo batch, pasted reviews, exports
│   ├── similarity_explorer.py     # Duplicates, paraphrases, side-by-side inspector, heatmap
│   ├── genai_insights.py          # Explicit-trigger Gemini explanations, summaries, comparison
│   └── model_evaluation.py        # Dynamic Phase 1 Ott metrics, plots, splits, error analysis
├── services/
│   └── analysis_service.py        # Model caching, CSV/paste validation, wrappers, exports
└── styles/
    └── theme.css                  # Deep navy/slate + teal SaaS theme styling
```

---

## 2. Backend Integration & Caching

- **Phase 1 ML (`ReviewTrustPredictor`):** Preserved unmodified (`models/reviewtrust_logreg_v1.joblib`). Scores are explicitly labelled `Uncalibrated Score` (`uncalibrated_logistic_regression_probability`).
- **Phase 2 NLP (`ReviewAnalyzer`):** Loaded once per server via `@st.cache_resource` in `get_cached_review_analyzer()` (`app/services/analysis_service.py`), reusing RoBERTa sentiment (`cardiffnlp/twitter-roberta-base-sentiment-latest`) and MiniLM embeddings (`sentence-transformers/all-MiniLM-L6-v2`) across reruns and pages.
- **Phase 3 GenAI (`GeminiClient`, `explain_review_evidence`, `summarize_product_reviews`, `compare_product_summaries`):**
  - Strictly triggered by explicit user button clicks (`Generate Gemini Explanation`, `Generate Product Review Summary`, `Generate Comparative Summary`) — never fired automatically on Streamlit reruns.
  - Session state stores generated explanations, summaries, and accumulated token/cache counts (`session_token_usage`), clearing stale GenAI results whenever the active batch or single review changes.
  - When `GEMINI_API_KEY` is missing or invalid, NLP analysis continues uninterrupted with a clear non-blocking warning.

---

## 3. CSV Input Format & Validation Rules

- **Downloadable Template:** Available directly on the **Bulk Analysis** page (`reviewtrust_template.csv`).
- **Supported Columns:**
  - `text` (required; `review_text` accepted as fallback alias)
  - `review_id` (optional; auto-generates `REV_001`, `REV_002`, ... when omitted)
  - `rating` (optional; validated `1–5` numeric)
  - `product_category` (optional; defaults to user-selected category)
- **Safety Bounds & Validation:**
  - Maximum file size: `2 MB`; maximum rows per local batch: `150` (`MAX_BULK_REVIEWS = 150`).
  - Handles UTF-8 BOM and Latin-1 malformed Unicode gracefully; rejects empty files, missing text column, invalid ratings, and duplicate `review_id`s.
  - Similarity matrix heatmap is rendered only for small batches (`2 <= n <= 35`) to prevent unreadable visualizations.

---

## 4. Launch Instructions

```bash
source .venv/bin/activate
streamlit run app/streamlit_app.py
```

---

## 5. Verification & Performance Observations

- **Automated Pytest Suite (`.venv/bin/pytest -v`):**
  - **57 passed, 0 failed, 0 skipped** in `11.62s` (covering Phase 1–3 regression tests, live Gemini integration, CSV validation/error paths, exports, session state, and Streamlit `AppTest` rendering across all 6 pages).
- **Live Server & Interactive Smoke Verification:**
  - Started `.venv/bin/streamlit run app/streamlit_app.py --server.port 8501 --server.headless true`.
  - `GET http://localhost:8501/_stcore/health` → `200 ok`; `GET http://localhost:8501` → `200` (`7863` bytes HTML in `19.82 ms`).
  - Interactive `AppTest` smoke run:
    - Dashboard initial render: `2737.77 ms` (`0` exceptions).
    - Demo dataset click (7 reviews end-to-end NLP + models cold-to-warm in `AppTest`): `8362.22 ms` total (`~5.6s` NLP load+analysis, `0` exceptions).
    - Single Review submit + live `gemini-3.1-flash-lite` explanation click: `0` exceptions, `[]` errors.
- **Visual Browser Limitation:**
  - Delegated live Chrome inspection to the `browser` subagent, which reported that the `chrome_devtools` MCP server/tools are unavailable in this environment. Consequently, pixel-level visual screenshots in Chrome were not captured; functional UI verification was performed via Streamlit's `AppTest` + HTTP health checks.

---

## 6. Known Limitations

1. **Hotel-to-Product Domain Shift:** Phase 1 classifier predictions on retail products remain exploratory risk indicators (`DOMAIN_SHIFT_WARNING` displayed on every non-hotel analysis).
2. **Uncalibrated ML Probabilities & Provisional Thresholds:** Phase 1 scores are uncalibrated, and similarity bands (`0.70 / 0.85 / 0.95`) and experimental exclusion thresholds (`0.50`) are unvalidated heuristics.
3. **Local MVP Batch Limits:** Bounded to `150` reviews per batch (`2 MB` CSV) for local macOS CPU responsiveness.
4. **No Visual Screenshot Capture:** Blocked on missing `chrome_devtools` MCP connection in this environment.
