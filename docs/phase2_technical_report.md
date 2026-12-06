# ReviewTrust — Phase 2 Technical Report

**Author:** Abhinav Bhidyan (B.Tech CSE — Data Science, UPES)  
**Scope:** Phase 2 of 6 — Advanced NLP, Semantic Similarity & Evidence Packet Engine  
**Status:** Implemented & Verified (Gemini API, Streamlit UI, and deployment remain **Planned** for later phases)

---

## 1. Capability Classification

- **Implemented (Working & Tested):**
  - Preserved Phase 1 TF-IDF + Logistic Regression classifier (`models/reviewtrust_logreg_v1.joblib`) and inference wrapper (`src/models/predict.py`) without modifying or retraining it.
  - Pretrained Transformer Sentiment Analysis (`src/nlp/sentiment.py` using `cardiffnlp/twitter-roberta-base-sentiment-latest`).
  - Sentence Transformer Semantic Similarity & Paraphrase Detection (`src/nlp/semantic_similarity.py` using `sentence-transformers/all-MiniLM-L6-v2`).
  - Modular Linguistic Risk & Specificity Indicators (`src/nlp/linguistic_signals.py`).
  - Optional Star-Rating vs. Sentiment Consistency Checker (`src/nlp/rating_consistency.py`).
  - Unified Review Analysis Engine (`src/analysis/review_analyzer.py`) with mandatory Hotel-to-Product Domain-Shift Warning.
  - Deterministic, schema-validated Evidence Packet Builder (`src/analysis/evidence_builder.py`, `schema_version = "1.0.0"`).
  - CLI demonstration (`python -m src.analysis.review_analyzer --demo`) exporting `reports/phase2_analysis_demo.json` and `reports/semantic_similarity_report.json`.
  - Automated regression + Phase 2 test suite (`32 passed, 0 failed, 0 skipped` in `8.50s`).
- **Experimental (Implemented, Not Validated as Fraud Predictors):**
  - Provisional semantic similarity bands (`0.95–1.00` very high, `0.85–0.95` high/potential paraphrase, `0.70–0.85` moderate, `<0.70` lower).
  - Rule-based linguistic indicators (`promotional_language`, `excessive_punctuation`, `excessive_capitalization`, `short_generic_review`, `repeated_words`, `repetitive_wording`, `product_specific_details`).
  - Rating–sentiment mismatch indicators (`low_rating_positive_text`, `high_rating_negative_text`, `extreme_rating_neutral_text`).
  - Exploratory predictions from the Phase 1 hotel-trained classifier when applied to retail product reviews.
- **Planned (Not Implemented in Phase 2):**
  - Phase 3: Gemini API grounded explanation generation and review summarization consuming Phase 2 Evidence Packets.
  - Phase 4+: Interactive Streamlit dashboard, probability calibration, and deployment.

---

## 2. Installed Models & Exact Package Versions

| Component | Model / Package | Exact Version / Identifier |
| :--- | :--- | :--- |
| Phase 1 Fraud Classifier | `reviewtrust-tfidf-logreg-v1.0.0` | `scikit-learn==1.9.1`, `joblib==1.6.0` |
| Transformer Sentiment | `cardiffnlp/twitter-roberta-base-sentiment-latest` | `transformers==5.24.1`, `torch==2.15.0` |
| Fallback Sentiment (configured) | `distilbert-base-uncased-finetuned-sst-2-english` | `transformers==5.24.1` |
| Sentence Embeddings | `sentence-transformers/all-MiniLM-L6-v2` | `sentence-transformers==6.3.0`, `huggingface-hub==2.4.0` |
| Runtime Environment | Python on macOS ARM64 (`arm64`) | Python `3.13.7`, CPU inference |

---

## 3. NLP & Semantic Similarity Architecture

1. **Transformer Sentiment (`src/nlp/sentiment.py`):**
   - Loads `cardiffnlp/twitter-roberta-base-sentiment-latest` via an `lru_cache(maxsize=4)` backend loader (`local_files_only=True` first for fast offline startup, falling back to download if uncached).
   - Runs batched CPU inference (`batch_size=16`) with `truncation=True` capped at `512` tokens and reports `was_truncated` when unpadded token length exceeds `max_length`.
   - Emits `sentiment` (`negative` | `neutral` | `positive`), `confidence`, per-class `scores`, `model`, `device`, and `was_truncated` completely separately from fraud-risk scores.

2. **Semantic Similarity (`src/nlp/semantic_similarity.py`):**
   - Encodes cleaned texts into L2-normalized float32 embeddings with `sentence-transformers/all-MiniLM-L6-v2` (`normalize_embeddings=True`).
   - Computes upper-triangular pairwise cosine similarity in chunks (`chunk_size=256`) to avoid unnecessary $O(N^2)$ dense matrix storage on larger batches, strictly excluding self-comparisons (`i == j`) and discarding embeddings from serialized reports.
   - Identifies exact/normalized-key duplicates (`is_exact_duplicate=True`) and potential paraphrases (`not is_exact_duplicate and similarity >= 0.85`).
   - Includes explicit disclaimer that similarity bands are provisional display categories and do not prove coordinated fraud.

3. **Linguistic Indicators (`src/nlp/linguistic_signals.py`):**
   - Upgrades legacy `reviewtrust.py` rules using word-boundary, longest-first non-overlapping regex matching so overlapping promotional phrases are never double-counted.
   - Separates weak risk heuristics from observable specificity (`product_specific_details`, `severity="info"`) and never assigns arbitrary fraud probabilities.

4. **Rating–Sentiment Consistency (`src/nlp/rating_consistency.py`):**
   - Validates optional `1..5` ratings (rejecting booleans, strings, or out-of-range numbers; gracefully handling `None`/`NaN`).
   - Flags directional contradictions when sentiment confidence $\ge 0.60$, while attaching an explicit caveat covering sarcasm, mixed reviews, and user rating typos.

---

## 4. Unified Analysis Interface & Evidence Packet Schema

- **Entry Point:** `analyze_reviews(reviews, product_category="retail_product", min_similarity=0.70, prefer_mps=False)` in `src/analysis/review_analyzer.py`.
- **Non-Aggregation Principle:** Phase 1 uncalibrated deceptive probability, transformer sentiment confidence, and semantic similarity scores are kept strictly separate and never combined into a single arbitrary percentage.
- **Evidence Packet (`schema_version = "1.0.0"`, `src/analysis/evidence_builder.py`):**
  - Contains `schema_version`, `review_id`, bounded `review_excerpt` (max 320 chars), `fraud_risk` (`calibrated: false`), `sentiment`, `similar_reviews` (excluding self), provenance-tagged `signals` (`source` field on each item), `rating_consistency`, `models`, and `limitations`.
  - Validated programmatically by `validate_evidence_packet()` for required keys, `[0.0, 1.0]` score bounds, `calibrated is False`, provenance fields, and JSON serializability.

---

## 5. Observed Demo & Performance Measurements (macOS ARM64 CPU)

Measured on the 7-review synthetic product demonstration (`python -m src.analysis.review_analyzer --demo`):

- **Warm-Cache Load & Inference Timings (`reports/phase2_analysis_demo.json`):**
  - Phase 1 TF-IDF + Logistic Regression inference: `12.52 ms`
  - Sentiment model load (`cardiffnlp/twitter-roberta-base-sentiment-latest`): `2584.81 ms`
  - Sentiment total (load + 7-review batch inference): `3366.16 ms` (~`781 ms` inference)
  - Embedding model load (`sentence-transformers/all-MiniLM-L6-v2`): `281.16 ms`
  - Semantic similarity total (load + 7-review encode & pairwise check): `404.92 ms` (~`124 ms` encode/compare)
  - End-to-end `analyze_reviews` call (warm cache): `3785.07 ms`
- **Cold-Start Model Download Observation:** Initial download from Hugging Face Hub (`~501 MB` RoBERTa + `~90 MB` MiniLM) took ~180s over the available network connection before caching to `.cache/huggingface/`.
- **Live Demo Findings:**
  - `DEMO_003` vs `DEMO_004` detected as exact duplicate (`similarity = 1.0`, `100.0%`, `very_high`).
  - `DEMO_003`/`DEMO_004` vs `DEMO_005` detected as potential paraphrase (`similarity = 0.8682`, `86.82%`, `high`).
  - `DEMO_006` (1-star positive espresso review, `confidence = 0.9848`) flagged `low_rating_positive_text`; `DEMO_007` (5-star negative blender review, `confidence = 0.9352`) flagged `high_rating_negative_text`.
  - Noticeably, `DEMO_002` (`"Amazing product!!! Best product ever!!! Must buy!!! Highly recommended!!!"`) received an uncalibrated Phase 1 hotel-model score of `0.4794` (`truthful`), reinforcing why Phase 2's domain-shift warning and auxiliary linguistic/similarity signals are essential.

---

## 6. Automated Test Results

Command: `.venv/bin/pytest -v` (executed after final edit):
- **32 passed, 0 failed, 0 skipped** (`8.50s`), including:
  - All 16 Phase 1 tests (`test_data_schema.py`, `test_preprocess.py`, `test_split.py`, `test_features_and_training.py`, `test_predict.py`, `test_smoke_pipeline.py`).
  - All 16 Phase 2 tests (`test_sentiment.py`, `test_semantic_similarity.py`, `test_linguistic_signals.py`, `test_rating_consistency.py`, `test_evidence_builder.py`, `test_review_analyzer.py`), including `test_live_phase2_integration_with_real_models` running actual downloaded transformer + Phase 1 Joblib inference inside the sandbox.

---

## 7. Limitations & Phase 3 Integration Requirements

### Key Limitations
1. **Hotel-to-Product Domain Shift:** The Phase 1 classifier (`reviewtrust-tfidf-logreg-v1.0.0`) remains trained solely on Ott v1.4 hotel reviews. All non-hotel analyses emit `DOMAIN_SHIFT_WARNING`.
2. **Uncalibrated Probabilities:** Phase 1 `score` values are uncalibrated `LogisticRegression` outputs.
3. **Unvalidated Similarity & Rule Thresholds:** The `0.70 / 0.85 / 0.95` similarity bands and rule heuristics are experimental signals, not empirical fraud predictors.
4. **Missing Behavioral Metadata:** No reviewer IDs, timestamps, or verified-purchase attributes exist in the current input/evidence schema.

### Phase 3 (Gemini Integration) Requirements
- Consume `output["evidence_packets"]` directly as structured grounding input to Gemini.
- Enforce citation checks ensuring every Gemini claim maps back to a real `review_id`, `fraud_risk`, `sentiment`, `similar_reviews`, `signals`, or `limitations` field in the Evidence Packet.
- Require Gemini explanations to surface `limitations` (domain shift and uncalibrated scores) rather than asserting verified fraud.
