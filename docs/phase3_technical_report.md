# ReviewTrust — Phase 3 Technical Report

**Author:** Abhinav Bhidyan (B.Tech CSE — Data Science, UPES)  
**Scope:** Phase 3 of 6 — Google Gemini Integration, Evidence-Grounded Explanations & Product Summarization  
**Live API Status:** **Verified Live** (`gemini-3.1-flash-lite`, `50 passed / 0 failed / 0 skipped` tests)

---

## 1. Capability Status Matrix

### Implemented & Live-Tested
- Official `google-genai==3.6.1` SDK installation and API inspection (`Client`, `HttpOptions`, `GenerateContentConfig`).
- Environment configuration loading via `python-dotenv==1.2.4` (`.env.example` documented, `.env` gitignored, credentials redacted in `__repr__`).
- Live Gemini structured generation (`gemini-3.1-flash-lite`) for single-review risk explanations, product-level summarization, and experimental comparative summarization (`reports/phase3_genai_demo.json`, `reports/phase3_verification_report.json`).
- Programmatic citation, signal-type, numeric, and prohibited-claim verifier (`src/genai/citation_verifier.py`) verified on live Gemini outputs (`7/7` explanations verified, product summary verified, comparative summary verified).
- Local SHA-256 response caching (`9` cache hits on repeat demo run, `0` redundant API requests) and fast-fail `GeminiAuthError` short-circuit.
- Deterministic NLP-only graceful fallback (`genai_status="unavailable_missing_config"` when `GEMINI_API_KEY` is absent).

### Implemented & Mock-Tested (Fault-Injection Paths)
- Transient `429` rate-limit exponential backoff retry & recovery (`test_gemini_client_retries_rate_limit_and_recovers`).
- Malformed JSON rejection (`test_gemini_client_exhausted_rate_limit_and_malformed_json`) and bounded verification correction retries (`test_explainer_recovers_after_correction_attempt`).

### Planned (Phase 4+ — Not Yet Implemented)
- Interactive Streamlit trust-analysis dashboard (Phase 4).
- Probability calibration and multi-domain retail training data.
- Production deployment.

---

## 2. Gemini SDK, Model & Configuration

- **SDK:** `google-genai==3.6.1` (not the deprecated `google-generativeai` package).
- **Default Model:** `gemini-3.1-flash-lite` (configurable via `GEMINI_MODEL`).
  - **Model Availability Note:** Initially configured `gemini-2.5-flash` returned `404 NOT_FOUND` (`"This model models/gemini-2.5-flash is no longer available to new users"`), and `gemini-3.8-flash` returned a transient `503 UNAVAILABLE` high-demand error; `gemini-3.1-flash-lite` was verified via `sdk.models.list()` and live `generate_content` structured output calls.
  - **Schema Serving Note:** Length and cardinality checks in `src/genai/schemas.py` are enforced via Pydantic `@field_validator` methods rather than JSON Schema `minLength`/`maxLength`/`maxItems` constraints so nested schemas (`ProductSummaryOutput`, `ComparativeSummaryOutput`) stay within Gemini's serving state limits (`400 INVALID_ARGUMENT` avoidance).
- **Configurable Parameters (`.env`):**
  - `GEMINI_API_KEY` (required only for live LLM generation; never logged or hardcoded)
  - `GEMINI_MODEL` (default `gemini-3.1-flash-lite`)
  - `GEMINI_TEMPERATURE` (default `0.2`)
  - `GEMINI_MAX_OUTPUT_TOKENS` (default `2048`)
  - `GEMINI_TIMEOUT_SECONDS` (default `30.0`, converted to `HttpOptions(timeout=int(s * 1000))`)
- **How GenAI Extends the Classifier:** The Phase 1 TF-IDF + Logistic Regression classifier produces a single uncalibrated binary prediction and probability. Phase 3 synthesizes multi-source Phase 2 Evidence Packets (ML score, transformer sentiment, semantic duplicate/paraphrase links, linguistic rules, rating consistency, and domain-shift limitations) into structured, citation-checked natural-language explanations and aspect-level product summaries without overriding the classifier.

---

## 3. Prompt Architecture & Prompt-Injection Defenses

Implemented in `src/genai/prompts.py`:
1. **Role Separation:** Developer rules are passed separately via `GenerateContentConfig(system_instruction=...)`.
2. **Untrusted Data Delimiters:** Review excerpts and evidence payloads are serialized inside `<UNTRUSTED_REVIEW_DATA>...</UNTRUSTED_REVIEW_DATA>` blocks, and any embedded closing tag `</UNTRUSTED_REVIEW_DATA>` in review text is neutralized to `[/UNTRUSTED_REVIEW_DATA]`.
3. **Strict Schema Enforcement:** `response_mime_type="application/json"` with Pydantic `response_schema` (`RiskExplanationOutput`, `ProductSummaryOutput`, `ComparativeSummaryOutput`).
4. **Post-Generation Verification:** All generated outputs pass through `citation_verifier.py` before being accepted.
5. **Known Defense Limitation:** These layers substantially reduce prompt-injection and hallucination risk, but no prompt engineering or regex verifier can guarantee 100% immunity against all adversarial phrasing.

---

## 4. Citation Verification Methodology

Implemented in `src/genai/citation_verifier.py`:
- **Review ID Grounding:** Verifies every `evidence_ids` entry exists in the permitted evidence set for that review/summary.
- **Signal Provenance Grounding:** Ensures `signal_type` matches actual signals present in the Evidence Packet (`phase1_tfidf_logreg`, `transformer_sentiment`, `semantic_similarity`, `rating_consistency`, or triggered `linguistic_rules` types).
- **Numeric Fidelity:** Validates both `cited_numeric_values` and decimal/percentage literals extracted from text against Evidence Packet numbers (tolerance `±0.02`).
- **Prohibited Claims & Missing Metadata:** Rejects affirmative claims about `verified purchase`, `reviewer history`, `account age`, `ip address`, `confirmed fake`, `100% genuine`, etc. (while allowing negative limitation statements such as *"reviewer history is unavailable"*).
- **Bounded Correction:** Invalid outputs trigger up to `max_verification_attempts=2` correction retries; persistent failures raise `ExplanationVerificationError` / `SummaryVerificationError` rather than surfacing unverified content.
- **Explicit Limitation:** Free-form natural-language semantics cannot be exhaustively guaranteed hallucination-free by programmatic rules alone (`VALIDATION_SCOPE_LIMITATION`).

---

## 5. Comparative Summarization Protocol

Implemented in `src/genai/summary_comparator.py`:
- **Summary A:** Synthesizes all supplied review evidence packets.
- **Summary B:** Applies an explicit experimental filter (`uncalibrated_phase1_score >= 0.50` or `is_exact_duplicate`), clearly labelled as **experimental high-risk review exclusion** (not confirmed fake-review removal).
- **Insufficient Evidence Guard:** If fewer than `min_remaining_reviews=2` reviews remain after filtering, returns `status="insufficient_evidence"` instead of generating an unreliable comparison.

---

## 6. Cost & Usage Considerations

- **Bounded Payloads:** `summarize_product_reviews` caps prompts at `MAX_PACKETS_PER_SUMMARY = 25` balanced representative packets, never sending full raw datasets to Gemini.
- **Local Response Caching:** Identical structured calls are cached by SHA-256 hash in `.cache/gemini/` to avoid duplicate token billing during development.
- **Usage Tracking:** `GeminiClient.usage` records `requests_made`, `cache_hits`, `retries_executed`, `total_prompt_tokens`, `total_output_tokens`, and `total_tokens`.

---

## 7. Test Results & Phase 4 Readiness

- **Test Suite (`.venv/bin/pytest -v`):**
  - **50 passed, 0 failed, 0 skipped** in `76.04s` (including live `test_live_gemini_integration_if_key_present` against `gemini-3.1-flash-lite`).
  - Covers Phase 1 (16 tests), Phase 2 (16 tests, including live RoBERTa + MiniLM integration), and Phase 3 (18 tests covering live Gemini integration, mocked client fault/retry/cache tests, citation verifier, prompt-injection defenses, and NLP-only fallback).
- **Phase 4 (Streamlit Dashboard) Integration Requirements:**
  - Call `analyze_product_with_genai(...)` from the UI layer.
  - Render `phase2_analysis`, `evidence_packets`, `explanations`, `explanation_verifications`, `product_summary`, `comparative_summary`, `domain_shift_warning`, and `genai_status` cleanly (supporting both live Gemini mode and NLP-only mode when no API key is provided).
