"""Service layer bridging Streamlit UI with ReviewTrust Phase 1-3 ML/NLP/GenAI pipelines."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from src.analysis.review_analyzer import ReviewAnalyzer, SYNTHETIC_DEMO_REVIEWS
from src.data.preprocess import clean_review_text
from src.genai.gemini_client import (
    GeminiAPIError,
    GeminiAuthError,
    GeminiClient,
    GeminiConfig,
    GeminiConfigError,
    GeminiRateLimitError,
)
from src.genai.product_summarizer import SummaryVerificationError, summarize_product_reviews
from src.genai.risk_explainer import ExplanationVerificationError, explain_review_evidence
from src.genai.summary_comparator import (
    DEFAULT_EXPERIMENTAL_SCORE_THRESHOLD,
    compare_product_summaries,
)
from src.nlp.rating_consistency import validate_rating
from src.utils.config import (
    CLASSIFICATION_REPORT_PATH,
    DATASET_METADATA_PATH,
    EDA_SUMMARY_PATH,
    ERROR_ANALYSIS_MD_PATH,
    EVAL_METRICS_PATH,
    FIGURES_DIR,
    MODEL_METADATA_PATH,
    SPLIT_METADATA_PATH,
)

MAX_BULK_REVIEWS = 150
MAX_CSV_BYTES = 2 * 1024 * 1024
MAX_HEATMAP_REVIEWS = 35
CSV_TEMPLATE_COLUMNS = ["review_id", "text", "rating", "product_category"]


@st.cache_resource(show_spinner="Loading ReviewTrust Phase 1 & Phase 2 ML/NLP models...")
def get_cached_review_analyzer(prefer_mps: bool = False) -> ReviewAnalyzer:
    """Load and cache Phase 1 Joblib + Phase 2 RoBERTa & MiniLM models once per server."""
    return ReviewAnalyzer(prefer_mps=prefer_mps)


def get_gemini_status() -> dict[str, Any]:
    """Return safe Gemini configuration status without exposing any API credential."""
    try:
        cfg = GeminiConfig.from_env()
        return {
            "configured": True,
            "model": cfg.model,
            "temperature": cfg.temperature,
            "max_output_tokens": cfg.max_output_tokens,
            "error": None,
        }
    except GeminiConfigError as exc:
        return {
            "configured": False,
            "model": None,
            "temperature": None,
            "max_output_tokens": None,
            "error": str(exc),
        }


def get_demo_reviews() -> list[dict[str, Any]]:
    """Return a fresh copy of the synthetic Phase 2/3 demonstration reviews."""
    return [
        {
            "review_id": str(item["review_id"]),
            "text": str(item["text"]),
            "rating": item.get("rating"),
            "product_category": "consumer_electronics_and_appliances",
        }
        for item in SYNTHETIC_DEMO_REVIEWS
    ]


def generate_csv_template() -> str:
    """Return downloadable CSV template matching ReviewTrust bulk upload schema."""
    sample_df = pd.DataFrame(
        [
            {
                "review_id": "REV_001",
                "text": "Good battery life of 8 hours and clear audio, though the plastic hinge feels stiff.",
                "rating": 4,
                "product_category": "consumer_electronics",
            },
            {
                "review_id": "REV_002",
                "text": "Amazing product!!! Best product ever!!! Must buy!!! Highly recommended!!!",
                "rating": 5,
                "product_category": "consumer_electronics",
            },
            {
                "review_id": "REV_003",
                "text": "Motor overheated on day two and customer support has not replied.",
                "rating": 1,
                "product_category": "home_appliances",
            },
        ],
        columns=CSV_TEMPLATE_COLUMNS,
    )
    return sample_df.to_csv(index=False)


def _decode_csv_bytes(file_bytes: bytes) -> str:
    """Decode uploaded CSV bytes safely handling UTF-8 BOM or Latin-1 fallback."""
    if not file_bytes:
        raise ValueError("Uploaded CSV file is empty.")
    if len(file_bytes) > MAX_CSV_BYTES:
        raise ValueError(
            f"Uploaded file exceeds the {MAX_CSV_BYTES // (1024 * 1024)} MB local MVP limit."
        )
    try:
        return file_bytes.decode("utf-8-sig")
    except UnicodeDecodeError:
        return file_bytes.decode("latin-1", errors="replace")


def parse_and_validate_csv(
    file_bytes: bytes,
    filename: str,
    max_reviews: int = MAX_BULK_REVIEWS,
    default_category: str = "retail_product",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Validate uploaded CSV structure, review text, ratings, and review IDs."""
    if not filename.lower().endswith(".csv"):
        raise ValueError("Unsupported file format. Please upload a `.csv` file.")

    decoded = _decode_csv_bytes(file_bytes)
    try:
        df = pd.read_csv(io.StringIO(decoded))
    except Exception as exc:
        raise ValueError(f"Could not parse CSV file: {exc}") from exc

    if df.empty:
        raise ValueError("Uploaded CSV contains headers but zero review rows.")

    # Normalize column names cleanly
    df.columns = [str(c).strip() for c in df.columns]
    if "text" not in df.columns and "review_text" in df.columns:
        df = df.rename(columns={"review_text": "text"})

    if "text" not in df.columns:
        raise ValueError(
            "Missing required column `text` (or `review_text`). "
            f"Found columns: {list(df.columns)}"
        )

    if len(df) > max_reviews:
        raise ValueError(
            f"CSV contains {len(df)} rows, exceeding the local MVP limit of {max_reviews} reviews."
        )

    records: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    skipped_empty = 0
    invalid_ratings: list[str] = []

    has_id_col = "review_id" in df.columns
    has_rating_col = "rating" in df.columns
    has_cat_col = "product_category" in df.columns

    for row_idx, row in df.iterrows():
        raw_text = row.get("text")
        if pd.isna(raw_text):
            skipped_empty += 1
            continue
        cleaned = clean_review_text(str(raw_text))
        if not cleaned:
            skipped_empty += 1
            continue

        if has_id_col and not pd.isna(row.get("review_id")) and str(row.get("review_id")).strip():
            rid = str(row.get("review_id")).strip()
        else:
            rid = f"REV_{len(records) + 1:03d}"

        if rid in seen_ids:
            raise ValueError(f"Duplicate review_id '{rid}' detected in uploaded CSV.")
        seen_ids.add(rid)

        rating_val: float | None = None
        if has_rating_col and not pd.isna(row.get("rating")) and str(row.get("rating")).strip() != "":
            raw_rating = row.get("rating")
            try:
                numeric_rating = float(raw_rating)
                rating_val = validate_rating(numeric_rating)
            except Exception:
                invalid_ratings.append(f"row {int(row_idx) + 2} ({rid}): {raw_rating!r}")
                continue

        cat_val = (
            str(row.get("product_category")).strip()
            if has_cat_col and not pd.isna(row.get("product_category")) and str(row.get("product_category")).strip()
            else default_category
        )

        records.append(
            {
                "review_id": rid,
                "text": cleaned,
                "rating": rating_val,
                "product_category": cat_val,
            }
        )

    if invalid_ratings:
        preview = "; ".join(invalid_ratings[:5])
        raise ValueError(
            f"Invalid star rating(s) outside 1-5 range detected: {preview}"
        )

    if not records:
        raise ValueError("No valid non-empty review texts remained after validation.")

    summary = {
        "filename": filename,
        "total_csv_rows": int(len(df)),
        "valid_rows": int(len(records)),
        "skipped_empty_rows": int(skipped_empty),
        "has_ratings": any(r["rating"] is not None for r in records),
        "categories": sorted({r["product_category"] for r in records}),
    }
    return records, summary


def parse_pasted_reviews(
    raw_text: str,
    default_category: str = "retail_product",
    max_reviews: int = MAX_BULK_REVIEWS,
) -> list[dict[str, Any]]:
    """Parse newline-separated pasted reviews into validated analysis records."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ValueError("Please paste at least one non-empty review.")

    lines = [clean_review_text(ln) for ln in raw_text.splitlines()]
    non_empty = [ln for ln in lines if ln]
    if not non_empty:
        raise ValueError("No valid non-empty reviews found in pasted input.")
    if len(non_empty) > max_reviews:
        raise ValueError(
            f"Pasted input contains {len(non_empty)} reviews, exceeding limit of {max_reviews}."
        )

    return [
        {
            "review_id": f"PASTE_{idx:03d}",
            "text": text,
            "rating": None,
            "product_category": default_category,
        }
        for idx, text in enumerate(non_empty, start=1)
    ]


def compute_reviews_fingerprint(reviews: list[dict[str, Any]], product_category: str) -> str:
    """Stable hash of active review inputs to prevent stale cached outputs."""
    payload = json.dumps({"reviews": reviews, "product_category": product_category}, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def run_bulk_nlp_analysis(
    reviews: list[dict[str, Any]],
    product_category: str = "retail_product",
    min_similarity: float = 0.70,
    analyzer: ReviewAnalyzer | None = None,
) -> dict[str, Any]:
    """Run Phase 1 + Phase 2 unified NLP analysis without making Gemini API calls."""
    engine = analyzer or get_cached_review_analyzer()
    return engine.analyze(
        reviews=reviews,
        product_category=product_category,
        min_similarity=min_similarity,
    )


def run_single_review_analysis(
    text: str,
    rating: float | None = None,
    product_category: str = "retail_product",
    reference_reviews: list[dict[str, Any]] | None = None,
    analyzer: ReviewAnalyzer | None = None,
) -> dict[str, Any]:
    """Analyze a single review, optionally comparing against an active reference collection."""
    cleaned = clean_review_text(text)
    if not cleaned:
        raise ValueError("Review text cannot be empty or whitespace-only.")

    engine = analyzer or get_cached_review_analyzer()
    target_id = "SINGLE_001"
    target_item = {"review_id": target_id, "text": cleaned, "rating": rating}

    if reference_reviews:
        filtered_refs = [
            {
                "review_id": (
                    f"REF_{r['review_id']}" if str(r["review_id"]) == target_id else str(r["review_id"])
                ),
                "text": str(r["text"]),
                "rating": r.get("rating"),
            }
            for r in reference_reviews[:MAX_BULK_REVIEWS - 1]
        ]
        batch_out = engine.analyze(
            reviews=[target_item] + filtered_refs,
            product_category=product_category,
        )
        result = batch_out["results"][0]
        packet = batch_out["evidence_packets"][0]
        similarity_evaluated = True
        similarity_note = f"Compared against {len(filtered_refs)} loaded reference review(s)."
        timings = batch_out["timings_ms"]
    else:
        single_out = engine.analyze(
            reviews=[target_item],
            product_category=product_category,
        )
        result = single_out["results"][0]
        packet = single_out["evidence_packets"][0]
        similarity_evaluated = False
        similarity_note = "Not evaluated — comparison reviews required"
        timings = single_out["timings_ms"]

    return {
        "result": result,
        "evidence_packet": packet,
        "similarity_evaluated": similarity_evaluated,
        "similarity_note": similarity_note,
        "domain_shift_warning": result["warnings"][0] if product_category.lower() not in {"hotel", "hotels", "hospitality"} else None,
        "timings_ms": timings,
    }


def run_genai_explanation(
    evidence_packet: dict[str, Any],
    client: GeminiClient | None = None,
) -> dict[str, Any]:
    """Generate and verify a Gemini explanation for a single Evidence Packet."""
    try:
        gemini = client or GeminiClient()
        explanation, verification = explain_review_evidence(evidence_packet, client=gemini)
        return {
            "status": "success",
            "explanation": explanation,
            "verification": verification,
            "usage": gemini.usage.to_dict(),
            "error": None,
        }
    except (
        GeminiConfigError,
        GeminiAuthError,
        GeminiRateLimitError,
        GeminiAPIError,
        ExplanationVerificationError,
        Exception,
    ) as exc:
        return {
            "status": "error",
            "explanation": None,
            "verification": getattr(exc, "verification_report", None),
            "usage": None,
            "error": str(exc),
        }


def run_genai_summary(
    evidence_packets: list[dict[str, Any]],
    product_category: str = "retail_product",
    client: GeminiClient | None = None,
) -> dict[str, Any]:
    """Generate and verify a Gemini product summary across Evidence Packets."""
    try:
        gemini = client or GeminiClient()
        summary, verification = summarize_product_reviews(
            evidence_packets=evidence_packets,
            client=gemini,
            product_category=product_category,
        )
        return {
            "status": "success",
            "summary": summary,
            "verification": verification,
            "usage": gemini.usage.to_dict(),
            "error": None,
        }
    except (
        GeminiConfigError,
        GeminiAuthError,
        GeminiRateLimitError,
        GeminiAPIError,
        SummaryVerificationError,
        Exception,
    ) as exc:
        return {
            "status": "error",
            "summary": None,
            "verification": getattr(exc, "verification_report", None),
            "usage": None,
            "error": str(exc),
        }


def run_genai_comparison(
    evidence_packets: list[dict[str, Any]],
    product_category: str = "retail_product",
    score_threshold: float = DEFAULT_EXPERIMENTAL_SCORE_THRESHOLD,
    exclude_exact_duplicates: bool = True,
    client: GeminiClient | None = None,
) -> dict[str, Any]:
    """Generate and verify an experimental comparative summary (All vs. Risk-Filtered)."""
    try:
        gemini = client or GeminiClient()
        comparison, verification = compare_product_summaries(
            evidence_packets=evidence_packets,
            client=gemini,
            product_category=product_category,
            score_threshold=score_threshold,
            exclude_exact_duplicates=exclude_exact_duplicates,
        )
        return {
            "status": "success",
            "comparison": comparison,
            "verification": verification,
            "usage": gemini.usage.to_dict(),
            "error": None,
        }
    except (
        GeminiConfigError,
        GeminiAuthError,
        GeminiRateLimitError,
        GeminiAPIError,
        Exception,
    ) as exc:
        return {
            "status": "error",
            "comparison": None,
            "verification": None,
            "usage": None,
            "error": str(exc),
        }


def build_results_dataframe(analysis_output: dict[str, Any]) -> pd.DataFrame:
    """Convert unified Phase 2 analysis results into a flat interactive DataFrame."""
    rows: list[dict[str, Any]] = []
    for res in analysis_output.get("results", []):
        fraud = res["fraud_risk"]
        sent = res["sentiment"]
        ling = res["linguistic_analysis"]
        rating_cons = res["rating_consistency"]
        sims = res.get("similar_reviews", [])
        max_sim = max((float(s["similarity"]) for s in sims), default=0.0)
        risk_signals = [s for s in ling.get("signals", []) if s.get("severity") != "info"]
        all_signal_types = [s["type"] for s in ling.get("signals", [])]

        rows.append(
            {
                "review_id": res["review_id"],
                "text": res["text"],
                "rating": res.get("rating"),
                "word_count": ling["metrics"]["word_count"],
                "predicted_class": fraud["predicted_class"],
                "uncalibrated_score": fraud["uncalibrated_deceptive_probability"],
                "sentiment": sent["sentiment"],
                "sentiment_confidence": sent["confidence"],
                "rating_status": rating_cons["status"],
                "mismatch_detected": bool(rating_cons["mismatch_detected"]),
                "risk_signal_count": len(risk_signals),
                "signals": ", ".join(all_signal_types) if all_signal_types else "none",
                "similar_matches": len(sims),
                "max_similarity": round(max_sim, 4),
            }
        )
    return pd.DataFrame(rows)


def export_results_to_csv(analysis_output: dict[str, Any]) -> bytes:
    """Export analyzed review table as UTF-8 CSV bytes."""
    df = build_results_dataframe(analysis_output)
    return df.to_csv(index=False).encode("utf-8")


def export_results_to_json(
    analysis_output: dict[str, Any],
    genai_bundle: dict[str, Any] | None = None,
) -> bytes:
    """Export structured analysis, evidence packets, and optional GenAI outputs as JSON bytes."""
    payload: dict[str, Any] = {
        "product_category": analysis_output.get("product_category"),
        "total_reviews": analysis_output.get("total_reviews"),
        "domain_shift_warning": analysis_output.get("domain_shift_warning"),
        "timings_ms": analysis_output.get("timings_ms"),
        "results": analysis_output.get("results"),
        "evidence_packets": analysis_output.get("evidence_packets"),
        "similarity_report": analysis_output.get("similarity_report"),
    }
    if genai_bundle:
        payload["genai_insights"] = genai_bundle
    return json.dumps(payload, indent=2).encode("utf-8")


def load_phase1_evaluation_artifacts(
    eval_metrics_path: Path = EVAL_METRICS_PATH,
    cls_report_path: Path = CLASSIFICATION_REPORT_PATH,
    eda_summary_path: Path = EDA_SUMMARY_PATH,
    split_meta_path: Path = SPLIT_METADATA_PATH,
    model_meta_path: Path = MODEL_METADATA_PATH,
    dataset_meta_path: Path = DATASET_METADATA_PATH,
    error_md_path: Path = ERROR_ANALYSIS_MD_PATH,
    figures_dir: Path = FIGURES_DIR,
) -> dict[str, Any]:
    """Load saved Phase 1 evaluation JSON/CSV/Markdown/figure artifacts dynamically."""
    required = {
        "evaluation_metrics": eval_metrics_path,
        "classification_report": cls_report_path,
        "eda_summary": eda_summary_path,
        "split_metadata": split_meta_path,
        "model_metadata": model_meta_path,
    }
    missing = [str(p) for p in required.values() if not p.exists()]
    if missing:
        return {"available": False, "missing_files": missing}

    eval_metrics = json.loads(eval_metrics_path.read_text(encoding="utf-8"))
    cls_report_df = pd.read_csv(cls_report_path, index_col=0)
    eda_summary = json.loads(eda_summary_path.read_text(encoding="utf-8"))
    split_metadata = json.loads(split_meta_path.read_text(encoding="utf-8"))
    model_metadata = json.loads(model_meta_path.read_text(encoding="utf-8"))
    dataset_metadata = (
        json.loads(dataset_meta_path.read_text(encoding="utf-8"))
        if dataset_meta_path.exists()
        else {}
    )
    error_md = error_md_path.read_text(encoding="utf-8") if error_md_path.exists() else ""

    figure_files = {
        name: figures_dir / f"{name}.png"
        for name in (
            "confusion_matrix",
            "test_class_distribution",
            "roc_pr_curves",
            "class_distribution",
            "review_length_distribution",
            "hotel_distribution",
        )
        if (figures_dir / f"{name}.png").exists()
    }

    return {
        "available": True,
        "missing_files": [],
        "evaluation_metrics": eval_metrics,
        "classification_report_df": cls_report_df,
        "eda_summary": eda_summary,
        "split_metadata": split_metadata,
        "model_metadata": model_metadata,
        "dataset_metadata": dataset_metadata,
        "error_analysis_md": error_md,
        "figures": figure_files,
    }


def init_session_state(session_state: Any) -> None:
    """Initialize Streamlit session_state keys cleanly without overwriting existing data."""
    defaults: dict[str, Any] = {
        "active_source_type": None,
        "active_source_label": "No dataset loaded",
        "active_product_category": "retail_product",
        "active_reviews": [],
        "active_fingerprint": None,
        "bulk_analysis": None,
        "single_analysis": None,
        "single_genai_explanation": None,
        "genai_enabled": True,
        "bulk_explanations": {},
        "bulk_product_summary": None,
        "bulk_comparative_summary": None,
        "session_token_usage": {
            "requests_made": 0,
            "cache_hits": 0,
            "total_prompt_tokens": 0,
            "total_output_tokens": 0,
            "total_tokens": 0,
        },
    }
    for key, val in defaults.items():
        if key not in session_state:
            session_state[key] = val


def reset_analysis_session(session_state: Any) -> None:
    """Clear active session inputs, NLP results, and GenAI outputs."""
    session_state["active_source_type"] = None
    session_state["active_source_label"] = "No dataset loaded"
    session_state["active_product_category"] = "retail_product"
    session_state["active_reviews"] = []
    session_state["active_fingerprint"] = None
    session_state["bulk_analysis"] = None
    session_state["single_analysis"] = None
    session_state["single_genai_explanation"] = None
    session_state["bulk_explanations"] = {}
    session_state["bulk_product_summary"] = None
    session_state["bulk_comparative_summary"] = None


def accumulate_session_usage(session_state: Any, usage: dict[str, Any] | None) -> None:
    """Accumulate Gemini API request and token counts in session state."""
    if not usage:
        return
    totals = session_state.get("session_token_usage") or {
        "requests_made": 0,
        "cache_hits": 0,
        "total_prompt_tokens": 0,
        "total_output_tokens": 0,
        "total_tokens": 0,
    }
    for k in ("requests_made", "cache_hits", "total_prompt_tokens", "total_output_tokens", "total_tokens"):
        totals[k] = int(totals.get(k, 0)) + int(usage.get(k, 0) or 0)
    session_state["session_token_usage"] = totals
