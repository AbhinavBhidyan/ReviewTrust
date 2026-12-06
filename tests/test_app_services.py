"""Unit tests for Phase 4 Streamlit service layer, CSV validation, exports, and fallbacks."""

import json
from pathlib import Path

import pandas as pd
import pytest

from app.components.charts import build_similarity_distribution_chart, build_similarity_heatmap
from app.components.review_tables import filter_results_dataframe
from app.services.analysis_service import (
    accumulate_session_usage,
    build_results_dataframe,
    export_results_to_csv,
    export_results_to_json,
    generate_csv_template,
    get_demo_reviews,
    init_session_state,
    load_phase1_evaluation_artifacts,
    parse_and_validate_csv,
    parse_pasted_reviews,
    reset_analysis_session,
    run_bulk_nlp_analysis,
    run_genai_comparison,
    run_genai_explanation,
    run_genai_summary,
    run_single_review_analysis,
)
from src.genai.gemini_client import GeminiConfigError


class _StubAnalyzer:
    def analyze(self, reviews, product_category="retail_product", min_similarity=0.70):
        results = []
        packets = []
        for idx, r in enumerate(reviews):
            rid = r["review_id"] if isinstance(r, dict) else f"R{idx+1:03d}"
            text = r["text"] if isinstance(r, dict) else r
            rating = r.get("rating") if isinstance(r, dict) else None
            is_dec = "must buy" in text.lower()
            sims = (
                [
                    {
                        "review_id": "R2",
                        "similarity": 1.0,
                        "similarity_percent": 100.0,
                        "category": "very_high",
                        "is_exact_duplicate": True,
                        "is_potential_paraphrase": False,
                        "matching_snippet": text,
                    }
                ]
                if rid == "R1" and len(reviews) > 1
                else []
            )
            pkt = {
                "schema_version": "1.0.0",
                "review_id": rid,
                "review_excerpt": text[:120],
                "fraud_risk": {
                    "predicted_class": "deceptive" if is_dec else "truthful",
                    "score": 0.68 if is_dec else 0.24,
                    "calibrated": False,
                    "calibration_status": "uncalibrated_logistic_regression_probability",
                    "model": "reviewtrust-tfidf-logreg-v1.0.0",
                    "source": "phase1_tfidf_logreg",
                },
                "sentiment": {
                    "label": "positive",
                    "confidence": 0.91,
                    "model": "mock-roberta",
                    "source": "transformer_sentiment",
                },
                "similar_reviews": sims,
                "signals": [],
                "rating_consistency": {
                    "rating": rating,
                    "status": "consistent" if rating else "missing_rating",
                    "mismatch_detected": False,
                    "explanation": "ok",
                    "source": "rating_consistency",
                },
                "models": {
                    "fraud_classifier": "reviewtrust-tfidf-logreg-v1.0.0",
                    "sentiment_model": "mock-roberta",
                    "embedding_model": "mock-minilm",
                },
                "limitations": ["Hotel-trained baseline."],
            }
            packets.append(pkt)
            results.append(
                {
                    "review_id": rid,
                    "text": text,
                    "rating": rating,
                    "product_category": product_category,
                    "fraud_risk": {
                        "predicted_class": pkt["fraud_risk"]["predicted_class"],
                        "uncalibrated_deceptive_probability": pkt["fraud_risk"]["score"],
                        "model_id": "reviewtrust-tfidf-logreg-v1.0.0",
                    },
                    "sentiment": {
                        "sentiment": "positive",
                        "confidence": 0.91,
                        "model": "mock-roberta",
                    },
                    "linguistic_analysis": {"metrics": {"word_count": len(text.split())}, "signals": []},
                    "rating_consistency": {**pkt["rating_consistency"], "caveat": "Auxiliary check."},
                    "similar_reviews": sims,
                    "warnings": ["Hotel-trained baseline warning."],
                }
            )
        return {
            "product_category": product_category,
            "total_reviews": len(results),
            "domain_shift_warning": "Hotel-trained baseline warning.",
            "timings_ms": {"total_analysis_ms": 12.3},
            "results": results,
            "evidence_packets": packets,
            "similarity_report": {
                "model": "mock-minilm",
                "total_reviews": len(results),
                "pairs": (
                    [
                        {
                            "review_id_a": "R1",
                            "review_id_b": "R2",
                            "similarity": 1.0,
                            "similarity_percent": 100.0,
                            "category": "very_high",
                            "is_exact_duplicate": True,
                            "is_potential_paraphrase": False,
                            "snippet_a": "a",
                            "snippet_b": "a",
                        }
                    ]
                    if len(results) > 1
                    else []
                ),
                "exact_duplicates": [],
                "potential_paraphrases": [],
            },
        }


def test_csv_template_and_validation_edge_cases() -> None:
    tpl = generate_csv_template()
    records, summary = parse_and_validate_csv(tpl.encode("utf-8"), "template.csv")
    assert len(records) == 3
    assert summary["valid_rows"] == 3

    # Missing review_id auto-generates REV_001
    no_id_csv = b"text,rating\nGreat audio quality.,5\n"
    recs2, _ = parse_and_validate_csv(no_id_csv, "noid.csv")
    assert recs2[0]["review_id"] == "REV_001"

    # Malformed UTF-8 fallback
    latin1_csv = "review_id,text\nR1,Café espresso works well!\n".encode("latin-1")
    recs3, _ = parse_and_validate_csv(latin1_csv, "latin.csv")
    assert "Caf" in recs3[0]["text"]

    # Missing required text column
    with pytest.raises(ValueError, match="Missing required column"):
        parse_and_validate_csv(b"review_id,rating\nR1,5\n", "badcols.csv")

    # Invalid rating
    with pytest.raises(ValueError, match="Invalid star rating"):
        parse_and_validate_csv(b"review_id,text,rating\nR1,Good,9\n", "badrate.csv")

    # Duplicate review_id
    with pytest.raises(ValueError, match="Duplicate review_id"):
        parse_and_validate_csv(b"review_id,text\nR1,First\nR1,Second\n", "dupid.csv")

    # Unsupported extension & empty file & exceeding max rows
    with pytest.raises(ValueError, match="Unsupported file format"):
        parse_and_validate_csv(b"a,b", "notes.txt")
    with pytest.raises(ValueError, match="empty"):
        parse_and_validate_csv(b"", "empty.csv")
    with pytest.raises(ValueError, match="exceeding"):
        parse_and_validate_csv(tpl.encode("utf-8"), "big.csv", max_reviews=2)


def test_parse_pasted_reviews_and_session_state() -> None:
    pasted = parse_pasted_reviews("First review.\n\nSecond review.")
    assert len(pasted) == 2
    assert pasted[0]["review_id"] == "PASTE_001"

    with pytest.raises(ValueError):
        parse_pasted_reviews("   \n  ")

    state: dict = {}
    init_session_state(state)
    assert state["active_reviews"] == []
    accumulate_session_usage(state, {"requests_made": 2, "total_tokens": 500})
    assert state["session_token_usage"]["requests_made"] == 2
    state["active_reviews"] = get_demo_reviews()
    reset_analysis_session(state)
    assert state["active_reviews"] == []
    assert state["bulk_analysis"] is None


def test_single_and_bulk_analysis_filters_charts_and_exports() -> None:
    stub = _StubAnalyzer()
    isolated = run_single_review_analysis("Battery lasts 8 hours.", rating=4, analyzer=stub)  # type: ignore[arg-type]
    assert isolated["similarity_evaluated"] is False
    assert "Not evaluated" in isolated["similarity_note"]

    compared = run_single_review_analysis(
        "Battery lasts 8 hours.",
        rating=4,
        reference_reviews=[{"review_id": "R2", "text": "Great audio.", "rating": 5}],
        analyzer=stub,  # type: ignore[arg-type]
    )
    assert compared["similarity_evaluated"] is True

    bulk = run_bulk_nlp_analysis(
        [
            {"review_id": "R1", "text": "Must buy best product ever!", "rating": 5},
            {"review_id": "R2", "text": "Decent budget keyboard.", "rating": 4},
        ],
        analyzer=stub,  # type: ignore[arg-type]
    )
    df = build_results_dataframe(bulk)
    assert len(df) == 2
    filtered = filter_results_dataframe(df, class_filter=["deceptive"])
    assert len(filtered) == 1
    assert filtered.iloc[0]["review_id"] == "R1"

    # Charts & exports
    fig_dist = build_similarity_distribution_chart(bulk["similarity_report"])
    fig_heat = build_similarity_heatmap(
        [{"review_id": "R1", "text": "a"}, {"review_id": "R2", "text": "b"}],
        bulk["similarity_report"],
    )
    assert fig_dist is not None and fig_heat is not None

    csv_bytes = export_results_to_csv(bulk)
    parsed_csv = pd.read_csv(pd.io.common.BytesIO(csv_bytes))
    assert len(parsed_csv) == 2

    json_bytes = export_results_to_json(bulk, genai_bundle={"product_summary": None})
    parsed_json = json.loads(json_bytes.decode("utf-8"))
    assert parsed_json["total_reviews"] == 2


def test_genai_service_wrappers_handle_unavailable_and_success(monkeypatch) -> None:
    monkeypatch.setattr(
        "app.services.analysis_service.GeminiClient",
        lambda: (_ for _ in ()).throw(GeminiConfigError("Missing key")),
    )
    stub = _StubAnalyzer()
    bulk = run_bulk_nlp_analysis([{"review_id": "R1", "text": "Good.", "rating": 5}], analyzer=stub)  # type: ignore[arg-type]
    pkt = bulk["evidence_packets"][0]

    exp_err = run_genai_explanation(pkt)
    sum_err = run_genai_summary([pkt])
    comp_err = run_genai_comparison([pkt])
    assert exp_err["status"] == "error" and "Missing key" in exp_err["error"]
    assert sum_err["status"] == "error"
    assert comp_err["status"] == "error"


def test_load_phase1_evaluation_artifacts_handles_present_and_missing(tmp_path: Path) -> None:
    present = load_phase1_evaluation_artifacts()
    assert present["available"] is True
    assert present["evaluation_metrics"]["metrics"]["accuracy"] > 0.0

    missing = load_phase1_evaluation_artifacts(eval_metrics_path=tmp_path / "missing.json")
    assert missing["available"] is False
    assert len(missing["missing_files"]) == 1
