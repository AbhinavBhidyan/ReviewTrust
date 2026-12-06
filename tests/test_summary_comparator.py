"""Tests for experimental comparative summarization (Summary A vs Summary B)."""

from src.genai.summary_comparator import (
    apply_experimental_exclusion_rule,
    compare_product_summaries,
)


def _pkt(rid: str, score: float, is_dup: bool = False) -> dict:
    return {
        "schema_version": "1.0.0",
        "review_id": rid,
        "review_excerpt": f"Review {rid} text.",
        "fraud_risk": {
            "predicted_class": "deceptive" if score >= 0.5 else "truthful",
            "score": score,
            "calibrated": False,
            "calibration_status": "uncalibrated_logistic_regression_probability",
            "model": "reviewtrust-tfidf-logreg-v1.0.0",
            "source": "phase1_tfidf_logreg",
        },
        "sentiment": {
            "label": "positive",
            "confidence": 0.90,
            "model": "cardiffnlp/twitter-roberta-base-sentiment-latest",
            "source": "transformer_sentiment",
        },
        "similar_reviews": (
            [
                {
                    "review_id": "R_OTHER",
                    "similarity": 1.0,
                    "category": "very_high",
                    "is_exact_duplicate": True,
                    "is_potential_paraphrase": False,
                    "source": "semantic_similarity",
                }
            ]
            if is_dup
            else []
        ),
        "signals": [],
        "rating_consistency": {"rating": 5.0, "status": "consistent", "mismatch_detected": False, "explanation": "ok"},
        "models": {
            "fraud_classifier": "reviewtrust-tfidf-logreg-v1.0.0",
            "sentiment_model": "cardiffnlp/twitter-roberta-base-sentiment-latest",
            "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
        },
        "limitations": ["Hotel domain shift."],
    }


class _MockCompClient:
    def __init__(self, payload: dict) -> None:
        self._payload = payload

    def generate_structured(self, prompt, system_instruction, response_schema, use_cache=True):
        return self._payload, {"model": "mock-gemini", "cached": False, "attempts": 1}


def test_comparative_summary_filters_and_verifies() -> None:
    packets = [_pkt("R1", 0.2), _pkt("R2", 0.3), _pkt("R3", 0.72), _pkt("R4", 0.25, is_dup=True)]
    kept, excluded, desc = apply_experimental_exclusion_rule(packets, score_threshold=0.50)
    assert [p["review_id"] for p in kept] == ["R1", "R2"]
    assert [e["review_id"] for e in excluded] == ["R3", "R4"]
    assert "experimental" in desc.lower()

    payload = {
        "summary_a_all_reviews": {
            "overall_summary": "All 4 reviews look positive.",
            "strengths": [{"statement": "Positive sentiment across R1 and R3.", "evidence_ids": ["R1", "R3"]}],
            "weaknesses": [],
            "common_aspects": [],
            "contradictory_feedback": [],
            "limitations": ["Small sample of 4 reviews."],
        },
        "summary_b_filtered_reviews": {
            "overall_summary": "Filtered reviews R1 and R2 remain positive.",
            "strengths": [{"statement": "Detailed feedback in R1 and R2.", "evidence_ids": ["R1", "R2"]}],
            "weaknesses": [],
            "common_aspects": [],
            "contradictory_feedback": [],
            "limitations": ["Experimental hotel-trained filter applied."],
        },
        "key_differences": ["Excluding R3 and R4 removes high-score and duplicate reviews."],
        "excluded_review_ids": ["R3", "R4"],
        "exclusion_rule_description": desc,
        "limitations": ["Exclusion rule is experimental and unvalidated on retail reviews."],
    }
    comp, ver = compare_product_summaries(packets, client=_MockCompClient(payload))  # type: ignore[arg-type]
    assert ver["is_verified"] is True
    assert comp["status"] == "completed"


def test_comparative_summary_handles_insufficient_remaining_reviews() -> None:
    packets = [_pkt("R1", 0.8), _pkt("R2", 0.9)]
    comp, ver = compare_product_summaries(
        packets,
        client=_MockCompClient({}),  # type: ignore[arg-type]
        min_remaining_reviews=2,
    )
    assert comp["status"] == "insufficient_evidence"
    assert ver["is_verified"] is True
