"""Tests for GenAI product-level summarization and sampling."""

import pytest

from src.genai.product_summarizer import SummaryVerificationError, summarize_product_reviews


def _make_pkt(rid: str, score: float, sentiment: str, excerpt: str) -> dict:
    return {
        "schema_version": "1.0.0",
        "review_id": rid,
        "review_excerpt": excerpt,
        "fraud_risk": {
            "predicted_class": "deceptive" if score >= 0.5 else "truthful",
            "score": score,
            "calibrated": False,
            "calibration_status": "uncalibrated_logistic_regression_probability",
            "model": "reviewtrust-tfidf-logreg-v1.0.0",
            "source": "phase1_tfidf_logreg",
        },
        "sentiment": {
            "label": sentiment,
            "confidence": 0.90,
            "model": "cardiffnlp/twitter-roberta-base-sentiment-latest",
            "source": "transformer_sentiment",
        },
        "similar_reviews": [],
        "signals": [],
        "rating_consistency": {"rating": 4.0, "status": "consistent", "mismatch_detected": False, "explanation": "ok"},
        "models": {
            "fraud_classifier": "reviewtrust-tfidf-logreg-v1.0.0",
            "sentiment_model": "cardiffnlp/twitter-roberta-base-sentiment-latest",
            "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
        },
        "limitations": ["Domain shift."],
    }


class _MockSummarizerClient:
    def __init__(self, payload: dict) -> None:
        self._payload = payload

    def generate_structured(self, prompt, system_instruction, response_schema, use_cache=True):
        return self._payload, {"model": "mock-gemini", "cached": False, "attempts": 1}


def test_summarize_product_reviews_contradictory_and_sampling() -> None:
    packets = [
        _make_pkt("R1", 0.2, "positive", "Battery lasts 9 hours reliably."),
        _make_pkt("R2", 0.3, "negative", "Hinge broke after a week."),
        _make_pkt("R3", 0.4, "positive", "Good sound but battery drains fast for R3."),
    ]
    payload = {
        "overall_summary": "Reviewers report mixed feedback across 3 reviews.",
        "strengths": [{"statement": "Reviewers report reliable audio/battery in R1.", "evidence_ids": ["R1"]}],
        "weaknesses": [{"statement": "Durability and battery complaints reported in R2 and R3.", "evidence_ids": ["R2", "R3"]}],
        "common_aspects": [{"aspect": "battery", "summary": "Conflicting battery reports.", "evidence_ids": ["R1", "R3"]}],
        "contradictory_feedback": [{"statement": "R1 praises battery while R3 reports fast drain.", "evidence_ids": ["R1", "R3"]}],
        "limitations": ["Small sample of 3 reviews; opinions are not verified product specs."],
    }
    summary, ver = summarize_product_reviews(
        packets,
        client=_MockSummarizerClient(payload),  # type: ignore[arg-type]
        max_packets=3,
    )
    assert ver["is_verified"] is True
    assert len(summary["contradictory_feedback"]) == 1


def test_summarize_empty_or_invalid_citation_raises() -> None:
    with pytest.raises(ValueError):
        summarize_product_reviews([], client=_MockSummarizerClient({}))  # type: ignore[arg-type]

    bad_payload = {
        "overall_summary": "Summary of product reviews.",
        "strengths": [{"statement": "Fake ref.", "evidence_ids": ["R999"]}],
        "weaknesses": [],
        "common_aspects": [],
        "contradictory_feedback": [],
        "limitations": ["Sample size."],
    }
    with pytest.raises(SummaryVerificationError):
        summarize_product_reviews(
            [_make_pkt("R1", 0.2, "positive", "Good item.")],
            client=_MockSummarizerClient(bad_payload),  # type: ignore[arg-type]
            max_verification_attempts=1,
        )
