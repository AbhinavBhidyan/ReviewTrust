"""Tests for deterministic citation, numerical, and metadata verification."""

from src.genai.citation_verifier import verify_product_summary, verify_risk_explanation
from src.genai.schemas import (
    ProductClaimItem,
    ProductSummaryOutput,
    RiskExplanationOutput,
    RiskFactorItem,
)


def _sample_packet() -> dict:
    return {
        "schema_version": "1.0.0",
        "review_id": "R001",
        "review_excerpt": "Great headphones, 8 hours battery life, worth checking out.",
        "fraud_risk": {
            "predicted_class": "truthful",
            "score": 0.35,
            "calibrated": False,
            "calibration_status": "uncalibrated_logistic_regression_probability",
            "model": "reviewtrust-tfidf-logreg-v1.0.0",
            "source": "phase1_tfidf_logreg",
        },
        "sentiment": {
            "label": "positive",
            "confidence": 0.91,
            "model": "cardiffnlp/twitter-roberta-base-sentiment-latest",
            "source": "transformer_sentiment",
        },
        "similar_reviews": [
            {
                "review_id": "R004",
                "similarity": 0.96,
                "category": "very_high",
                "is_exact_duplicate": True,
                "is_potential_paraphrase": False,
                "source": "semantic_similarity",
            }
        ],
        "signals": [
            {
                "type": "promotional_language",
                "severity": "low",
                "evidence": "must buy",
                "source": "linguistic_rules",
            }
        ],
        "rating_consistency": {
            "rating": 5.0,
            "status": "consistent",
            "mismatch_detected": False,
            "explanation": "Consistent.",
            "source": "rating_consistency",
        },
        "models": {
            "fraud_classifier": "reviewtrust-tfidf-logreg-v1.0.0",
            "sentiment_model": "cardiffnlp/twitter-roberta-base-sentiment-latest",
            "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
        },
        "limitations": ["Hotel-trained baseline; uncalibrated score."],
    }


def test_verify_valid_explanation_passes() -> None:
    pkt = _sample_packet()
    exp = RiskExplanationOutput(
        review_id="R001",
        summary="Review R001 has a low uncalibrated score of 0.35 and high similarity 0.96 to R004, warranting further inspection.",
        risk_factors=[
            RiskFactorItem(
                description="High semantic similarity (0.96) detected with R004.",
                evidence_ids=["R001", "R004"],
                signal_type="semantic_similarity",
                cited_numeric_values=[0.96],
            )
        ],
        limitations=["Score is uncalibrated and reviewer history is unavailable."],
    )
    report = verify_risk_explanation(exp, pkt)
    assert report["is_verified"] is True
    assert report["errors"] == []


def test_verify_rejects_invalid_review_ids_numbers_and_metadata() -> None:
    pkt = _sample_packet()
    bad = RiskExplanationOutput(
        review_id="R001",
        summary="Confirmed fake review by a verified purchase buyer with 0.99 fraud probability.",
        risk_factors=[
            RiskFactorItem(
                description="Matches unprovided review R999 with score 0.88.",
                evidence_ids=["R999"],
                signal_type="invented_signal",
                cited_numeric_values=[0.88],
            )
        ],
        limitations=["Hotel domain shift."],
    )
    report = verify_risk_explanation(bad, pkt)
    assert report["is_verified"] is False
    joined = " ".join(report["errors"])
    assert "R999" in joined
    assert "invented_signal" in joined
    assert "0.88" in joined
    assert "0.99" in joined
    assert "prohibited claim" in joined


def test_verify_rejects_close_unsupported_probability_087_vs_088() -> None:
    pkt = _sample_packet()
    pkt["similar_reviews"][0]["similarity"] = 0.88
    bad_close = RiskExplanationOutput(
        review_id="R001",
        summary="The fraud score is 0.87.",
        risk_factors=[
            RiskFactorItem(
                description="Fraud probability is 0.87.",
                evidence_ids=["R001"],
                signal_type="phase1_tfidf_logreg",
                cited_numeric_values=[0.87],
            )
        ],
        limitations=["Hotel domain shift."],
    )
    report = verify_risk_explanation(bad_close, pkt)
    assert report["is_verified"] is False
    assert any("0.87" in e for e in report["errors"])


def test_verify_product_summary_rejects_unknown_citation() -> None:
    pkt = _sample_packet()
    summary = ProductSummaryOutput(
        overall_summary="Reviewers mention positive battery life.",
        strengths=[ProductClaimItem(statement="Battery lasts 8 hours.", evidence_ids=["R001", "R777"])],
        weaknesses=[],
        common_aspects=[],
        contradictory_feedback=[],
        limitations=["Small sample size of 1 review."],
    )
    report = verify_product_summary(summary, [pkt])
    assert report["is_verified"] is False
    assert any("R777" in e for e in report["errors"])
