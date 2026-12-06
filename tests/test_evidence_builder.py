"""Unit tests for Evidence Packet construction, validation, and JSON serialization."""

import json

import pytest

from src.analysis.evidence_builder import build_evidence_packet, validate_evidence_packet


def _sample_analysis_record() -> dict:
    return {
        "review_id": "R001",
        "text": "Good battery life of 8 hours and sturdy hinge.",
        "fraud_risk": {
            "predicted_class": "truthful",
            "uncalibrated_deceptive_probability": 0.28,
            "calibration_status": "uncalibrated_logistic_regression_probability",
            "model_id": "reviewtrust-tfidf-logreg-v1.0.0",
        },
        "sentiment": {
            "sentiment": "positive",
            "confidence": 0.91,
            "model": "cardiffnlp/twitter-roberta-base-sentiment-latest",
        },
        "similar_reviews": [
            {
                "review_id": "R002",
                "similarity": 0.89,
                "category": "high",
                "is_exact_duplicate": False,
                "is_potential_paraphrase": True,
            }
        ],
        "linguistic_analysis": {
            "signals": [
                {
                    "type": "product_specific_details",
                    "severity": "info",
                    "evidence": "battery, 8 hours, hinge",
                    "source": "linguistic_rules",
                }
            ]
        },
        "rating_consistency": {
            "rating": 4.0,
            "status": "consistent",
            "mismatch_detected": False,
            "explanation": "Rating (4/5) is broadly consistent with positive sentiment.",
        },
        "models": {
            "fraud_classifier": "reviewtrust-tfidf-logreg-v1.0.0",
            "sentiment_model": "cardiffnlp/twitter-roberta-base-sentiment-latest",
            "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
        },
        "warnings": ["Hotel-trained classifier; retail-domain performance unverified."],
    }


def test_build_and_serialize_evidence_packet() -> None:
    packet = build_evidence_packet(_sample_analysis_record())
    assert packet["schema_version"] == "1.0.0"
    assert packet["fraud_risk"]["calibrated"] is False
    assert packet["similar_reviews"][0]["review_id"] == "R002"
    serialized = json.dumps(packet)
    assert isinstance(serialized, str)


def test_validate_evidence_packet_rejects_invalid_fields() -> None:
    packet = build_evidence_packet(_sample_analysis_record())

    bad_score = dict(packet)
    bad_score["fraud_risk"] = {**packet["fraud_risk"], "score": 1.5}
    with pytest.raises(ValueError):
        validate_evidence_packet(bad_score)

    self_ref = dict(packet)
    self_ref["similar_reviews"] = [{"review_id": "R001", "similarity": 1.0}]
    with pytest.raises(ValueError):
        validate_evidence_packet(self_ref)

    calibrated_bad = dict(packet)
    calibrated_bad["fraud_risk"] = {**packet["fraud_risk"], "calibrated": True}
    with pytest.raises(ValueError):
        validate_evidence_packet(calibrated_bad)
