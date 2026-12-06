"""Unit and live-integration tests for the unified Phase 2 ReviewAnalyzer."""

import json

import pytest

from src.analysis.review_analyzer import ReviewAnalyzer, analyze_reviews
from src.utils.config import DOMAIN_SHIFT_WARNING, MODEL_PATH


class _MockFraudPredictor:
    def predict(self, texts):
        return [
            {
                "predicted_label": 0,
                "predicted_class": "truthful",
                "uncalibrated_deceptive_probability": 0.25,
                "uncalibrated_truthful_probability": 0.75,
                "calibration_status": "uncalibrated_logistic_regression_probability",
                "model_id": "reviewtrust-tfidf-logreg-v1.0.0",
                "model_version": "1.0.0-phase1-baseline",
                "was_truncated": False,
            }
            for _ in texts
        ]


class _MockSentimentAnalyzer:
    last_load_time_ms = 1.0

    def predict(self, texts):
        return [
            {
                "sentiment": "positive",
                "confidence": 0.90,
                "scores": {"negative": 0.04, "neutral": 0.06, "positive": 0.90},
                "model": "mock-roberta",
                "device": "cpu",
                "was_truncated": False,
            }
            for _ in texts
        ]


class _MockSimilarityAnalyzer:
    last_load_time_ms = 1.0

    def analyze_batch(self, reviews, min_similarity=0.70):
        per_review = {str(r["review_id"]): [] for r in reviews}
        return {
            "model": "mock-minilm",
            "device": "cpu",
            "total_reviews": len(reviews),
            "min_similarity_threshold": min_similarity,
            "disclaimer": "Provisional bands only.",
            "pairs": [],
            "exact_duplicates": [],
            "potential_paraphrases": [],
            "per_review_matches": per_review,
        }


def test_review_analyzer_batch_missing_metadata_and_domain_warning() -> None:
    analyzer = ReviewAnalyzer(
        fraud_predictor=_MockFraudPredictor(),  # type: ignore[arg-type]
        sentiment_analyzer=_MockSentimentAnalyzer(),  # type: ignore[arg-type]
        similarity_analyzer=_MockSimilarityAnalyzer(),  # type: ignore[arg-type]
    )
    out = analyzer.analyze(
        reviews=[
            {"review_id": "R101", "text": "Great camera and 10 hours battery."},
            {"text": "Terrible delivery delay.", "rating": 5},
        ],
        product_category="electronics",
    )

    assert out["total_reviews"] == 2
    assert out["domain_shift_warning"] == DOMAIN_SHIFT_WARNING
    assert out["results"][0]["rating"] is None
    assert out["results"][0]["rating_consistency"]["status"] == "missing_rating"
    assert out["results"][1]["review_id"] == "R002"
    assert DOMAIN_SHIFT_WARNING in out["evidence_packets"][0]["limitations"]

    # Ensure JSON serializability of entire analyzer output
    json.dumps(out)


def test_review_analyzer_rejects_duplicate_ids_and_empty_inputs() -> None:
    analyzer = ReviewAnalyzer(
        fraud_predictor=_MockFraudPredictor(),  # type: ignore[arg-type]
        sentiment_analyzer=_MockSentimentAnalyzer(),  # type: ignore[arg-type]
        similarity_analyzer=_MockSimilarityAnalyzer(),  # type: ignore[arg-type]
    )
    with pytest.raises(ValueError):
        analyzer.analyze([])
    with pytest.raises(ValueError):
        analyzer.analyze(
            [
                {"review_id": "DUP", "text": "First review."},
                {"review_id": "DUP", "text": "Second review."},
            ]
        )


def test_live_phase2_integration_with_real_models() -> None:
    """Actual integration test using Phase 1 Joblib model + downloaded transformers."""
    if not MODEL_PATH.exists():
        pytest.skip("Phase 1 model artifact not present.")

    out = analyze_reviews(
        reviews=[
            {
                "review_id": "LIVE_1",
                "rating": 4,
                "text": "Good audio clarity and 8 hours battery life, though plastic hinge feels stiff.",
            },
            {
                "review_id": "LIVE_2",
                "rating": 5,
                "text": "Amazing product!!! Best product ever!!! Must buy!!!",
            },
        ],
        product_category="consumer_electronics",
    )
    assert out["total_reviews"] == 2
    assert len(out["evidence_packets"]) == 2
    assert out["evidence_packets"][0]["sentiment"]["label"] in {"positive", "neutral", "negative"}
    assert 0.0 <= out["evidence_packets"][0]["fraud_risk"]["score"] <= 1.0
    assert out["domain_shift_warning"] == DOMAIN_SHIFT_WARNING
