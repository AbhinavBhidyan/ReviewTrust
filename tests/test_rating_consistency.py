"""Unit tests for rating-sentiment consistency analysis."""

import pytest

from src.nlp.rating_consistency import check_rating_consistency, validate_rating


def test_validate_rating_boundaries_and_errors() -> None:
    assert validate_rating(1) == 1.0
    assert validate_rating(5) == 5.0
    assert validate_rating(None) is None

    with pytest.raises(ValueError):
        validate_rating(0)
    with pytest.raises(ValueError):
        validate_rating(6)
    with pytest.raises(TypeError):
        validate_rating(True)
    with pytest.raises(TypeError):
        validate_rating("5")


def test_rating_sentiment_mismatch_and_missing_rating() -> None:
    low_pos = check_rating_consistency(rating=1, sentiment="positive", sentiment_confidence=0.92)
    assert low_pos["mismatch_detected"] is True
    assert low_pos["mismatch_type"] == "low_rating_positive_text"

    high_neg = check_rating_consistency(rating=5, sentiment="negative", sentiment_confidence=0.88)
    assert high_neg["mismatch_detected"] is True
    assert high_neg["mismatch_type"] == "high_rating_negative_text"

    consistent = check_rating_consistency(rating=5, sentiment="positive", sentiment_confidence=0.91)
    assert consistent["mismatch_detected"] is False
    assert consistent["status"] == "consistent"

    missing = check_rating_consistency(rating=None, sentiment="positive", sentiment_confidence=0.91)
    assert missing["mismatch_detected"] is False
    assert missing["status"] == "missing_rating"
