"""Rating vs. transformer-sentiment consistency checker for ReviewTrust Phase 2."""

from __future__ import annotations

import math
from typing import Any

CAVEAT_NOTE = (
    "Rating-sentiment mismatch is an auxiliary consistency indicator, not proof of fraud. "
    "Sarcasm, mixed pros/cons, nuanced phrasing, or accidental star selection can cause mismatches."
)


def validate_rating(rating: Any) -> float | None:
    """Validate optional star rating in [1, 5], rejecting invalid types or out-of-range values."""
    if rating is None:
        return None
    if isinstance(rating, bool):
        raise TypeError("Rating cannot be a boolean.")
    if not isinstance(rating, (int, float)):
        raise TypeError(f"Rating must be numeric (1 to 5) or None, got {type(rating).__name__}.")
    rating_f = float(rating)
    if math.isnan(rating_f):
        return None
    if not (1.0 <= rating_f <= 5.0):
        raise ValueError(f"Rating must be between 1 and 5 inclusive, got {rating}.")
    return rating_f


def check_rating_consistency(
    rating: Any,
    sentiment: str,
    sentiment_confidence: float,
    confidence_threshold: float = 0.60,
) -> dict[str, Any]:
    """Compare a 1-5 star rating against transformer sentiment polarity."""
    validated_rating = validate_rating(rating)
    norm_sentiment = str(sentiment).strip().lower()

    if validated_rating is None:
        return {
            "rating": None,
            "status": "missing_rating",
            "mismatch_detected": False,
            "mismatch_type": None,
            "severity": None,
            "explanation": "No star rating provided; rating consistency check skipped.",
            "caveat": CAVEAT_NOTE,
        }

    if norm_sentiment not in {"positive", "neutral", "negative"}:
        raise ValueError(f"Unsupported sentiment label: '{sentiment}'.")

    if validated_rating <= 2.0:
        rating_direction = "negative"
    elif validated_rating >= 4.0:
        rating_direction = "positive"
    else:
        rating_direction = "neutral"

    # Only flag strong directional contradictions when sentiment confidence passes threshold
    if rating_direction == "negative" and norm_sentiment == "positive" and sentiment_confidence >= confidence_threshold:
        return {
            "rating": validated_rating,
            "status": "mismatch",
            "mismatch_detected": True,
            "mismatch_type": "low_rating_positive_text",
            "severity": "medium",
            "explanation": (
                f"Low rating ({validated_rating:g}/5) conflicts with positive review sentiment "
                f"(confidence={sentiment_confidence:.2f})."
            ),
            "caveat": CAVEAT_NOTE,
        }

    if rating_direction == "positive" and norm_sentiment == "negative" and sentiment_confidence >= confidence_threshold:
        return {
            "rating": validated_rating,
            "status": "mismatch",
            "mismatch_detected": True,
            "mismatch_type": "high_rating_negative_text",
            "severity": "medium",
            "explanation": (
                f"High rating ({validated_rating:g}/5) conflicts with negative review sentiment "
                f"(confidence={sentiment_confidence:.2f})."
            ),
            "caveat": CAVEAT_NOTE,
        }

    if validated_rating in {1.0, 5.0} and norm_sentiment == "neutral" and sentiment_confidence >= confidence_threshold:
        return {
            "rating": validated_rating,
            "status": "weak_mismatch",
            "mismatch_detected": True,
            "mismatch_type": "extreme_rating_neutral_text",
            "severity": "low",
            "explanation": (
                f"Extreme rating ({validated_rating:g}/5) paired with neutral/mixed text "
                f"(confidence={sentiment_confidence:.2f})."
            ),
            "caveat": CAVEAT_NOTE,
        }

    return {
        "rating": validated_rating,
        "status": "consistent",
        "mismatch_detected": False,
        "mismatch_type": None,
        "severity": None,
        "explanation": (
            f"Rating ({validated_rating:g}/5) is broadly consistent with {norm_sentiment} sentiment."
        ),
        "caveat": CAVEAT_NOTE,
    }
