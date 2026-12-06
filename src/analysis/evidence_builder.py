"""Deterministic, schema-validated Evidence Packet builder for ReviewTrust Phase 2."""

from __future__ import annotations

import json
from typing import Any

from src.utils.config import EVIDENCE_SCHEMA_VERSION

REQUIRED_PACKET_KEYS = {
    "schema_version",
    "review_id",
    "review_excerpt",
    "fraud_risk",
    "sentiment",
    "similar_reviews",
    "signals",
    "rating_consistency",
    "models",
    "limitations",
}


def _bound_excerpt(text: str, max_chars: int = 320) -> str:
    cleaned = " ".join(text.split())
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max_chars - 3].rstrip() + "..."


def validate_evidence_packet(packet: dict[str, Any]) -> dict[str, Any]:
    """Validate required fields, score bounds, calibration flags, and JSON serializability."""
    missing = REQUIRED_PACKET_KEYS - set(packet.keys())
    if missing:
        raise ValueError(f"Evidence packet missing required fields: {sorted(missing)}")

    if not isinstance(packet["review_id"], str) or not packet["review_id"].strip():
        raise ValueError("Evidence packet 'review_id' must be a non-empty string.")

    fraud_risk = packet["fraud_risk"]
    score = fraud_risk.get("score")
    if not isinstance(score, (int, float)) or not (0.0 <= float(score) <= 1.0):
        raise ValueError(f"Invalid fraud_risk score: {score}")
    if fraud_risk.get("calibrated") is not False:
        raise ValueError("Phase 1 fraud_risk must explicitly mark calibrated=False.")

    sentiment = packet["sentiment"]
    conf = sentiment.get("confidence")
    if not isinstance(conf, (int, float)) or not (0.0 <= float(conf) <= 1.0):
        raise ValueError(f"Invalid sentiment confidence: {conf}")
    if sentiment.get("label") not in {"positive", "neutral", "negative"}:
        raise ValueError(f"Invalid sentiment label: {sentiment.get('label')}")

    for idx, sim in enumerate(packet["similar_reviews"]):
        s_val = sim.get("similarity")
        if not isinstance(s_val, (int, float)) or not (0.0 <= float(s_val) <= 1.0):
            raise ValueError(f"Invalid similarity score at index {idx}: {s_val}")
        if sim.get("review_id") == packet["review_id"]:
            raise ValueError("Evidence packet similar_reviews cannot reference itself.")

    for idx, sig in enumerate(packet["signals"]):
        if not sig.get("source"):
            raise ValueError(f"Signal at index {idx} is missing provenance 'source'.")

    # Ensure JSON serializability
    json.dumps(packet)
    return packet


def build_evidence_packet(analysis_result: dict[str, Any]) -> dict[str, Any]:
    """Construct and validate a Phase 3-ready Evidence Packet from an analysis record."""
    fraud = analysis_result["fraud_risk"]
    sent = analysis_result["sentiment"]
    sim_matches = analysis_result.get("similar_reviews", [])
    ling = analysis_result.get("linguistic_analysis", {})
    rating_cons = analysis_result.get("rating_consistency", {})

    signals: list[dict[str, Any]] = []
    for sig in ling.get("signals", []):
        signals.append(
            {
                "type": sig["type"],
                "severity": sig["severity"],
                "evidence": sig["evidence"],
                "source": sig["source"],
            }
        )

    if rating_cons.get("mismatch_detected"):
        signals.append(
            {
                "type": rating_cons.get("mismatch_type", "rating_sentiment_mismatch"),
                "severity": rating_cons.get("severity", "medium"),
                "evidence": rating_cons.get("explanation", ""),
                "source": "rating_consistency",
            }
        )

    bounded_matches = [
        {
            "review_id": m["review_id"],
            "similarity": m["similarity"],
            "category": m["category"],
            "is_exact_duplicate": m["is_exact_duplicate"],
            "is_potential_paraphrase": m["is_potential_paraphrase"],
            "source": "semantic_similarity",
        }
        for m in sim_matches
    ]

    packet: dict[str, Any] = {
        "schema_version": EVIDENCE_SCHEMA_VERSION,
        "review_id": str(analysis_result["review_id"]),
        "review_excerpt": _bound_excerpt(str(analysis_result["text"])),
        "fraud_risk": {
            "predicted_class": fraud["predicted_class"],
            "score": float(fraud["uncalibrated_deceptive_probability"]),
            "calibrated": False,
            "calibration_status": fraud["calibration_status"],
            "model": fraud["model_id"],
            "source": "phase1_tfidf_logreg",
        },
        "sentiment": {
            "label": sent["sentiment"],
            "confidence": float(sent["confidence"]),
            "model": sent["model"],
            "source": "transformer_sentiment",
        },
        "similar_reviews": bounded_matches,
        "signals": signals,
        "rating_consistency": {
            "rating": rating_cons.get("rating"),
            "status": rating_cons.get("status", "missing_rating"),
            "mismatch_detected": bool(rating_cons.get("mismatch_detected", False)),
            "explanation": rating_cons.get("explanation", ""),
            "source": "rating_consistency",
        },
        "models": analysis_result["models"],
        "limitations": list(analysis_result["warnings"]),
    }

    return validate_evidence_packet(packet)
