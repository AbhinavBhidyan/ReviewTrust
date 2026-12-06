"""Experimental comparative product summarization (All vs. Risk-Filtered) for Phase 3."""

from __future__ import annotations

from typing import Any

from src.analysis.evidence_builder import validate_evidence_packet
from src.genai.citation_verifier import verify_comparative_summary
from src.genai.gemini_client import GeminiClient
from src.genai.prompts import SYSTEM_INSTRUCTION_SUMMARIZER, build_comparative_summary_prompt
from src.genai.schemas import ComparativeSummaryOutput

DEFAULT_EXPERIMENTAL_SCORE_THRESHOLD = 0.50


def apply_experimental_exclusion_rule(
    evidence_packets: list[dict[str, Any]],
    score_threshold: float = DEFAULT_EXPERIMENTAL_SCORE_THRESHOLD,
    exclude_exact_duplicates: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    """Filter reviews using an explicit experimental rule (does NOT confirm fake reviews)."""
    if not (0.0 <= score_threshold <= 1.0):
        raise ValueError(f"score_threshold must be in [0, 1], got {score_threshold}")

    kept: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []

    for pkt in evidence_packets:
        reasons: list[str] = []
        score = float(pkt["fraud_risk"]["score"])
        if score >= score_threshold:
            reasons.append(
                f"uncalibrated_phase1_score ({score:.4f}) >= {score_threshold:.2f} (experimental threshold)"
            )
        if exclude_exact_duplicates and any(
            m.get("is_exact_duplicate") for m in pkt.get("similar_reviews", [])
        ):
            reasons.append("exact_duplicate_match_detected")

        if reasons:
            excluded.append({"review_id": pkt["review_id"], "reasons": reasons})
        else:
            kept.append(pkt)

    rule_desc = (
        f"Experimental exclusion of reviews with uncalibrated Phase 1 hotel-model score >= "
        f"{score_threshold:.2f}"
        + (" or exact textual duplicate matches" if exclude_exact_duplicates else "")
        + ". This is an unvalidated exploratory filter, not removal of confirmed fake reviews."
    )
    return kept, excluded, rule_desc


def compare_product_summaries(
    evidence_packets: list[dict[str, Any]],
    client: GeminiClient,
    product_category: str = "retail_product",
    score_threshold: float = DEFAULT_EXPERIMENTAL_SCORE_THRESHOLD,
    exclude_exact_duplicates: bool = True,
    min_remaining_reviews: int = 2,
    max_verification_attempts: int = 2,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Compare Summary A (all reviews) vs Summary B (after experimental risk exclusion)."""
    if not evidence_packets:
        raise ValueError("Cannot compare summaries on an empty list of evidence packets.")

    validated = [validate_evidence_packet(p) for p in evidence_packets]
    filtered_packets, excluded_details, rule_desc = apply_experimental_exclusion_rule(
        validated,
        score_threshold=score_threshold,
        exclude_exact_duplicates=exclude_exact_duplicates,
    )
    excluded_ids = [item["review_id"] for item in excluded_details]

    if len(filtered_packets) < min_remaining_reviews:
        insufficient_payload = {
            "status": "insufficient_evidence",
            "message": (
                f"Only {len(filtered_packets)} review(s) remained after experimental exclusion "
                f"(minimum required: {min_remaining_reviews}). Reliable comparison skipped."
            ),
            "exclusion_rule_description": rule_desc,
            "excluded_reviews": excluded_details,
            "remaining_review_ids": [p["review_id"] for p in filtered_packets],
            "limitations": [
                "Insufficient remaining reviews after filtering to perform comparative synthesis.",
                rule_desc,
            ],
        }
        verification = {
            "is_verified": True,
            "status": "insufficient_evidence",
            "errors": [],
        }
        return insufficient_payload, verification

    correction_feedback: str | None = None
    last_report: dict[str, Any] = {}

    for attempt in range(1, max_verification_attempts + 1):
        prompt = build_comparative_summary_prompt(
            all_packets=validated,
            filtered_packets=filtered_packets,
            excluded_details=excluded_details,
            exclusion_rule_description=rule_desc,
            product_category=product_category,
            correction_feedback=correction_feedback,
        )
        raw_result, call_meta = client.generate_structured(
            prompt=prompt,
            system_instruction=SYSTEM_INSTRUCTION_SUMMARIZER,
            response_schema=ComparativeSummaryOutput,
            use_cache=(attempt == 1),
        )
        parsed = ComparativeSummaryOutput.model_validate(raw_result)
        verification = verify_comparative_summary(
            parsed,
            all_packets=validated,
            filtered_packets=filtered_packets,
            expected_excluded_ids=excluded_ids,
        )
        verification["verification_attempts"] = attempt
        verification["gemini_model"] = call_meta["model"]

        if verification["is_verified"]:
            payload = parsed.model_dump()
            payload["status"] = "completed"
            payload["excluded_details"] = excluded_details
            payload["provenance"] = {
                "gemini_model": call_meta["model"],
                "cached": call_meta["cached"],
                "total_reviews_a": len(validated),
                "filtered_reviews_b": len(filtered_packets),
            }
            return payload, verification

        last_report = verification
        correction_feedback = "; ".join(verification["errors"])

    raise RuntimeError(
        f"Comparative summary failed citation verification after {max_verification_attempts} "
        f"attempt(s): {last_report.get('errors')}"
    )
