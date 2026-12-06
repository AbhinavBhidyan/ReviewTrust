"""Evidence-grounded product review summarizer using Gemini and citation verification."""

from __future__ import annotations

from typing import Any

from src.analysis.evidence_builder import validate_evidence_packet
from src.genai.citation_verifier import verify_product_summary
from src.genai.gemini_client import GeminiClient
from src.genai.prompts import SYSTEM_INSTRUCTION_SUMMARIZER, build_product_summary_prompt
from src.genai.schemas import ProductSummaryOutput

MAX_PACKETS_PER_SUMMARY = 25


class SummaryVerificationError(RuntimeError):
    """Raised when generated product summary fails citation verification."""

    def __init__(self, message: str, verification_report: dict[str, Any]) -> None:
        super().__init__(message)
        self.verification_report = verification_report


def _select_representative_packets(
    evidence_packets: list[dict[str, Any]],
    max_packets: int = MAX_PACKETS_PER_SUMMARY,
) -> tuple[list[dict[str, Any]], bool]:
    """Bound prompt payload size on large collections by keeping a balanced representative sample."""
    if len(evidence_packets) <= max_packets:
        return evidence_packets, False

    # Prioritize diverse sentiments + highest/lowest uncalibrated scores without touching raw datasets
    sorted_by_score = sorted(
        evidence_packets,
        key=lambda p: float(p["fraud_risk"]["score"]),
        reverse=True,
    )
    half = max_packets // 2
    selected = sorted_by_score[:half] + sorted_by_score[-(max_packets - half) :]
    seen: set[str] = set()
    deduped: list[dict[str, Any]] = []
    for pkt in selected:
        rid = str(pkt["review_id"])
        if rid not in seen:
            seen.add(rid)
            deduped.append(pkt)
    return deduped, True


def summarize_product_reviews(
    evidence_packets: list[dict[str, Any]],
    client: GeminiClient,
    product_category: str = "retail_product",
    max_packets: int = MAX_PACKETS_PER_SUMMARY,
    max_verification_attempts: int = 2,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Generate and verify a structured product-level summary grounded in evidence packets."""
    if not evidence_packets:
        raise ValueError("Cannot summarize an empty list of evidence packets.")

    validated = [validate_evidence_packet(p) for p in evidence_packets]
    bounded_packets, was_sampled = _select_representative_packets(validated, max_packets=max_packets)

    correction_feedback: str | None = None
    last_report: dict[str, Any] = {}

    for attempt in range(1, max_verification_attempts + 1):
        prompt = build_product_summary_prompt(
            bounded_packets,
            product_category=product_category,
            correction_feedback=correction_feedback,
        )
        raw_result, call_meta = client.generate_structured(
            prompt=prompt,
            system_instruction=SYSTEM_INSTRUCTION_SUMMARIZER,
            response_schema=ProductSummaryOutput,
            use_cache=(attempt == 1),
        )
        parsed = ProductSummaryOutput.model_validate(raw_result)
        verification = verify_product_summary(parsed, bounded_packets)
        verification["verification_attempts"] = attempt
        verification["total_input_reviews"] = len(validated)
        verification["reviews_sent_to_gemini"] = len(bounded_packets)
        verification["was_sampled"] = was_sampled
        verification["gemini_model"] = call_meta["model"]

        if verification["is_verified"]:
            payload = parsed.model_dump()
            payload["provenance"] = {
                "gemini_model": call_meta["model"],
                "cached": call_meta["cached"],
                "total_input_reviews": len(validated),
                "reviews_summarized": len(bounded_packets),
                "was_sampled": was_sampled,
            }
            return payload, verification

        last_report = verification
        correction_feedback = "; ".join(verification["errors"])

    raise SummaryVerificationError(
        f"Product summary failed citation verification after {max_verification_attempts} attempt(s): "
        f"{last_report.get('errors')}",
        verification_report=last_report,
    )
