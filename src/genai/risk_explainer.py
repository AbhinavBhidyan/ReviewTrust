"""Evidence-grounded single-review explanation generator using Gemini and citation verification."""

from __future__ import annotations

from typing import Any

from src.analysis.evidence_builder import validate_evidence_packet
from src.genai.citation_verifier import verify_risk_explanation
from src.genai.gemini_client import GeminiClient
from src.genai.prompts import SYSTEM_INSTRUCTION_EXPLAINER, build_explanation_prompt
from src.genai.schemas import RiskExplanationOutput


class ExplanationVerificationError(RuntimeError):
    """Raised when generated explanation fails citation/fact verification after bounded retries."""

    def __init__(self, message: str, verification_report: dict[str, Any]) -> None:
        super().__init__(message)
        self.verification_report = verification_report


def explain_review_evidence(
    evidence_packet: dict[str, Any],
    client: GeminiClient,
    max_verification_attempts: int = 2,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Generate and verify a structured explanation for a validated Phase 2 Evidence Packet."""
    validated_pkt = validate_evidence_packet(evidence_packet)

    correction_feedback: str | None = None
    last_report: dict[str, Any] = {}

    for attempt in range(1, max_verification_attempts + 1):
        prompt = build_explanation_prompt(
            validated_pkt,
            correction_feedback=correction_feedback,
        )
        raw_result, call_meta = client.generate_structured(
            prompt=prompt,
            system_instruction=SYSTEM_INSTRUCTION_EXPLAINER,
            response_schema=RiskExplanationOutput,
            use_cache=(attempt == 1),
        )
        parsed = RiskExplanationOutput.model_validate(raw_result)
        verification = verify_risk_explanation(parsed, validated_pkt)
        verification["verification_attempts"] = attempt
        verification["model_provenance"] = {
            "gemini_model": call_meta["model"],
            "cached": call_meta["cached"],
            "phase1_model": validated_pkt["models"]["fraud_classifier"],
            "sentiment_model": validated_pkt["models"]["sentiment_model"],
            "embedding_model": validated_pkt["models"]["embedding_model"],
        }

        if verification["is_verified"]:
            output_payload = parsed.model_dump()
            output_payload["provenance"] = verification["model_provenance"]
            return output_payload, verification

        last_report = verification
        correction_feedback = "; ".join(verification["errors"])

    raise ExplanationVerificationError(
        f"Generated explanation for review '{validated_pkt['review_id']}' failed citation verification "
        f"after {max_verification_attempts} attempt(s): {last_report.get('errors')}",
        verification_report=last_report,
    )
