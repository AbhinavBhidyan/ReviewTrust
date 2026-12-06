"""Programmatic citation, numerical, and prohibited-claim verification for Phase 3."""

from __future__ import annotations

import re
from typing import Any

from src.genai.schemas import (
    ComparativeSummaryOutput,
    ProductSummaryOutput,
    RiskExplanationOutput,
)

VALIDATION_SCOPE_LIMITATION = (
    "Programmatic verification checks schema compliance, review_id membership, signal types, "
    "numeric fidelity against evidence packets, and prohibited metadata/verdict claims. "
    "Free-form natural-language semantics cannot be exhaustively verified as hallucination-free."
)

# Patterns for unavailable metadata or absolute fraud/authenticity verdicts
PROHIBITED_ABSOLUTE_CLAIM_RE = re.compile(
    r"\b(?:confirmed fake|confirmed fraud|proven fraud|proven coordinated fraud|"
    r"100%\s*fake|100%\s*genuine|definitely fake|definitely genuine|"
    r"verified purchase|verified buyer|account age|ip address|seller collusion|"
    r"reviewer history|posting timestamp|posted at \d|bought this item)\b",
    re.IGNORECASE,
)
NEGATION_CONTEXT_RE = re.compile(
    r"\b(?:no|not|without|missing|absent|unavailable|lack|lacks|neither|nor|cannot|never|do not|does not)\b",
    re.IGNORECASE,
)
DECIMAL_OR_PCT_RE = re.compile(r"(?<!\w)(\d+\.\d+|\d+(?:\.\d+)?%)(?!\w)")


def _extract_evidence_numbers(evidence_packet: dict[str, Any]) -> set[float]:
    """Collect valid numeric values present in a Phase 2 Evidence Packet."""
    nums: set[float] = set()
    score = float(evidence_packet["fraud_risk"]["score"])
    nums.update({score, round(score * 100.0, 2), round(score * 100.0, 1)})

    conf = float(evidence_packet["sentiment"]["confidence"])
    nums.update({conf, round(conf * 100.0, 2), round(conf * 100.0, 1)})

    rating = evidence_packet.get("rating_consistency", {}).get("rating")
    if isinstance(rating, (int, float)):
        nums.add(float(rating))

    for sim in evidence_packet.get("similar_reviews", []):
        s_val = float(sim["similarity"])
        nums.update({s_val, round(s_val * 100.0, 2), round(s_val * 100.0, 1)})

    for sig in evidence_packet.get("signals", []):
        for tok in re.findall(r"\d+(?:\.\d+)?", str(sig.get("evidence", ""))):
            nums.add(float(tok))

    # Also allow any numeric literals appearing in the bounded excerpt (e.g., "9 hours")
    for tok in re.findall(r"\d+(?:\.\d+)?", str(evidence_packet.get("review_excerpt", ""))):
        nums.add(float(tok))

    return nums


def _is_number_supported(val: float, allowed_nums: set[float]) -> bool:
    """Check numeric fidelity with tight unit-interval tolerance (0.005) and percentage tolerance (0.1)."""
    tol = 0.005 if abs(val) <= 1.0 else 0.1
    return any(abs(val - a) <= tol for a in allowed_nums)


def _find_unsupported_text_numbers(text: str, allowed_nums: set[float]) -> list[str]:
    bad: list[str] = []
    for match in DECIMAL_OR_PCT_RE.finditer(text):
        raw = match.group(1)
        val = float(raw.rstrip("%"))
        if not _is_number_supported(val, allowed_nums):
            bad.append(raw)
    return bad


def _find_prohibited_claims(text: str) -> list[str]:
    flagged: list[str] = []
    for match in PROHIBITED_ABSOLUTE_CLAIM_RE.finditer(text):
        window_start = max(0, match.start() - 45)
        prefix = text[window_start : match.start()]
        if NEGATION_CONTEXT_RE.search(prefix):
            continue
        flagged.append(match.group(0))
    return flagged


def _permitted_signal_types(evidence_packet: dict[str, Any]) -> set[str]:
    allowed = {"phase1_tfidf_logreg", "transformer_sentiment"}
    if evidence_packet.get("similar_reviews"):
        allowed.add("semantic_similarity")
    if evidence_packet.get("rating_consistency", {}).get("rating") is not None:
        allowed.add("rating_consistency")
    for sig in evidence_packet.get("signals", []):
        if sig.get("type"):
            allowed.add(str(sig["type"]))
    return allowed


def verify_risk_explanation(
    explanation: RiskExplanationOutput,
    evidence_packet: dict[str, Any],
) -> dict[str, Any]:
    """Deterministically verify citations, signal types, numbers, and claims in an explanation."""
    errors: list[str] = []
    warnings: list[str] = []

    target_id = str(evidence_packet["review_id"])
    permitted_ids = {target_id} | {
        str(m["review_id"]) for m in evidence_packet.get("similar_reviews", [])
    }
    permitted_signals = _permitted_signal_types(evidence_packet)
    allowed_nums = _extract_evidence_numbers(evidence_packet)

    if explanation.review_id != target_id:
        errors.append(
            f"Explanation review_id '{explanation.review_id}' does not match evidence '{target_id}'."
        )

    cited_ids: list[str] = []
    cited_signals: list[str] = []

    for idx, factor in enumerate(explanation.risk_factors):
        for eid in factor.evidence_ids:
            cited_ids.append(eid)
            if eid not in permitted_ids:
                errors.append(f"risk_factors[{idx}] cites unknown or out-of-scope review_id '{eid}'.")
        cited_signals.append(factor.signal_type)
        if factor.signal_type not in permitted_signals:
            errors.append(
                f"risk_factors[{idx}] cites unsupported signal_type '{factor.signal_type}'. "
                f"Permitted: {sorted(permitted_signals)}"
            )
        for num in factor.cited_numeric_values:
            if not _is_number_supported(num, allowed_nums):
                errors.append(f"risk_factors[{idx}] cites unsupported numeric value {num}.")

        bad_desc_nums = _find_unsupported_text_numbers(factor.description, allowed_nums)
        if bad_desc_nums:
            errors.append(
                f"risk_factors[{idx}] description contains unsupported numeric value(s): {bad_desc_nums}"
            )
        bad_claims = _find_prohibited_claims(factor.description)
        if bad_claims:
            errors.append(
                f"risk_factors[{idx}] description makes prohibited claim(s): {bad_claims}"
            )

    bad_summary_nums = _find_unsupported_text_numbers(explanation.summary, allowed_nums)
    if bad_summary_nums:
        errors.append(f"summary contains unsupported numeric value(s): {bad_summary_nums}")

    bad_summary_claims = _find_prohibited_claims(explanation.summary)
    if bad_summary_claims:
        errors.append(f"summary makes prohibited claim(s): {bad_summary_claims}")

    if not explanation.limitations:
        errors.append("Explanation must include at least one explicit limitation.")

    return {
        "is_verified": len(errors) == 0,
        "target_review_id": target_id,
        "cited_review_ids": sorted(set(cited_ids)),
        "cited_signal_types": sorted(set(cited_signals)),
        "errors": errors,
        "warnings": warnings,
        "validation_scope_note": VALIDATION_SCOPE_LIMITATION,
    }


def verify_product_summary(
    summary: ProductSummaryOutput,
    evidence_packets: list[dict[str, Any]],
) -> dict[str, Any]:
    """Verify that all claims in a ProductSummaryOutput cite valid reviews and avoid prohibited claims."""
    errors: list[str] = []
    permitted_ids = {str(p["review_id"]) for p in evidence_packets}
    allowed_nums: set[float] = {float(len(evidence_packets))}
    for pkt in evidence_packets:
        allowed_nums.update(_extract_evidence_numbers(pkt))

    cited_ids: list[str] = []

    def _check_claim_list(items: list[Any], field_name: str) -> None:
        for idx, item in enumerate(items):
            for eid in item.evidence_ids:
                cited_ids.append(eid)
                if eid not in permitted_ids:
                    errors.append(f"{field_name}[{idx}] cites unknown review_id '{eid}'.")
            text_val = getattr(item, "statement", getattr(item, "summary", ""))
            bad_claims = _find_prohibited_claims(text_val)
            if bad_claims:
                errors.append(f"{field_name}[{idx}] makes prohibited claim(s): {bad_claims}")
            bad_nums = _find_unsupported_text_numbers(text_val, allowed_nums)
            if bad_nums:
                errors.append(f"{field_name}[{idx}] contains unsupported numeric value(s): {bad_nums}")

    _check_claim_list(summary.strengths, "strengths")
    _check_claim_list(summary.weaknesses, "weaknesses")
    _check_claim_list(summary.common_aspects, "common_aspects")
    _check_claim_list(summary.contradictory_feedback, "contradictory_feedback")

    bad_overall_claims = _find_prohibited_claims(summary.overall_summary)
    if bad_overall_claims:
        errors.append(f"overall_summary makes prohibited claim(s): {bad_overall_claims}")

    bad_overall_nums = _find_unsupported_text_numbers(summary.overall_summary, allowed_nums)
    if bad_overall_nums:
        errors.append(f"overall_summary contains unsupported numeric value(s): {bad_overall_nums}")

    return {
        "is_verified": len(errors) == 0,
        "permitted_review_ids": sorted(permitted_ids),
        "cited_review_ids": sorted(set(cited_ids)),
        "errors": errors,
        "validation_scope_note": VALIDATION_SCOPE_LIMITATION,
    }


def verify_comparative_summary(
    comparative: ComparativeSummaryOutput,
    all_packets: list[dict[str, Any]],
    filtered_packets: list[dict[str, Any]],
    expected_excluded_ids: list[str],
) -> dict[str, Any]:
    """Verify both Summary A and Summary B plus excluded_review_ids fidelity."""
    errors: list[str] = []

    ver_a = verify_product_summary(comparative.summary_a_all_reviews, all_packets)
    ver_b = verify_product_summary(comparative.summary_b_filtered_reviews, filtered_packets)

    for err in ver_a["errors"]:
        errors.append(f"Summary A: {err}")
    for err in ver_b["errors"]:
        errors.append(f"Summary B: {err}")

    if set(comparative.excluded_review_ids) != set(expected_excluded_ids):
        errors.append(
            f"excluded_review_ids {comparative.excluded_review_ids} does not match expected "
            f"{expected_excluded_ids}."
        )

    for idx, diff in enumerate(comparative.key_differences):
        bad_claims = _find_prohibited_claims(diff)
        if bad_claims:
            errors.append(f"key_differences[{idx}] makes prohibited claim(s): {bad_claims}")

    return {
        "is_verified": len(errors) == 0,
        "summary_a_verification": ver_a,
        "summary_b_verification": ver_b,
        "errors": errors,
        "validation_scope_note": VALIDATION_SCOPE_LIMITATION,
    }
