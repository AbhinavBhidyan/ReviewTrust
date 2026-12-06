"""Unified Phase 3 GenAI Pipeline connecting Phase 1/2 NLP with Gemini & Citation Verification."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
from pathlib import Path
import time
from typing import Any

from src.analysis.review_analyzer import ReviewAnalyzer, SYNTHETIC_DEMO_REVIEWS
from src.genai.gemini_client import (
    GeminiAPIError,
    GeminiAuthError,
    GeminiClient,
    GeminiConfigError,
    GeminiRateLimitError,
)
from src.genai.product_summarizer import summarize_product_reviews
from src.genai.risk_explainer import ExplanationVerificationError, explain_review_evidence
from src.genai.summary_comparator import (
    DEFAULT_EXPERIMENTAL_SCORE_THRESHOLD,
    compare_product_summaries,
)
from src.utils.config import (
    PHASE3_DEMO_REPORT_PATH,
    PHASE3_VERIFICATION_REPORT_PATH,
)


def analyze_product_with_genai(
    reviews: str | dict[str, Any] | Sequence[dict[str, Any] | str],
    product_category: str = "retail_product",
    generate_explanations: bool = True,
    generate_summary: bool = True,
    compare_summaries: bool = False,
    score_threshold: float = DEFAULT_EXPERIMENTAL_SCORE_THRESHOLD,
    exclude_exact_duplicates: bool = True,
    review_analyzer: ReviewAnalyzer | None = None,
    gemini_client: GeminiClient | None = None,
    prefer_mps: bool = False,
) -> dict[str, Any]:
    """Run Phase 1/2 ML+NLP pipeline and optional Gemini explanation/summarization."""
    t_start = time.perf_counter()

    analyzer = review_analyzer or ReviewAnalyzer(prefer_mps=prefer_mps)
    phase2_output = analyzer.analyze(reviews=reviews, product_category=product_category)
    evidence_packets = phase2_output["evidence_packets"]

    warnings: list[str] = []
    if phase2_output.get("domain_shift_warning"):
        warnings.append(phase2_output["domain_shift_warning"])
    errors: list[str] = []

    explanations: list[dict[str, Any]] = []
    explanation_verifications: list[dict[str, Any]] = []
    product_summary: dict[str, Any] | None = None
    product_summary_verification: dict[str, Any] | None = None
    comparative_summary: dict[str, Any] | None = None
    comparative_summary_verification: dict[str, Any] | None = None

    genai_requested = generate_explanations or generate_summary or compare_summaries
    genai_status = "disabled"
    gemini_model_name: str | None = None
    usage_dict: dict[str, Any] = {}

    if genai_requested:
        client = gemini_client
        if client is None:
            try:
                client = GeminiClient()
            except GeminiConfigError as exc:
                genai_status = "unavailable_missing_config"
                errors.append(str(exc))
                warnings.append(
                    "GenAI unavailable; returning deterministic Phase 2 NLP analysis and Evidence Packets only."
                )
                client = None

        if client is not None:
            gemini_model_name = client.config.model
            had_partial_error = False
            auth_aborted = False

            if generate_explanations:
                for pkt in evidence_packets:
                    try:
                        exp, ver = explain_review_evidence(pkt, client=client)
                        explanations.append(exp)
                        explanation_verifications.append(ver)
                    except GeminiAuthError as exc:
                        had_partial_error = True
                        auth_aborted = True
                        errors.append(f"Explanation aborted for {pkt['review_id']}: {exc}")
                        break
                    except (
                        ExplanationVerificationError,
                        GeminiRateLimitError,
                        GeminiAPIError,
                        Exception,
                    ) as exc:
                        had_partial_error = True
                        errors.append(f"Explanation failed for {pkt['review_id']}: {exc}")

            if generate_summary and not auth_aborted:
                try:
                    product_summary, product_summary_verification = summarize_product_reviews(
                        evidence_packets=evidence_packets,
                        client=client,
                        product_category=product_category,
                    )
                except GeminiAuthError as exc:
                    had_partial_error = True
                    auth_aborted = True
                    errors.append(f"Product summary aborted: {exc}")
                except Exception as exc:
                    had_partial_error = True
                    errors.append(f"Product summary failed: {exc}")

            if compare_summaries and not auth_aborted:
                try:
                    comparative_summary, comparative_summary_verification = compare_product_summaries(
                        evidence_packets=evidence_packets,
                        client=client,
                        product_category=product_category,
                        score_threshold=score_threshold,
                        exclude_exact_duplicates=exclude_exact_duplicates,
                    )
                except Exception as exc:
                    had_partial_error = True
                    errors.append(f"Comparative summary failed: {exc}")

            usage_dict = client.usage.to_dict()
            if had_partial_error and not (explanations or product_summary or comparative_summary):
                genai_status = "failed"
            elif had_partial_error:
                genai_status = "partial_success"
            else:
                genai_status = "completed"

    total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)

    return {
        "genai_status": genai_status,
        "product_category": product_category,
        "phase2_analysis": phase2_output,
        "evidence_packets": evidence_packets,
        "explanations": explanations,
        "explanation_verifications": explanation_verifications,
        "product_summary": product_summary,
        "product_summary_verification": product_summary_verification,
        "comparative_summary": comparative_summary,
        "comparative_summary_verification": comparative_summary_verification,
        "models": {
            **phase2_output["results"][0]["models"],
            "gemini_model": gemini_model_name,
        },
        "usage": usage_dict,
        "errors": errors,
        "warnings": warnings,
        "domain_shift_warning": phase2_output.get("domain_shift_warning"),
        "total_pipeline_ms": total_ms,
    }


def run_demo(
    demo_output_path: Path = PHASE3_DEMO_REPORT_PATH,
    verification_output_path: Path = PHASE3_VERIFICATION_REPORT_PATH,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run Phase 3 CLI demonstration, automatically using NLP-only fallback if no key exists."""
    output = analyze_product_with_genai(
        reviews=SYNTHETIC_DEMO_REVIEWS,
        product_category="consumer_electronics_and_appliances",
        generate_explanations=True,
        generate_summary=True,
        compare_summaries=True,
    )

    is_live_gemini = output["genai_status"] in {"completed", "partial_success"}
    exp_vers = output["explanation_verifications"]
    rejected_count = sum(1 for v in exp_vers if not v.get("is_verified", False))
    if is_live_gemini:
        response_source = "live_gemini_api"
        live_status = "verified_live"
    elif output["genai_status"] == "unavailable_missing_config":
        response_source = "nlp_only_missing_api_key"
        live_status = "pending_valid_gemini_api_key"
    else:
        response_source = "nlp_only_api_error"
        live_status = "failed_api_error"

    verification_report = {
        "gemini_model": output["models"].get("gemini_model"),
        "response_source": response_source,
        "live_gemini_verification_status": live_status,
        "genai_status": output["genai_status"],
        "api_requests_made": output["usage"].get("requests_made", 0),
        "cache_hits": output["usage"].get("cache_hits", 0),
        "citation_validation_summary": {
            "explanations_verified": sum(1 for v in exp_vers if v.get("is_verified")),
            "explanations_rejected": rejected_count,
            "product_summary_verified": (
                output["product_summary_verification"].get("is_verified")
                if output["product_summary_verification"]
                else None
            ),
            "comparative_summary_verified": (
                output["comparative_summary_verification"].get("is_verified")
                if output["comparative_summary_verification"]
                else None
            ),
        },
        "errors": output["errors"],
        "warnings": output["warnings"],
        "execution_time_ms": output["total_pipeline_ms"],
    }

    demo_output_path.parent.mkdir(parents=True, exist_ok=True)
    demo_output_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
    verification_output_path.write_text(json.dumps(verification_report, indent=2), encoding="utf-8")
    return output, verification_report


def main() -> None:
    parser = argparse.ArgumentParser(description="ReviewTrust Phase 3 GenAI Pipeline CLI Demo.")
    parser.add_argument("--demo", action="store_true", help="Run synthetic demonstration pipeline.")
    parser.add_argument("--text", type=str, default=None, help="Single review text to analyze.")
    parser.add_argument("--rating", type=float, default=None, help="Optional rating (1-5).")
    parser.add_argument("--category", type=str, default="retail_product")
    args = parser.parse_args()

    if args.demo or args.text is None:
        _, report = run_demo()
        print(f"Saved Phase 3 demo output to {PHASE3_DEMO_REPORT_PATH}")
        print(f"Saved Phase 3 verification report to {PHASE3_VERIFICATION_REPORT_PATH}")
        print(json.dumps(report, indent=2))
    else:
        res = analyze_product_with_genai(
            [{"review_id": "CLI_001", "text": args.text, "rating": args.rating}],
            product_category=args.category,
            generate_explanations=True,
            generate_summary=False,
            compare_summaries=False,
        )
        print(
            json.dumps(
                {
                    "genai_status": res["genai_status"],
                    "evidence_packet": res["evidence_packets"][0],
                    "explanation": res["explanations"][0] if res["explanations"] else None,
                    "errors": res["errors"],
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
