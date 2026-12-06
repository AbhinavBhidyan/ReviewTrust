"""Unified Phase 2 Review Analysis Engine and CLI Demonstration."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
from pathlib import Path
import time
from typing import Any

from src.analysis.evidence_builder import build_evidence_packet
from src.data.preprocess import clean_review_text
from src.models.predict import ReviewTrustPredictor
from src.nlp.linguistic_signals import extract_linguistic_signals
from src.nlp.rating_consistency import check_rating_consistency, validate_rating
from src.nlp.semantic_similarity import SemanticSimilarityAnalyzer
from src.nlp.sentiment import SentimentAnalyzer
from src.utils.config import (
    DOMAIN_SHIFT_WARNING,
    EMBEDDING_MODEL_NAME,
    MODEL_METADATA_PATH,
    MODEL_PATH,
    PHASE2_DEMO_REPORT_PATH,
    PHASE2_SIMILARITY_REPORT_PATH,
    SENTIMENT_MODEL_NAME,
)

CALIBRATION_LIMITATION = (
    "Phase 1 classifier probability is uncalibrated and should not be treated as verified trustworthiness."
)
NO_BEHAVIORAL_METADATA_LIMITATION = (
    "Reviewer IDs, timestamps, and purchase history are absent; analysis reflects text and optional rating only."
)


class ReviewAnalyzer:
    """Unified analyzer combining Phase 1 ML risk, transformer sentiment, similarity, and rules."""

    def __init__(
        self,
        fraud_predictor: ReviewTrustPredictor | None = None,
        sentiment_analyzer: SentimentAnalyzer | None = None,
        similarity_analyzer: SemanticSimilarityAnalyzer | None = None,
        model_path: Path = MODEL_PATH,
        metadata_path: Path = MODEL_METADATA_PATH,
        sentiment_model_name: str = SENTIMENT_MODEL_NAME,
        embedding_model_name: str = EMBEDDING_MODEL_NAME,
        prefer_mps: bool = False,
    ) -> None:
        self.fraud_predictor = fraud_predictor or ReviewTrustPredictor(
            model_path=model_path,
            metadata_path=metadata_path,
        )
        self.sentiment_analyzer = sentiment_analyzer or SentimentAnalyzer(
            model_name=sentiment_model_name,
            prefer_mps=prefer_mps,
        )
        self.similarity_analyzer = similarity_analyzer or SemanticSimilarityAnalyzer(
            model_name=embedding_model_name,
            prefer_mps=prefer_mps,
        )

    def _normalize_inputs(
        self,
        reviews: str | dict[str, Any] | Sequence[dict[str, Any] | str],
    ) -> tuple[list[dict[str, Any]], bool]:
        if isinstance(reviews, (str, dict)):
            is_single = True
            raw_list: list[Any] = [reviews]
        elif isinstance(reviews, Sequence) and not isinstance(reviews, (bytes, bytearray)):
            is_single = False
            raw_list = list(reviews)
            if not raw_list:
                raise ValueError("Input review list cannot be empty.")
        else:
            raise TypeError(
                f"Expected str, dict, or sequence of review items, got {type(reviews).__name__}."
            )

        normalized: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        for idx, item in enumerate(raw_list):
            if isinstance(item, str):
                rid = f"R{idx + 1:03d}"
                raw_text = item
                rating = None
            elif isinstance(item, dict):
                if "text" not in item:
                    raise ValueError(f"Review dict at index {idx} is missing required 'text' field.")
                rid = str(item.get("review_id") or f"R{idx + 1:03d}").strip()
                if not rid:
                    raise ValueError(f"Review at index {idx} has an empty review_id.")
                raw_text = item["text"]
                rating = validate_rating(item.get("rating"))
            else:
                raise TypeError(
                    f"Review item at index {idx} must be str or dict, got {type(item).__name__}."
                )

            if rid in seen_ids:
                raise ValueError(f"Duplicate review_id '{rid}' detected in input batch.")
            seen_ids.add(rid)

            if not isinstance(raw_text, str):
                raise TypeError(f"Review text for '{rid}' must be a string.")
            cleaned = clean_review_text(raw_text)
            if not cleaned:
                raise ValueError(f"Review '{rid}' is empty or whitespace-only.")

            normalized.append({"review_id": rid, "text": cleaned, "rating": rating})

        return normalized, is_single

    def analyze(
        self,
        reviews: str | dict[str, Any] | Sequence[dict[str, Any] | str],
        product_category: str = "retail_product",
        min_similarity: float = 0.70,
    ) -> dict[str, Any]:
        """Run all Phase 1 + Phase 2 analyzers and return detailed results + evidence packets."""
        t0 = time.perf_counter()
        items, is_single = self._normalize_inputs(reviews)
        texts = [item["text"] for item in items]

        # 1. Phase 1 TF-IDF + LogisticRegression inference
        t_p1 = time.perf_counter()
        fraud_outputs = self.fraud_predictor.predict(texts)
        if isinstance(fraud_outputs, dict):
            fraud_outputs = [fraud_outputs]
        p1_ms = round((time.perf_counter() - t_p1) * 1000.0, 2)

        # 2. Phase 2 Transformer Sentiment Analysis
        t_sent = time.perf_counter()
        sentiment_outputs = self.sentiment_analyzer.predict(texts)
        if isinstance(sentiment_outputs, dict):
            sentiment_outputs = [sentiment_outputs]
        sent_ms = round((time.perf_counter() - t_sent) * 1000.0, 2)

        # 3. Phase 2 Semantic Similarity Analysis across batch
        t_sim = time.perf_counter()
        similarity_report = self.similarity_analyzer.analyze_batch(items, min_similarity=min_similarity)
        sim_ms = round((time.perf_counter() - t_sim) * 1000.0, 2)

        is_hotel_domain = product_category.strip().lower() in {"hotel", "hotels", "hospitality"}

        results: list[dict[str, Any]] = []
        evidence_packets: list[dict[str, Any]] = []

        for idx, item in enumerate(items):
            rid = item["review_id"]
            fraud_out = fraud_outputs[idx]
            sent_out = sentiment_outputs[idx]
            ling_out = extract_linguistic_signals(item["text"])
            rating_out = check_rating_consistency(
                rating=item["rating"],
                sentiment=sent_out["sentiment"],
                sentiment_confidence=sent_out["confidence"],
            )
            sim_matches = similarity_report["per_review_matches"].get(rid, [])

            warnings: list[str] = []
            if not is_hotel_domain:
                warnings.append(DOMAIN_SHIFT_WARNING)
            warnings.append(CALIBRATION_LIMITATION)
            warnings.append(NO_BEHAVIORAL_METADATA_LIMITATION)

            models_used = {
                "fraud_classifier": fraud_out["model_id"],
                "fraud_classifier_version": fraud_out["model_version"],
                "sentiment_model": sent_out["model"],
                "embedding_model": similarity_report["model"],
            }

            evidence_refs = [
                f"phase1_classifier:{fraud_out['model_id']}",
                f"sentiment:{sent_out['model']}",
                f"linguistic_rules:{len(ling_out['signals'])}_signals",
            ]
            if sim_matches:
                evidence_refs.append(
                    f"semantic_similarity:{','.join(m['review_id'] for m in sim_matches)}"
                )
            if item["rating"] is not None:
                evidence_refs.append(f"rating_consistency:{rating_out['status']}")

            record = {
                "review_id": rid,
                "text": item["text"],
                "rating": item["rating"],
                "product_category": product_category,
                "fraud_risk": fraud_out,
                "sentiment": sent_out,
                "linguistic_analysis": ling_out,
                "rating_consistency": rating_out,
                "similar_reviews": sim_matches,
                "evidence_references": evidence_refs,
                "models": models_used,
                "warnings": warnings,
            }
            packet = build_evidence_packet(record)
            results.append(record)
            evidence_packets.append(packet)

        total_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return {
            "is_single_input": is_single,
            "product_category": product_category,
            "total_reviews": len(results),
            "domain_shift_warning": None if is_hotel_domain else DOMAIN_SHIFT_WARNING,
            "timings_ms": {
                "phase1_classifier_ms": p1_ms,
                "sentiment_inference_ms": sent_ms,
                "semantic_similarity_ms": sim_ms,
                "total_analysis_ms": total_ms,
                "sentiment_model_load_ms": getattr(self.sentiment_analyzer, "last_load_time_ms", 0.0),
                "embedding_model_load_ms": getattr(self.similarity_analyzer, "last_load_time_ms", 0.0),
            },
            "results": results,
            "evidence_packets": evidence_packets,
            "similarity_report": similarity_report,
        }


def analyze_reviews(
    reviews: str | dict[str, Any] | Sequence[dict[str, Any] | str],
    product_category: str = "retail_product",
    min_similarity: float = 0.70,
    prefer_mps: bool = False,
) -> dict[str, Any]:
    """Public Phase 2 entry point combining Phase 1 ML, sentiment, similarity, and evidence packets."""
    analyzer = ReviewAnalyzer(prefer_mps=prefer_mps)
    return analyzer.analyze(
        reviews=reviews,
        product_category=product_category,
        min_similarity=min_similarity,
    )


SYNTHETIC_DEMO_REVIEWS: list[dict[str, Any]] = [
    {
        "review_id": "DEMO_001",
        "rating": 4,
        "text": (
            "The wireless headphones have reliable 9 hours of battery life on a commute and "
            "clear call audio, though the plastic hinge feels slightly stiff out of the box."
        ),
    },
    {
        "review_id": "DEMO_002",
        "rating": 5,
        "text": "Amazing product!!! Best product ever!!! Must buy!!! Highly recommended!!!",
    },
    {
        "review_id": "DEMO_003",
        "rating": 5,
        "text": "Excellent product, amazing quality, must buy, highly recommended!",
    },
    {
        "review_id": "DEMO_004",
        "rating": 5,
        "text": "Excellent product, amazing quality, must buy, highly recommended!",
    },
    {
        "review_id": "DEMO_005",
        "rating": 5,
        "text": (
            "Superb product, wonderful quality, definitely buy it, strongly recommended!"
        ),
    },
    {
        "review_id": "DEMO_006",
        "rating": 1,
        "text": (
            "Delivery arrived two days early and the espresso maker brews smooth, rich shots "
            "every morning. Very happy with the stainless steel build!"
        ),
    },
    {
        "review_id": "DEMO_007",
        "rating": 5,
        "text": (
            "The blender motor overheated and smelled like burning plastic on the second day. "
            "Customer refund support never replied after two weeks."
        ),
    },
]


def run_demo(
    output_path: Path = PHASE2_DEMO_REPORT_PATH,
    similarity_report_path: Path = PHASE2_SIMILARITY_REPORT_PATH,
    product_category: str = "consumer_electronics_and_appliances",
) -> dict[str, Any]:
    """Run Phase 2 demo on synthetic illustrative product reviews and save reports."""
    output = analyze_reviews(SYNTHETIC_DEMO_REVIEWS, product_category=product_category)
    payload = {
        "note": (
            "Synthetic demonstration reviews for functional verification only; "
            "not evidence of real-world fraud-detection accuracy."
        ),
        **output,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    similarity_report_path.write_text(
        json.dumps(output["similarity_report"], indent=2), encoding="utf-8"
    )
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="ReviewTrust Phase 2 Unified Analysis CLI Demo.")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run demonstration on synthetic product reviews and save JSON reports.",
    )
    parser.add_argument("--text", type=str, default=None, help="Single review text to analyze.")
    parser.add_argument("--rating", type=float, default=None, help="Optional star rating (1-5).")
    parser.add_argument(
        "--category",
        type=str,
        default="retail_product",
        help="Product category label (triggers hotel-to-product domain-shift warning).",
    )
    args = parser.parse_args()

    if args.demo or args.text is None:
        demo_out = run_demo()
        print(f"Saved Phase 2 demo report to {PHASE2_DEMO_REPORT_PATH}")
        print(f"Saved Semantic Similarity report to {PHASE2_SIMILARITY_REPORT_PATH}")
        print(f"Timings (ms): {json.dumps(demo_out['timings_ms'])}")
        print("\nEvidence Packets Summary:")
        print(json.dumps(demo_out["evidence_packets"], indent=2))
    else:
        item = {"review_id": "CLI_001", "text": args.text, "rating": args.rating}
        res = analyze_reviews([item], product_category=args.category)
        print(json.dumps(res["evidence_packets"][0], indent=2))


if __name__ == "__main__":
    main()
