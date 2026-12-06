"""Reusable inference module and CLI demo for ReviewTrust Phase 1."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
import json
from pathlib import Path
from typing import Any

import joblib

from src.data.preprocess import clean_review_text
from src.utils.config import (
    LABEL_TO_NAME,
    MODEL_ID,
    MODEL_METADATA_PATH,
    MODEL_PATH,
    MODEL_VERSION,
)

MAX_INPUT_CHARS = 20000
CALIBRATION_STATUS = "uncalibrated_logistic_regression_probability"


class ReviewTrustPredictor:
    """Thread-safe reusable wrapper around the saved TF-IDF + LogisticRegression pipeline."""

    def __init__(
        self,
        model_path: Path = MODEL_PATH,
        metadata_path: Path = MODEL_METADATA_PATH,
        max_chars: int = MAX_INPUT_CHARS,
    ) -> None:
        self.model_path = Path(model_path)
        self.metadata_path = Path(metadata_path)
        self.max_chars = max_chars

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model artifact not found at '{self.model_path}'. "
                "Run `python main.py --stage train` first."
            )

        self.pipeline = joblib.load(self.model_path)
        if self.metadata_path.exists():
            meta = json.loads(self.metadata_path.read_text(encoding="utf-8"))
            self.model_id = str(meta.get("model_id", MODEL_ID))
            self.model_version = str(meta.get("model_version", MODEL_VERSION))
        else:
            self.model_id = MODEL_ID
            self.model_version = MODEL_VERSION

    def _validate_and_prepare(self, reviews: str | Sequence[str]) -> tuple[list[str], list[bool], bool]:
        """Validate review inputs, clean whitespace/HTML, and truncate oversized text."""
        if isinstance(reviews, str):
            is_single = True
            raw_items: list[Any] = [reviews]
        elif isinstance(reviews, Sequence) and not isinstance(reviews, (bytes, bytearray)):
            is_single = False
            raw_items = list(reviews)
            if not raw_items:
                raise ValueError("Input review list cannot be empty.")
        else:
            raise TypeError(
                f"Expected a review string or sequence of strings, got {type(reviews).__name__}."
            )

        cleaned_items: list[str] = []
        truncation_flags: list[bool] = []
        for idx, item in enumerate(raw_items):
            if not isinstance(item, str):
                raise TypeError(
                    f"Review at index {idx} must be a string, got {type(item).__name__}."
                )
            cleaned = clean_review_text(item)
            if not cleaned:
                raise ValueError(f"Review at index {idx} is empty or contains only whitespace/markup.")

            was_truncated = len(cleaned) > self.max_chars
            if was_truncated:
                cleaned = cleaned[: self.max_chars]

            cleaned_items.append(cleaned)
            truncation_flags.append(was_truncated)

        return cleaned_items, truncation_flags, is_single

    def predict(self, reviews: str | Sequence[str]) -> dict[str, Any] | list[dict[str, Any]]:
        """Predict deceptive vs truthful class and uncalibrated score for one or more reviews."""
        cleaned_items, truncation_flags, is_single = self._validate_and_prepare(reviews)

        pred_labels = self.pipeline.predict(cleaned_items)
        pred_probs = self.pipeline.predict_proba(cleaned_items)

        outputs: list[dict[str, Any]] = []
        for idx in range(len(cleaned_items)):
            label_int = int(pred_labels[idx])
            prob_truthful = float(pred_probs[idx][0])
            prob_deceptive = float(pred_probs[idx][1])
            outputs.append(
                {
                    "predicted_label": label_int,
                    "predicted_class": LABEL_TO_NAME[label_int],
                    "uncalibrated_deceptive_probability": round(prob_deceptive, 4),
                    "uncalibrated_truthful_probability": round(prob_truthful, 4),
                    "calibration_status": CALIBRATION_STATUS,
                    "model_id": self.model_id,
                    "model_version": self.model_version,
                    "was_truncated": truncation_flags[idx],
                }
            )

        return outputs[0] if is_single else outputs


def predict_reviews(
    reviews: str | Sequence[str],
    model_path: Path = MODEL_PATH,
    metadata_path: Path = MODEL_METADATA_PATH,
    max_chars: int = MAX_INPUT_CHARS,
) -> dict[str, Any] | list[dict[str, Any]]:
    """Convenience wrapper to load the predictor and score one or multiple reviews."""
    predictor = ReviewTrustPredictor(
        model_path=model_path,
        metadata_path=metadata_path,
        max_chars=max_chars,
    )
    return predictor.predict(reviews)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run ReviewTrust Phase 1 baseline prediction on review text(s)."
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--text", type=str, help="Single review text to classify.")
    group.add_argument("--texts", nargs="+", help="Multiple review texts to classify in a batch.")
    parser.add_argument("--model", type=Path, default=MODEL_PATH, help="Path to saved Joblib pipeline.")
    args = parser.parse_args()

    payload = args.text if args.text is not None else args.texts
    result = predict_reviews(payload, model_path=args.model)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
