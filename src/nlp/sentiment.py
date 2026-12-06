"""Transformer-based sentiment analysis for ReviewTrust Phase 2."""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
import time
from typing import Any

from src.data.preprocess import clean_review_text
from src.utils.config import SENTIMENT_FALLBACK_MODEL_NAME, SENTIMENT_MODEL_NAME

VALID_SENTIMENTS = {"negative", "neutral", "positive"}


def _resolve_device(prefer_mps: bool = False) -> str:
    """Select CPU by default on macOS, or MPS only if explicitly requested and available."""
    try:
        import torch
    except ImportError:
        return "cpu"

    if prefer_mps and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _normalize_label(raw_label: str) -> str:
    """Map model label strings into {'negative', 'neutral', 'positive'}."""
    lbl = raw_label.strip().lower()
    if lbl in VALID_SENTIMENTS:
        return lbl
    if "neg" in lbl or lbl == "label_0":
        return "negative"
    if "neu" in lbl or lbl == "label_1":
        return "neutral"
    if "pos" in lbl or lbl == "label_2":
        return "positive"
    return lbl


@lru_cache(maxsize=4)
def _load_sentiment_backend(model_name: str, device: str) -> tuple[Any, Any, int, str]:
    """Download/load and cache tokenizer and sequence classification model."""
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Missing Phase 2 dependencies (`torch`, `transformers`). "
            "Install them with `pip install -r requirements.txt`."
        ) from exc

    candidates = [model_name]
    if model_name != SENTIMENT_FALLBACK_MODEL_NAME:
        candidates.append(SENTIMENT_FALLBACK_MODEL_NAME)

    last_error: Exception | None = None
    for candidate in candidates:
        for local_only in (True, False):
            try:
                tokenizer = AutoTokenizer.from_pretrained(candidate, local_files_only=local_only)
                model = AutoModelForSequenceClassification.from_pretrained(
                    candidate, local_files_only=local_only
                )
                model.to(torch.device(device))
                model.eval()
                model_max_len = getattr(tokenizer, "model_max_length", 512)
                if not isinstance(model_max_len, int) or model_max_len > 4096 or model_max_len <= 0:
                    model_max_len = 512
                return tokenizer, model, min(model_max_len, 512), candidate
            except Exception as exc:  # pragma: no cover - network/model fallback path
                last_error = exc

    raise RuntimeError(f"Failed to load sentiment model '{model_name}': {last_error}")


class SentimentAnalyzer:
    """Cached transformer sentiment classifier supporting single and batch inputs."""

    def __init__(
        self,
        model_name: str = SENTIMENT_MODEL_NAME,
        prefer_mps: bool = False,
        batch_size: int = 16,
    ) -> None:
        self.requested_model_name = model_name
        self.device = _resolve_device(prefer_mps=prefer_mps)
        self.batch_size = max(1, int(batch_size))
        self.last_load_time_ms: float = 0.0
        self._tokenizer: Any = None
        self._model: Any = None
        self._max_length: int = 512
        self.model_name: str = model_name

    def _ensure_loaded(self) -> None:
        if self._model is not None and self._tokenizer is not None:
            return
        start = time.perf_counter()
        tokenizer, model, max_len, loaded_name = _load_sentiment_backend(
            self.requested_model_name, self.device
        )
        self._tokenizer = tokenizer
        self._model = model
        self._max_length = max_len
        self.model_name = loaded_name
        self.last_load_time_ms = round((time.perf_counter() - start) * 1000.0, 2)

    def _prepare_texts(self, reviews: str | Sequence[str]) -> tuple[list[str], bool]:
        if isinstance(reviews, str):
            is_single = True
            items: list[Any] = [reviews]
        elif isinstance(reviews, Sequence) and not isinstance(reviews, (bytes, bytearray)):
            is_single = False
            items = list(reviews)
            if not items:
                raise ValueError("Input review list cannot be empty.")
        else:
            raise TypeError(
                f"Expected a review string or sequence of strings, got {type(reviews).__name__}."
            )

        cleaned_list: list[str] = []
        for idx, item in enumerate(items):
            if not isinstance(item, str):
                raise TypeError(f"Review at index {idx} must be a string, got {type(item).__name__}.")
            cleaned = clean_review_text(item)
            if not cleaned:
                raise ValueError(f"Review at index {idx} is empty or whitespace-only.")
            cleaned_list.append(cleaned)
        return cleaned_list, is_single

    def predict(self, reviews: str | Sequence[str]) -> dict[str, Any] | list[dict[str, Any]]:
        """Predict sentiment label ('positive'|'neutral'|'negative') and confidence."""
        import torch

        cleaned_list, is_single = self._prepare_texts(reviews)
        self._ensure_loaded()

        id2label = getattr(self._model.config, "id2label", {0: "negative", 1: "neutral", 2: "positive"})
        results: list[dict[str, Any]] = []

        for start_idx in range(0, len(cleaned_list), self.batch_size):
            batch_texts = cleaned_list[start_idx : start_idx + self.batch_size]
            encoded = self._tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=self._max_length,
                return_tensors="pt",
            )
            encoded_on_device = {k: v.to(torch.device(self.device)) for k, v in encoded.items()}

            # Detect truncation by inspecting unpadded token counts
            untruncated_lengths = [
                len(self._tokenizer.encode(t, truncation=False, add_special_tokens=True))
                for t in batch_texts
            ]

            with torch.no_grad():
                logits = self._model(**encoded_on_device).logits
                probs = torch.softmax(logits, dim=-1).cpu().tolist()

            for idx, prob_row in enumerate(probs):
                score_map: dict[str, float] = {}
                for class_idx, prob_val in enumerate(prob_row):
                    raw_lbl = id2label.get(class_idx, str(class_idx))
                    norm_lbl = _normalize_label(str(raw_lbl))
                    score_map[norm_lbl] = round(float(prob_val), 4)

                # Ensure all three canonical keys exist even for 2-class fallback models
                for canon in ("negative", "neutral", "positive"):
                    score_map.setdefault(canon, 0.0)

                best_label = max(score_map, key=lambda k: score_map[k])
                results.append(
                    {
                        "sentiment": best_label,
                        "confidence": round(float(score_map[best_label]), 4),
                        "scores": score_map,
                        "model": self.model_name,
                        "device": self.device,
                        "was_truncated": untruncated_lengths[idx] > self._max_length,
                    }
                )

        return results[0] if is_single else results


def analyze_sentiment(
    reviews: str | Sequence[str],
    model_name: str = SENTIMENT_MODEL_NAME,
    prefer_mps: bool = False,
) -> dict[str, Any] | list[dict[str, Any]]:
    """Convenience helper for transformer sentiment analysis."""
    analyzer = SentimentAnalyzer(model_name=model_name, prefer_mps=prefer_mps)
    return analyzer.predict(reviews)
