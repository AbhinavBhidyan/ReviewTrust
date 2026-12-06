"""Sentence Transformer semantic similarity & paraphrase detection for ReviewTrust Phase 2."""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
import time
from typing import Any

import numpy as np

from src.data.preprocess import clean_review_text, normalized_dedup_key
from src.utils.config import EMBEDDING_MODEL_NAME

SIMILARITY_BAND_DISCLAIMER = (
    "Provisional display bands only; not validated fraud-detection thresholds. "
    "High semantic similarity does not prove coordinated fraud."
)


def categorize_similarity(score: float) -> str:
    """Categorize cosine similarity into provisional display bands."""
    if score >= 0.95:
        return "very_high"
    if score >= 0.85:
        return "high"
    if score >= 0.70:
        return "moderate"
    return "lower"


def _excerpt(text: str, max_chars: int = 160) -> str:
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3].rstrip() + "..."


def _resolve_device(prefer_mps: bool = False) -> str:
    try:
        import torch
    except ImportError:
        return "cpu"
    if prefer_mps and hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@lru_cache(maxsize=2)
def _load_sentence_transformer(model_name: str, device: str) -> Any:
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            "Missing Phase 2 dependency `sentence-transformers`. "
            "Install it with `pip install -r requirements.txt`."
        ) from exc

    try:
        return SentenceTransformer(model_name, device=device, local_files_only=True)
    except Exception:
        return SentenceTransformer(model_name, device=device)


class SemanticSimilarityAnalyzer:
    """Cached Sentence Transformer encoder and chunked pairwise similarity analyzer."""

    def __init__(
        self,
        model_name: str = EMBEDDING_MODEL_NAME,
        prefer_mps: bool = False,
        batch_size: int = 32,
        chunk_size: int = 256,
    ) -> None:
        self.model_name = model_name
        self.device = _resolve_device(prefer_mps=prefer_mps)
        self.batch_size = max(1, int(batch_size))
        self.chunk_size = max(16, int(chunk_size))
        self.last_load_time_ms: float = 0.0
        self._model: Any = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        start = time.perf_counter()
        self._model = _load_sentence_transformer(self.model_name, self.device)
        self.last_load_time_ms = round((time.perf_counter() - start) * 1000.0, 2)

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Encode cleaned strings into L2-normalized float32 embeddings."""
        if not texts:
            raise ValueError("Cannot encode an empty sequence of texts.")
        cleaned = [clean_review_text(t) for t in texts]
        if any(not c for c in cleaned):
            raise ValueError("All texts passed for encoding must be non-empty.")

        self._ensure_loaded()
        embeddings = self._model.encode(
            cleaned,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(embeddings, dtype=np.float32)

    def analyze_batch(
        self,
        reviews: Sequence[dict[str, Any] | str],
        min_similarity: float = 0.70,
    ) -> dict[str, Any]:
        """Compute chunked pairwise similarity, exact duplicates, and potential paraphrases.

        Never compares a review against itself and never retains embeddings in output.
        """
        if not isinstance(reviews, Sequence) or isinstance(reviews, (str, bytes, bytearray)):
            raise TypeError("`reviews` must be a sequence of review dicts or strings.")
        if len(reviews) == 0:
            raise ValueError("Input review sequence cannot be empty.")

        normalized_items: list[dict[str, str]] = []
        for idx, item in enumerate(reviews):
            if isinstance(item, str):
                rid = f"R{idx + 1:03d}"
                raw_text = item
            elif isinstance(item, dict):
                rid = str(item.get("review_id") or f"R{idx + 1:03d}")
                raw_text = str(item.get("text", ""))
            else:
                raise TypeError(f"Review item at index {idx} must be str or dict.")

            cleaned = clean_review_text(raw_text)
            if not cleaned:
                raise ValueError(f"Review '{rid}' is empty or whitespace-only.")

            normalized_items.append(
                {
                    "review_id": rid,
                    "cleaned_text": cleaned,
                    "dedup_key": normalized_dedup_key(cleaned),
                }
            )

        n = len(normalized_items)
        per_review_matches: dict[str, list[dict[str, Any]]] = {
            item["review_id"]: [] for item in normalized_items
        }

        if n < 2:
            return {
                "model": self.model_name,
                "device": self.device,
                "total_reviews": n,
                "min_similarity_threshold": min_similarity,
                "disclaimer": SIMILARITY_BAND_DISCLAIMER,
                "pairs": [],
                "exact_duplicates": [],
                "potential_paraphrases": [],
                "per_review_matches": per_review_matches,
            }

        texts = [item["cleaned_text"] for item in normalized_items]
        embeddings = self.encode(texts)

        pairs: list[dict[str, Any]] = []
        exact_duplicates: list[dict[str, Any]] = []
        potential_paraphrases: list[dict[str, Any]] = []

        # Chunked matrix multiplication avoids storing an O(N^2) dense matrix for large inputs
        for i_start in range(0, n, self.chunk_size):
            i_end = min(i_start + self.chunk_size, n)
            block_a = embeddings[i_start:i_end]
            for j_start in range(i_start, n, self.chunk_size):
                j_end = min(j_start + self.chunk_size, n)
                block_b = embeddings[j_start:j_end]
                sim_block = np.matmul(block_a, block_b.T)

                for local_i in range(i_end - i_start):
                    global_i = i_start + local_i
                    local_j_start = (local_i + 1) if i_start == j_start else 0
                    for local_j in range(local_j_start, j_end - j_start):
                        global_j = j_start + local_j
                        score = float(np.clip(sim_block[local_i, local_j], 0.0, 1.0))

                        item_a = normalized_items[global_i]
                        item_b = normalized_items[global_j]
                        is_exact = (
                            item_a["cleaned_text"] == item_b["cleaned_text"]
                            or item_a["dedup_key"] == item_b["dedup_key"]
                        )
                        if is_exact:
                            score = max(score, 1.0) if item_a["cleaned_text"] == item_b["cleaned_text"] else score

                        if score < min_similarity and not is_exact:
                            continue

                        rounded_score = round(score, 4)
                        category = categorize_similarity(rounded_score)
                        is_paraphrase = (not is_exact) and (rounded_score >= 0.85)

                        pair_record = {
                            "review_id_a": item_a["review_id"],
                            "review_id_b": item_b["review_id"],
                            "similarity": rounded_score,
                            "similarity_percent": round(rounded_score * 100.0, 2),
                            "category": category,
                            "is_exact_duplicate": is_exact,
                            "is_potential_paraphrase": is_paraphrase,
                            "snippet_a": _excerpt(item_a["cleaned_text"]),
                            "snippet_b": _excerpt(item_b["cleaned_text"]),
                        }
                        pairs.append(pair_record)
                        if is_exact:
                            exact_duplicates.append(pair_record)
                        elif is_paraphrase:
                            potential_paraphrases.append(pair_record)

                        per_review_matches[item_a["review_id"]].append(
                            {
                                "review_id": item_b["review_id"],
                                "similarity": rounded_score,
                                "similarity_percent": round(rounded_score * 100.0, 2),
                                "category": category,
                                "is_exact_duplicate": is_exact,
                                "is_potential_paraphrase": is_paraphrase,
                                "matching_snippet": _excerpt(item_b["cleaned_text"]),
                            }
                        )
                        per_review_matches[item_b["review_id"]].append(
                            {
                                "review_id": item_a["review_id"],
                                "similarity": rounded_score,
                                "similarity_percent": round(rounded_score * 100.0, 2),
                                "category": category,
                                "is_exact_duplicate": is_exact,
                                "is_potential_paraphrase": is_paraphrase,
                                "matching_snippet": _excerpt(item_a["cleaned_text"]),
                            }
                        )

        pairs.sort(key=lambda x: x["similarity"], reverse=True)
        for rid in per_review_matches:
            per_review_matches[rid].sort(key=lambda x: x["similarity"], reverse=True)

        return {
            "model": self.model_name,
            "device": self.device,
            "total_reviews": n,
            "min_similarity_threshold": min_similarity,
            "disclaimer": SIMILARITY_BAND_DISCLAIMER,
            "pairs": pairs,
            "exact_duplicates": exact_duplicates,
            "potential_paraphrases": potential_paraphrases,
            "per_review_matches": per_review_matches,
        }
