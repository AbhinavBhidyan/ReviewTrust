"""Unit tests for semantic similarity, symmetry, duplicates, and self-exclusion."""

import numpy as np
import pytest

from src.nlp.semantic_similarity import SemanticSimilarityAnalyzer, categorize_similarity


class _FakeEncoder:
    """Deterministic bag-of-keywords normalized embedding generator for unit tests."""

    def encode(
        self,
        texts,
        batch_size=32,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    ):
        vecs = []
        for t in texts:
            tl = t.lower()
            v = np.array(
                [
                    1.0 if ("great" in tl or "excellent" in tl or "wonderful" in tl) else 0.0,
                    1.0 if ("battery" in tl or "headphones" in tl) else 0.0,
                    1.0 if ("terrible" in tl or "broken" in tl) else 0.0,
                    0.2,
                ],
                dtype=np.float32,
            )
            norm = np.linalg.norm(v)
            vecs.append(v / norm if norm > 0 else v)
        return np.vstack(vecs)


def test_similarity_categories() -> None:
    assert categorize_similarity(0.97) == "very_high"
    assert categorize_similarity(0.88) == "high"
    assert categorize_similarity(0.75) == "moderate"
    assert categorize_similarity(0.45) == "lower"


def test_similarity_symmetry_duplicates_and_self_exclusion(monkeypatch) -> None:
    monkeypatch.setattr(
        "src.nlp.semantic_similarity._load_sentence_transformer",
        lambda model_name, device: _FakeEncoder(),
    )
    analyzer = SemanticSimilarityAnalyzer(model_name="mock-minilm")
    reviews = [
        {"review_id": "R1", "text": "Excellent product, great quality!"},
        {"review_id": "R2", "text": "Excellent product, great quality!"},
        {"review_id": "R3", "text": "Wonderful product with great quality."},
        {"review_id": "R4", "text": "Terrible broken product."},
    ]
    report = analyzer.analyze_batch(reviews, min_similarity=0.70)

    # Self-comparison must be excluded
    for pair in report["pairs"]:
        assert pair["review_id_a"] != pair["review_id_b"]
    for rid, matches in report["per_review_matches"].items():
        assert all(m["review_id"] != rid for m in matches)

    # Exact duplicate R1 <-> R2 detected with similarity 1.0
    assert len(report["exact_duplicates"]) == 1
    dupe = report["exact_duplicates"][0]
    assert {dupe["review_id_a"], dupe["review_id_b"]} == {"R1", "R2"}
    assert dupe["similarity"] == 1.0

    # Symmetry in per-review match list
    r1_to_r3 = [m for m in report["per_review_matches"]["R1"] if m["review_id"] == "R3"][0]
    r3_to_r1 = [m for m in report["per_review_matches"]["R3"] if m["review_id"] == "R1"][0]
    assert r1_to_r3["similarity"] == r3_to_r1["similarity"]
    assert r1_to_r3["is_potential_paraphrase"] is True


def test_similarity_handles_single_and_empty_inputs(monkeypatch) -> None:
    monkeypatch.setattr(
        "src.nlp.semantic_similarity._load_sentence_transformer",
        lambda model_name, device: _FakeEncoder(),
    )
    analyzer = SemanticSimilarityAnalyzer()
    single = analyzer.analyze_batch(["Single review text."])
    assert single["pairs"] == []
    assert single["exact_duplicates"] == []

    with pytest.raises(ValueError):
        analyzer.analyze_batch([])
    with pytest.raises(ValueError):
        analyzer.analyze_batch(["Valid text", "   "])
