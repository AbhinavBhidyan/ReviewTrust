"""Unit and integration tests for transformer sentiment analysis."""

import pytest
import torch

from src.nlp.sentiment import SentimentAnalyzer, _normalize_label


class _FakeTokenizer:
    model_max_length = 16

    def __call__(self, texts, padding=True, truncation=True, max_length=16, return_tensors="pt"):
        n = len(texts)
        return {"input_ids": torch.ones((n, 4), dtype=torch.long)}

    def encode(self, text, truncation=False, add_special_tokens=True):
        # Simulate token count roughly proportional to words
        return [1] * (len(text.split()) + 2)


class _FakeModelOutput:
    def __init__(self, logits: torch.Tensor) -> None:
        self.logits = logits


class _FakeModel:
    class _Cfg:
        id2label = {0: "negative", 1: "neutral", 2: "positive"}

    config = _Cfg()

    def __call__(self, input_ids):
        rows = []
        for idx in range(input_ids.shape[0]):
            if idx % 2 == 0:
                rows.append([3.0, 0.2, -1.0])  # negative
            else:
                rows.append([-1.0, 0.2, 3.0])  # positive
        return _FakeModelOutput(torch.tensor(rows, dtype=torch.float32))


def test_normalize_label_variants() -> None:
    assert _normalize_label("LABEL_0") == "negative"
    assert _normalize_label("LABEL_1") == "neutral"
    assert _normalize_label("LABEL_2") == "positive"
    assert _normalize_label("Positive") == "positive"


def test_sentiment_output_structure_confidence_and_truncation(monkeypatch) -> None:
    monkeypatch.setattr(
        "src.nlp.sentiment._load_sentiment_backend",
        lambda model_name, device: (_FakeTokenizer(), _FakeModel(), 16, model_name),
    )
    analyzer = SentimentAnalyzer(model_name="mock-sentiment")
    long_positive = "great " * 25
    results = analyzer.predict(["Terrible broken item.", long_positive])

    assert isinstance(results, list) and len(results) == 2
    assert results[0]["sentiment"] == "negative"
    assert results[1]["sentiment"] == "positive"
    assert results[0]["was_truncated"] is False
    assert results[1]["was_truncated"] is True
    for res in results:
        assert set(res["scores"].keys()) == {"negative", "neutral", "positive"}
        assert 0.0 <= res["confidence"] <= 1.0
        assert res["model"] == "mock-sentiment"


def test_sentiment_rejects_empty_and_invalid_inputs() -> None:
    analyzer = SentimentAnalyzer()
    with pytest.raises(ValueError):
        analyzer.predict("")
    with pytest.raises(ValueError):
        analyzer.predict("   ")
    with pytest.raises(ValueError):
        analyzer.predict([])
    with pytest.raises(TypeError):
        analyzer.predict(123)  # type: ignore[arg-type]
