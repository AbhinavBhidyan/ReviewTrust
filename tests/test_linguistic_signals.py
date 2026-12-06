"""Unit tests for modular linguistic risk and specificity indicators."""

import pytest

from src.nlp.linguistic_signals import extract_linguistic_signals


def test_linguistic_signals_no_double_counting_and_enthusiasm_distinction() -> None:
    text = "Amazing product! Best product ever! Must buy!"
    res = extract_linguistic_signals(text)
    promo_signals = [s for s in res["signals"] if s["type"] == "promotional_language"]
    assert len(promo_signals) == 1
    assert promo_signals[0]["source"] == "linguistic_rules"
    assert res["metrics"]["promotional_phrase_count"] == 3


def test_linguistic_signals_detects_punctuation_short_repeat_and_details() -> None:
    short_shout = "AMAZING PRODUCT!! GREAT QUALITY!!"
    res_short = extract_linguistic_signals(short_shout)
    types_short = {s["type"] for s in res_short["signals"]}
    assert "excessive_punctuation" in types_short
    assert "short_generic_review" in types_short
    assert "excessive_capitalization" in types_short

    detailed = "Battery lasts 9 hours and the hinge hinge worked fine for 3 weeks."
    res_det = extract_linguistic_signals(detailed)
    types_det = {s["type"] for s in res_det["signals"]}
    assert "repeated_words" in types_det
    assert "product_specific_details" in types_det


def test_linguistic_signals_rejects_empty_input() -> None:
    with pytest.raises(ValueError):
        extract_linguistic_signals("   ")
    with pytest.raises(TypeError):
        extract_linguistic_signals(None)  # type: ignore[arg-type]
