"""Unit tests for text preprocessing, label normalization, and duplicate detection."""

import pandas as pd
import pytest

from src.data.preprocess import (
    clean_review_text,
    normalize_label,
    normalized_dedup_key,
    preprocess_dataframe,
)


def test_clean_review_text_preserves_punctuation_and_removes_html() -> None:
    raw = "  <p>Amazing stay!!! &amp; great staff.</p>  \n\tWorth   every penny!  "
    cleaned = clean_review_text(raw)
    assert cleaned == "Amazing stay!!! & great staff. Worth every penny!"
    assert "!" in cleaned
    assert "<p>" not in cleaned


def test_clean_review_text_handles_empty_and_null() -> None:
    assert clean_review_text(None) == ""
    assert clean_review_text(float("nan")) == ""
    assert clean_review_text("   \n\t  ") == ""
    assert clean_review_text("<div>   </div>") == ""


def test_normalize_label_variants() -> None:
    assert normalize_label(1) == 1
    assert normalize_label(0) == 0
    assert normalize_label("deceptive") == 1
    assert normalize_label("truthful") == 0
    assert normalize_label("invalid_label") is None
    assert normalize_label(None) is None


def test_preprocess_dataframe_filters_invalid_and_separates_duplicates() -> None:
    df_raw = pd.DataFrame(
        [
            {"review_id": "r1", "review_text": "Great hotel stay!!", "label": 0, "hotel_id": "h1"},
            {"review_id": "r2", "review_text": "Great hotel stay!!", "label": 0, "hotel_id": "h1"},
            {"review_id": "r3", "review_text": "   ", "label": 1, "hotel_id": "h1"},
            {"review_id": "r4", "review_text": None, "label": 1, "hotel_id": "h2"},
            {"review_id": "r5", "review_text": "Best hotel ever, I loved everything!", "label": 1, "hotel_id": "h2"},
        ]
    )
    df_clean, df_with_dupes, summary = preprocess_dataframe(df_raw)

    assert summary["raw_records"] == 5
    assert summary["removed_invalid_records"] == 2
    assert summary["exact_duplicates_detected"] == 1
    assert len(df_with_dupes) == 3
    assert len(df_clean) == 2
    assert normalized_dedup_key("Great hotel stay!!") == "great hotel stay"
