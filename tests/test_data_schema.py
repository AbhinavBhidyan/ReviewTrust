"""Tests for dataset schema validation on generated Phase 1 artifacts."""

import pandas as pd
import pytest

from src.utils.config import (
    CLEAN_CSV_PATH,
    RAW_CSV_PATH,
    TEST_SPLIT_PATH,
    TRAIN_SPLIT_PATH,
    VAL_SPLIT_PATH,
)

EXPECTED_RAW_COLUMNS = {
    "review_id",
    "review_text",
    "label",
    "label_name",
    "polarity",
    "hotel_id",
    "original_fold",
    "source_platform",
    "source_dir",
    "source_path",
}

EXPECTED_CLEAN_COLUMNS = EXPECTED_RAW_COLUMNS | {
    "cleaned_text",
    "char_length",
    "word_count",
    "exclamation_count",
    "normalized_key",
    "is_exact_duplicate",
    "is_normalized_duplicate",
}


def test_raw_and_clean_dataset_schemas() -> None:
    if not RAW_CSV_PATH.exists() or not CLEAN_CSV_PATH.exists():
        pytest.skip("Dataset files not present yet.")

    df_raw = pd.read_csv(RAW_CSV_PATH)
    df_clean = pd.read_csv(CLEAN_CSV_PATH)

    assert EXPECTED_RAW_COLUMNS.issubset(set(df_raw.columns))
    assert EXPECTED_CLEAN_COLUMNS.issubset(set(df_clean.columns))
    assert df_clean["cleaned_text"].isna().sum() == 0
    assert (df_clean["cleaned_text"].str.strip().str.len() > 0).all()
    assert set(df_clean["label"].unique()) == {0, 1}


def test_split_files_schema_and_zero_overlap() -> None:
    if not (TRAIN_SPLIT_PATH.exists() and VAL_SPLIT_PATH.exists() and TEST_SPLIT_PATH.exists()):
        pytest.skip("Split files not present yet.")

    train_df = pd.read_csv(TRAIN_SPLIT_PATH)
    val_df = pd.read_csv(VAL_SPLIT_PATH)
    test_df = pd.read_csv(TEST_SPLIT_PATH)

    for part in (train_df, val_df, test_df):
        assert {"cleaned_text", "label", "hotel_id"}.issubset(set(part.columns))
        assert len(part) > 0

    assert set(train_df["hotel_id"]).isdisjoint(set(val_df["hotel_id"]))
    assert set(train_df["hotel_id"]).isdisjoint(set(test_df["hotel_id"]))
    assert set(val_df["hotel_id"]).isdisjoint(set(test_df["hotel_id"]))

    assert set(train_df["cleaned_text"]).isdisjoint(set(val_df["cleaned_text"]))
    assert set(train_df["cleaned_text"]).isdisjoint(set(test_df["cleaned_text"]))
    assert set(val_df["cleaned_text"]).isdisjoint(set(test_df["cleaned_text"]))
