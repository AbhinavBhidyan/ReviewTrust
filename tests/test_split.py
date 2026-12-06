"""Tests for leakage-aware grouped splitting and reproducibility."""

import pandas as pd

from src.data.split import create_grouped_splits


def _build_synthetic_grouped_df() -> pd.DataFrame:
    rows = []
    for hotel_idx in range(10):
        hotel = f"hotel_{hotel_idx}"
        for rev_idx in range(6):
            label = rev_idx % 2
            rows.append(
                {
                    "review_id": f"{hotel}_{rev_idx}",
                    "cleaned_text": f"Unique review text {rev_idx} for {hotel} stay.",
                    "label": label,
                    "label_name": "deceptive" if label == 1 else "truthful",
                    "hotel_id": hotel,
                }
            )
    # Deliberately insert identical text in another hotel to verify cross-split deduplication
    rows.append(
        {
            "review_id": "dupe_cross",
            "cleaned_text": rows[0]["cleaned_text"],
            "label": 0,
            "label_name": "truthful",
            "hotel_id": "hotel_9",
        }
    )
    return pd.DataFrame(rows)


def test_grouped_split_reproducibility() -> None:
    df = _build_synthetic_grouped_df()
    tr1, va1, te1, meta1 = create_grouped_splits(df, seed=42)
    tr2, va2, te2, meta2 = create_grouped_splits(df, seed=42)

    assert tr1["review_id"].tolist() == tr2["review_id"].tolist()
    assert va1["review_id"].tolist() == va2["review_id"].tolist()
    assert te1["review_id"].tolist() == te2["review_id"].tolist()
    assert meta1["groups"] == meta2["groups"]


def test_grouped_split_zero_group_and_text_overlap() -> None:
    df = _build_synthetic_grouped_df()
    train_df, val_df, test_df, meta = create_grouped_splits(df, seed=42)

    assert set(train_df["hotel_id"]).isdisjoint(set(val_df["hotel_id"]))
    assert set(train_df["hotel_id"]).isdisjoint(set(test_df["hotel_id"]))
    assert set(val_df["hotel_id"]).isdisjoint(set(test_df["hotel_id"]))

    assert set(train_df["cleaned_text"]).isdisjoint(set(val_df["cleaned_text"]))
    assert set(train_df["cleaned_text"]).isdisjoint(set(test_df["cleaned_text"]))
    assert set(val_df["cleaned_text"]).isdisjoint(set(test_df["cleaned_text"]))

    assert meta["leakage_checks"]["group_overlap"] == 0
    assert meta["leakage_checks"]["exact_text_overlap"] == 0
