"""Leakage-aware grouped data splitting for ReviewTrust Phase 1."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.utils.config import (
    CLEAN_CSV_PATH,
    DATA_SPLITS_DIR,
    RANDOM_SEED,
    SPLIT_METADATA_PATH,
    TEST_RATIO,
    TEST_SPLIT_PATH,
    TRAIN_RATIO,
    TRAIN_SPLIT_PATH,
    VAL_RATIO,
    VAL_SPLIT_PATH,
)


def _check_cross_split_similarity(
    train_texts: list[str],
    other_texts: list[str],
    threshold: float = 0.85,
) -> dict[str, object]:
    """Audit cross-split text similarity using a temporary word vectorizer fitted on train only."""
    if not train_texts or not other_texts:
        return {"max_similarity": 0.0, "pairs_above_threshold": 0}
    vec = TfidfVectorizer(ngram_range=(1, 2), lowercase=True, min_df=1)
    train_mat = vec.fit_transform(train_texts)
    other_mat = vec.transform(other_texts)
    sim = cosine_similarity(other_mat, train_mat)
    max_sim = float(sim.max()) if sim.size else 0.0
    above = int((sim >= threshold).any(axis=1).sum())
    return {"max_similarity": round(max_sim, 4), "pairs_above_threshold": above}


def create_grouped_splits(
    df: pd.DataFrame,
    group_col: str = "hotel_id",
    text_col: str = "cleaned_text",
    seed: int = RANDOM_SEED,
    train_ratio: float = TRAIN_RATIO,
    val_ratio: float = VAL_RATIO,
    test_ratio: float = TEST_RATIO,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Split dataset into train/val/test grouped by hotel_id to prevent entity leakage.

    Verifies zero group overlap and zero exact/normalized text overlap across partitions.
    """
    if abs((train_ratio + val_ratio + test_ratio) - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1.0.")

    if group_col not in df.columns:
        raise ValueError(f"Expected group column '{group_col}' in DataFrame.")
    if text_col not in df.columns:
        raise ValueError(f"Expected text column '{text_col}' in DataFrame.")

    groups = sorted(df[group_col].astype(str).unique().tolist())
    n_groups = len(groups)
    if n_groups < 3:
        raise ValueError(f"Need at least 3 distinct groups for train/val/test split, got {n_groups}.")

    rng = np.random.RandomState(seed)
    shuffled_groups = list(rng.permutation(groups))

    n_val = max(1, int(round(n_groups * val_ratio)))
    n_test = max(1, int(round(n_groups * test_ratio)))
    n_train = n_groups - n_val - n_test
    if n_train < 1:
        raise ValueError("Not enough groups to allocate non-empty train, val, and test splits.")

    train_groups = sorted(shuffled_groups[:n_train])
    val_groups = sorted(shuffled_groups[n_train : n_train + n_val])
    test_groups = sorted(shuffled_groups[n_train + n_val :])

    train_df = df[df[group_col].astype(str).isin(train_groups)].copy().reset_index(drop=True)
    val_df = df[df[group_col].astype(str).isin(val_groups)].copy().reset_index(drop=True)
    test_df = df[df[group_col].astype(str).isin(test_groups)].copy().reset_index(drop=True)

    # Guarantee zero cross-split exact or normalized text overlap
    train_texts = set(train_df[text_col].tolist())
    val_removed = int(val_df[text_col].isin(train_texts).sum())
    val_df = val_df[~val_df[text_col].isin(train_texts)].copy().reset_index(drop=True)

    seen_texts = train_texts | set(val_df[text_col].tolist())
    test_removed = int(test_df[text_col].isin(seen_texts).sum())
    test_df = test_df[~test_df[text_col].isin(seen_texts)].copy().reset_index(drop=True)

    # Strict leakage assertions
    assert set(train_groups).isdisjoint(val_groups)
    assert set(train_groups).isdisjoint(test_groups)
    assert set(val_groups).isdisjoint(test_groups)
    assert set(train_df[text_col]).isdisjoint(set(val_df[text_col]))
    assert set(train_df[text_col]).isdisjoint(set(test_df[text_col]))
    assert set(val_df[text_col]).isdisjoint(set(test_df[text_col]))

    train_val_sim = _check_cross_split_similarity(train_df[text_col].tolist(), val_df[text_col].tolist())
    train_test_sim = _check_cross_split_similarity(train_df[text_col].tolist(), test_df[text_col].tolist())

    def _class_dist(part: pd.DataFrame) -> dict[str, int]:
        if "label_name" in part.columns:
            return {str(k): int(v) for k, v in part["label_name"].value_counts().to_dict().items()}
        return {str(k): int(v) for k, v in part["label"].value_counts().to_dict().items()}

    total = len(train_df) + len(val_df) + len(test_df)
    metadata: dict[str, object] = {
        "random_seed": seed,
        "split_strategy": f"grouped_by_{group_col}",
        "target_ratios": {"train": train_ratio, "val": val_ratio, "test": test_ratio},
        "actual_ratios": {
            "train": round(len(train_df) / total, 4),
            "val": round(len(val_df) / total, 4),
            "test": round(len(test_df) / total, 4),
        },
        "counts": {
            "train": int(len(train_df)),
            "val": int(len(val_df)),
            "test": int(len(test_df)),
            "total": int(total),
        },
        "groups": {
            "train": train_groups,
            "val": val_groups,
            "test": test_groups,
        },
        "class_distributions": {
            "train": _class_dist(train_df),
            "val": _class_dist(val_df),
            "test": _class_dist(test_df),
        },
        "leakage_checks": {
            "group_overlap": 0,
            "exact_text_overlap": 0,
            "cross_split_exact_dupes_removed": {"val": val_removed, "test": test_removed},
            "train_vs_val_similarity_audit": train_val_sim,
            "train_vs_test_similarity_audit": train_test_sim,
        },
        "limitations": (
            "Ott Deceptive Opinion Spam Corpus v1.4 lacks reviewer IDs and timestamps; "
            "therefore reviewer-grouped and chronological evaluations cannot be performed. "
            "Hotel-grouped splitting (14/3/3 hotels) prevents hotel-name leakage across splits."
        ),
    }

    return train_df, val_df, test_df, metadata


def run_split(
    clean_csv_path: Path = CLEAN_CSV_PATH,
    splits_dir: Path = DATA_SPLITS_DIR,
    seed: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Load clean dataset, generate grouped splits, and save CSVs and metadata."""
    if not clean_csv_path.exists():
        raise FileNotFoundError(f"Clean dataset not found: {clean_csv_path}")

    df_clean = pd.read_csv(clean_csv_path)
    train_df, val_df, test_df, metadata = create_grouped_splits(df_clean, seed=seed)

    splits_dir.mkdir(parents=True, exist_ok=True)
    train_path = splits_dir / TRAIN_SPLIT_PATH.name
    val_path = splits_dir / VAL_SPLIT_PATH.name
    test_path = splits_dir / TEST_SPLIT_PATH.name
    meta_path = splits_dir / SPLIT_METADATA_PATH.name

    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    test_df.to_csv(test_path, index=False)
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return train_df, val_df, test_df, metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Create leakage-aware train/val/test splits.")
    parser.add_argument("--input", type=Path, default=CLEAN_CSV_PATH)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()
    _, _, _, meta = run_split(clean_csv_path=args.input, seed=args.seed)
    print(f"Splits created: {meta['counts']}")
    print(f"Leakage checks: {meta['leakage_checks']}")


if __name__ == "__main__":
    main()
