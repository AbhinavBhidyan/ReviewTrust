"""Reproducible data cleaning, deduplication analysis, and EDA for ReviewTrust Phase 1."""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
import re
import unicodedata

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.utils.config import (
    CLEAN_CSV_PATH,
    EDA_REPORT_PATH,
    EDA_SUMMARY_PATH,
    FIGURES_DIR,
    LABEL_TO_NAME,
    NAME_TO_LABEL,
    RAW_CSV_PATH,
    WITH_DUPLICATES_CSV_PATH,
)

HTML_TAG_RE = re.compile(r"<[^>]+>")
WHITESPACE_RE = re.compile(r"\s+")
NORMALIZE_KEY_RE = re.compile(r"[^a-z0-9\s]+")

REQUIRED_RAW_COLUMNS = {"review_id", "review_text", "label"}


def clean_review_text(text: object) -> str:
    """Clean review text while preserving punctuation, casing, and sentiment cues.

    - Converts None/NaN to empty string.
    - Normalizes Unicode to NFKC.
    - Unescapes HTML entities and strips HTML markup tags if present.
    - Collapses repeated whitespace without stemming, lemmatizing, or stripping punctuation.
    """
    if text is None or (isinstance(text, float) and np.isnan(text)):
        return ""
    if not isinstance(text, str):
        text = str(text)

    cleaned = unicodedata.normalize("NFKC", text)
    cleaned = html.unescape(cleaned)
    cleaned = HTML_TAG_RE.sub(" ", cleaned)
    cleaned = WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def normalized_dedup_key(text: str) -> str:
    """Create a lowercase alphanumeric key for near-exact duplicate detection."""
    lowered = text.lower()
    stripped = NORMALIZE_KEY_RE.sub(" ", lowered)
    return WHITESPACE_RE.sub(" ", stripped).strip()


def normalize_label(label_val: object) -> int | None:
    """Normalize binary labels consistently to 0 (truthful) and 1 (deceptive)."""
    if label_val is None or (isinstance(label_val, float) and np.isnan(label_val)):
        return None
    if isinstance(label_val, (int, np.integer)):
        val = int(label_val)
        return val if val in LABEL_TO_NAME else None
    text_val = str(label_val).strip().lower()
    if text_val in {"0", "0.0", "truthful", "genuine", "t"}:
        return 0
    if text_val in {"1", "1.0", "deceptive", "spam", "fake", "d"}:
        return 1
    if text_val in NAME_TO_LABEL:
        return NAME_TO_LABEL[text_val]
    return None


def find_near_duplicates(
    texts: list[str],
    threshold: float = 0.85,
) -> list[dict[str, object]]:
    """Identify pairs of distinct texts with high TF-IDF cosine similarity."""
    if len(texts) < 2:
        return []
    vec = TfidfVectorizer(ngram_range=(1, 2), lowercase=True, min_df=1)
    matrix = vec.fit_transform(texts)
    sim = cosine_similarity(matrix)
    pairs: list[dict[str, object]] = []
    n = len(texts)
    for i in range(n):
        for j in range(i + 1, n):
            score = float(sim[i, j])
            if score >= threshold:
                pairs.append({"idx_a": i, "idx_b": j, "cosine_similarity": round(score, 4)})
    return pairs


def preprocess_dataframe(df_raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Clean raw reviews, detect exact/near duplicates, and return both datasets plus stats."""
    missing_cols = REQUIRED_RAW_COLUMNS - set(df_raw.columns)
    if missing_cols:
        raise ValueError(f"Missing required columns in raw dataset: {sorted(missing_cols)}")

    raw_rows = int(len(df_raw))
    raw_missing_summary = {col: int(df_raw[col].isna().sum()) for col in df_raw.columns}

    df = df_raw.copy()
    df["cleaned_text"] = df["review_text"].apply(clean_review_text)
    df["label"] = df["label"].apply(normalize_label)

    invalid_text_mask = df["cleaned_text"].str.len() == 0
    invalid_label_mask = df["label"].isna()
    invalid_mask = invalid_text_mask | invalid_label_mask

    removed_invalid_count = int(invalid_mask.sum())
    df = df.loc[~invalid_mask].copy()
    df["label"] = df["label"].astype(int)
    df["label_name"] = df["label"].map(LABEL_TO_NAME)

    df["char_length"] = df["cleaned_text"].str.len().astype(int)
    df["word_count"] = df["cleaned_text"].str.split().str.len().astype(int)
    df["exclamation_count"] = df["cleaned_text"].str.count("!").astype(int)
    df["normalized_key"] = df["cleaned_text"].apply(normalized_dedup_key)

    df["is_exact_duplicate"] = df["cleaned_text"].duplicated(keep="first")
    df["is_normalized_duplicate"] = df["normalized_key"].duplicated(keep="first")

    exact_duplicate_count = int(df["is_exact_duplicate"].sum())
    normalized_duplicate_count = int(df["is_normalized_duplicate"].sum())

    df_with_dupes = df.copy()
    df_clean = df.loc[~df["is_exact_duplicate"]].copy().reset_index(drop=True)

    near_dupe_pairs = find_near_duplicates(df_clean["cleaned_text"].tolist(), threshold=0.85)
    near_dupe_details: list[dict[str, object]] = []
    for pair in near_dupe_pairs:
        row_a = df_clean.iloc[int(pair["idx_a"])]
        row_b = df_clean.iloc[int(pair["idx_b"])]
        near_dupe_details.append(
            {
                "review_id_a": str(row_a["review_id"]),
                "review_id_b": str(row_b["review_id"]),
                "hotel_a": str(row_a.get("hotel_id", "")),
                "hotel_b": str(row_b.get("hotel_id", "")),
                "label_a": str(row_a["label_name"]),
                "label_b": str(row_b["label_name"]),
                "cosine_similarity": pair["cosine_similarity"],
            }
        )

    clean_missing_summary = {col: int(df_clean[col].isna().sum()) for col in df_clean.columns}

    length_stats = {
        "overall": {
            "word_count_min": int(df_clean["word_count"].min()),
            "word_count_median": float(df_clean["word_count"].median()),
            "word_count_mean": round(float(df_clean["word_count"].mean()), 2),
            "word_count_max": int(df_clean["word_count"].max()),
            "char_length_min": int(df_clean["char_length"].min()),
            "char_length_median": float(df_clean["char_length"].median()),
            "char_length_mean": round(float(df_clean["char_length"].mean()), 2),
            "char_length_max": int(df_clean["char_length"].max()),
        },
        "by_class": {},
    }
    for cls_name, group in df_clean.groupby("label_name"):
        length_stats["by_class"][str(cls_name)] = {
            "count": int(len(group)),
            "word_count_mean": round(float(group["word_count"].mean()), 2),
            "word_count_median": float(group["word_count"].median()),
            "char_length_mean": round(float(group["char_length"].mean()), 2),
        }

    summary: dict[str, object] = {
        "raw_records": raw_rows,
        "removed_invalid_records": removed_invalid_count,
        "records_with_duplicates_retained": int(len(df_with_dupes)),
        "clean_deduplicated_records": int(len(df_clean)),
        "exact_duplicates_detected": exact_duplicate_count,
        "normalized_duplicates_detected": normalized_duplicate_count,
        "near_duplicate_pairs_ge_085": near_dupe_details,
        "raw_missing_values": raw_missing_summary,
        "clean_missing_values": clean_missing_summary,
        "class_distribution_clean": {str(k): int(v) for k, v in df_clean["label_name"].value_counts().to_dict().items()},
        "class_distribution_with_dupes": {
            str(k): int(v) for k, v in df_with_dupes["label_name"].value_counts().to_dict().items()
        },
        "length_statistics": length_stats,
    }

    return df_clean, df_with_dupes, summary


def generate_eda_visualizations(df_clean: pd.DataFrame, figures_dir: Path = FIGURES_DIR) -> list[Path]:
    """Generate and save exploratory data analysis charts."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")
    created_paths: list[Path] = []

    # 1. Class distribution (and polarity breakdown if available)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    if "polarity" in df_clean.columns:
        sns.countplot(data=df_clean, x="label_name", hue="polarity", palette="Set2", ax=ax)
        ax.set_title("Clean Dataset Class & Sentiment Polarity Distribution")
    else:
        sns.countplot(data=df_clean, x="label_name", palette="Set2", ax=ax)
        ax.set_title("Clean Dataset Class Distribution")
    ax.set_xlabel("Class Label")
    ax.set_ylabel("Number of Reviews")
    for container in ax.containers:
        ax.bar_label(container)
    fig.tight_layout()
    class_fig = figures_dir / "class_distribution.png"
    fig.savefig(class_fig, dpi=150)
    plt.close(fig)
    created_paths.append(class_fig)

    # 2. Review length distribution by class
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    sns.histplot(data=df_clean, x="word_count", hue="label_name", bins=35, kde=True, ax=axes[0])
    axes[0].set_title("Review Word Count Distribution by Class")
    axes[0].set_xlabel("Word Count")
    axes[0].set_ylabel("Frequency")

    sns.boxplot(data=df_clean, x="label_name", y="word_count", hue="label_name", legend=False, ax=axes[1])
    axes[1].set_title("Review Word Count Comparison")
    axes[1].set_xlabel("Class Label")
    axes[1].set_ylabel("Word Count")
    fig.tight_layout()
    len_fig = figures_dir / "review_length_distribution.png"
    fig.savefig(len_fig, dpi=150)
    plt.close(fig)
    created_paths.append(len_fig)

    # 3. Hotel distribution if available
    if "hotel_id" in df_clean.columns:
        fig, ax = plt.subplots(figsize=(10, 5))
        hotel_counts = df_clean.groupby(["hotel_id", "label_name"]).size().unstack(fill_value=0)
        hotel_counts.plot(kind="bar", stacked=True, ax=ax, colormap="Paired")
        ax.set_title("Review Counts per Hotel by Class (Clean Dataset)")
        ax.set_xlabel("Hotel ID")
        ax.set_ylabel("Number of Reviews")
        plt.xticks(rotation=45, ha="right")
        fig.tight_layout()
        hotel_fig = figures_dir / "hotel_distribution.png"
        fig.savefig(hotel_fig, dpi=150)
        plt.close(fig)
        created_paths.append(hotel_fig)

    return created_paths


def write_eda_markdown(summary: dict[str, object], output_path: Path = EDA_REPORT_PATH) -> None:
    """Write a human-readable Markdown EDA summary report."""
    ls = summary["length_statistics"]
    overall = ls["overall"]
    lines = [
        "# ReviewTrust Phase 1 — Exploratory Data Analysis Report",
        "",
        "## 1. Dataset Overview",
        f"- **Raw records:** {summary['raw_records']}",
        f"- **Removed invalid/empty records:** {summary['removed_invalid_records']}",
        f"- **Exact duplicate records detected:** {summary['exact_duplicates_detected']}",
        f"- **Normalized-key duplicates detected:** {summary['normalized_duplicates_detected']}",
        f"- **Records retained with duplicates (similarity archive):** {summary['records_with_duplicates_retained']}",
        f"- **Clean deduplicated records (supervised modeling):** {summary['clean_deduplicated_records']}",
        f"- **Near-duplicate pairs (cosine >= 0.85) in clean set:** {len(summary['near_duplicate_pairs_ge_085'])}",
        "",
        "## 2. Class Distribution (Clean Deduplicated Set)",
    ]
    for cls_name, cnt in summary["class_distribution_clean"].items():
        lines.append(f"- **{cls_name}:** {cnt}")

    lines.extend(
        [
            "",
            "## 3. Review Length Statistics (Clean Set)",
            f"- **Word count:** min={overall['word_count_min']}, median={overall['word_count_median']}, "
            f"mean={overall['word_count_mean']}, max={overall['word_count_max']}",
            f"- **Character length:** min={overall['char_length_min']}, median={overall['char_length_median']}, "
            f"mean={overall['char_length_mean']}, max={overall['char_length_max']}",
            "",
            "### By Class",
        ]
    )
    for cls_name, stats in ls["by_class"].items():
        lines.append(
            f"- **{cls_name}** (n={stats['count']}): mean_words={stats['word_count_mean']}, "
            f"median_words={stats['word_count_median']}, mean_chars={stats['char_length_mean']}"
        )

    lines.extend(
        [
            "",
            "## 4. Missing Values Summary",
            f"- Raw nulls across columns: `{summary['raw_missing_values']}`",
            f"- Clean nulls across columns: `{summary['clean_missing_values']}`",
            "",
            "## 5. Visualizations",
            "- `reports/figures/class_distribution.png`",
            "- `reports/figures/review_length_distribution.png`",
            "- `reports/figures/hotel_distribution.png`",
        ]
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_preprocess(
    raw_csv_path: Path = RAW_CSV_PATH,
    clean_csv_path: Path = CLEAN_CSV_PATH,
    with_dupes_csv_path: Path = WITH_DUPLICATES_CSV_PATH,
    eda_summary_path: Path = EDA_SUMMARY_PATH,
    eda_report_path: Path = EDA_REPORT_PATH,
    figures_dir: Path = FIGURES_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    """Run full preprocessing, export processed datasets, and generate EDA outputs."""
    if not raw_csv_path.exists():
        raise FileNotFoundError(f"Raw dataset CSV not found: {raw_csv_path}")

    df_raw = pd.read_csv(raw_csv_path)
    df_clean, df_with_dupes, summary = preprocess_dataframe(df_raw)

    clean_csv_path.parent.mkdir(parents=True, exist_ok=True)
    with_dupes_csv_path.parent.mkdir(parents=True, exist_ok=True)
    df_clean.to_csv(clean_csv_path, index=False)
    df_with_dupes.to_csv(with_dupes_csv_path, index=False)

    generate_eda_visualizations(df_clean, figures_dir=figures_dir)
    eda_summary_path.parent.mkdir(parents=True, exist_ok=True)
    eda_summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_eda_markdown(summary, output_path=eda_report_path)

    return df_clean, df_with_dupes, summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess ReviewTrust dataset and generate EDA report.")
    parser.add_argument("--input", type=Path, default=RAW_CSV_PATH)
    args = parser.parse_args()
    df_clean, df_with_dupes, summary = run_preprocess(raw_csv_path=args.input)
    print(
        f"Preprocessed {summary['raw_records']} raw rows -> "
        f"{len(df_with_dupes)} archive rows, {len(df_clean)} deduplicated clean rows."
    )


if __name__ == "__main__":
    main()
