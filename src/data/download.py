"""Dataset acquisition and raw catalog builder for ReviewTrust Phase 1.

Primary candidates YelpChi/YelpNYC on Stony Brook ODDS are unavailable for
automated download (HTTP 403 / author email request required), and third-party
preprocessed CSV mirrors strip punctuation and stopwords. Therefore, this module
acquires the official Ott Deceptive Opinion Spam Corpus v1.4 directly from
Myle Ott's academic distribution URL.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import zipfile

import pandas as pd
import requests

from src.utils.config import (
    DATA_RAW_DIR,
    DATASET_METADATA_PATH,
    OTT_CORPUS_URL,
    OTT_LICENSE,
    RAW_ARCHIVE_PATH,
    RAW_CSV_PATH,
    RAW_EXTRACTED_DIR,
)

FILENAME_PATTERN = re.compile(r"^(?P<cls>[td])_(?P<hotel>[a-z]+)_(?P<idx>\d+)\.txt$")


def compute_sha256(file_path: Path) -> str:
    """Return hex SHA-256 checksum for a file."""
    digest = hashlib.sha256()
    with file_path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_archive(
    url: str = OTT_CORPUS_URL,
    dest_path: Path = RAW_ARCHIVE_PATH,
    force: bool = False,
    timeout: int = 60,
) -> Path:
    """Download the dataset ZIP archive if missing or when force=True."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists() and not force:
        return dest_path

    response = requests.get(url, timeout=timeout, stream=True)
    response.raise_for_status()
    with dest_path.open("wb") as f:
        for chunk in response.iter_content(chunk_size=65536):
            if chunk:
                f.write(chunk)
    return dest_path


def extract_archive(
    archive_path: Path = RAW_ARCHIVE_PATH,
    extract_root: Path = DATA_RAW_DIR,
) -> Path:
    """Safely extract the ZIP archive into data/raw/."""
    with zipfile.ZipFile(archive_path, "r") as zf:
        for member in zf.infolist():
            member_path = (extract_root / member.filename).resolve()
            if not str(member_path).startswith(str(extract_root.resolve())):
                raise ValueError(f"Unsafe zip member path detected: {member.filename}")
        zf.extractall(extract_root)
    return extract_root / "op_spam_v1.4"


def _read_text_with_fallback(path: Path) -> str:
    """Read raw review text preserving characters safely."""
    raw_bytes = path.read_bytes()
    try:
        return raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        return raw_bytes.decode("latin-1")


def parse_ott_corpus(extracted_dir: Path = RAW_EXTRACTED_DIR) -> pd.DataFrame:
    """Parse extracted Ott v1.4 directory hierarchy into a structured DataFrame."""
    if not extracted_dir.exists():
        raise FileNotFoundError(f"Extracted corpus directory not found: {extracted_dir}")

    records: list[dict[str, object]] = []
    txt_files = sorted(extracted_dir.rglob("*.txt"))
    if not txt_files:
        raise ValueError(f"No .txt review files found under {extracted_dir}")

    for txt_path in txt_files:
        rel_parts = txt_path.relative_to(extracted_dir).parts
        if len(rel_parts) != 4:
            continue

        polarity_dir, source_dir, fold_dir, filename = rel_parts
        match = FILENAME_PATTERN.match(filename)
        if not match:
            raise ValueError(f"Unexpected review filename format: {txt_path}")

        cls_code = match.group("cls")
        hotel_id = match.group("hotel")
        file_idx = int(match.group("idx"))

        polarity = "positive" if polarity_dir.startswith("positive") else "negative"
        if cls_code == "d":
            label = 1
            label_name = "deceptive"
            source_platform = "MTurk"
        else:
            label = 0
            label_name = "truthful"
            source_platform = (
                "TripAdvisor" if polarity == "positive" else "Expedia/Hotels/Orbitz/Priceline/TripAdvisor/Yelp"
            )

        review_text = _read_text_with_fallback(txt_path)
        review_id = f"{polarity[:3]}_{cls_code}_{hotel_id}_{fold_dir}_{file_idx:02d}"

        records.append(
            {
                "review_id": review_id,
                "review_text": review_text,
                "label": label,
                "label_name": label_name,
                "polarity": polarity,
                "hotel_id": hotel_id,
                "original_fold": fold_dir,
                "source_platform": source_platform,
                "source_dir": source_dir,
                "source_path": str(txt_path.relative_to(extracted_dir)),
            }
        )

    df = pd.DataFrame.from_records(records)
    return df


def run_download(force: bool = False) -> tuple[pd.DataFrame, dict[str, object]]:
    """Execute download, extraction, raw CSV export, and metadata logging."""
    archive_path = download_archive(force=force)
    extracted_dir = extract_archive(archive_path=archive_path, extract_root=DATA_RAW_DIR)
    df = parse_ott_corpus(extracted_dir=extracted_dir)
    df.to_csv(RAW_CSV_PATH, index=False)

    metadata: dict[str, object] = {
        "dataset_name": "Ott Deceptive Opinion Spam Corpus v1.4",
        "source_url": OTT_CORPUS_URL,
        "license": OTT_LICENSE,
        "archive_sha256": compute_sha256(archive_path),
        "archive_size_bytes": archive_path.stat().st_size,
        "total_records": int(len(df)),
        "columns": list(df.columns),
        "class_distribution": {str(k): int(v) for k, v in df["label_name"].value_counts().to_dict().items()},
        "polarity_distribution": {str(k): int(v) for k, v in df["polarity"].value_counts().to_dict().items()},
        "unique_hotels": int(df["hotel_id"].nunique()),
        "has_reviewer_id": False,
        "has_timestamp": False,
        "has_product_or_hotel_id": True,
        "primary_dataset_fallback_reason": (
            "Stony Brook ODDS YelpChi/YelpNYC endpoint returned HTTP 403 Forbidden "
            "(Cloudflare error 1034) and requires direct author email authorization; "
            "third-party GitHub preprocessed mirrors strip punctuation and stopwords."
        ),
    }
    DATASET_METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return df, metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Download and catalog the Ott Deceptive Opinion Spam Corpus.")
    parser.add_argument("--force", action="store_true", help="Re-download the archive even if present.")
    args = parser.parse_args()
    df, metadata = run_download(force=args.force)
    print(f"Downloaded and parsed {len(df)} records to {RAW_CSV_PATH}")
    print(json.dumps(metadata["class_distribution"], indent=2))


if __name__ == "__main__":
    main()
