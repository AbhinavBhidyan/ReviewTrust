"""Main CLI entrypoint for the ReviewTrust Phase 1 ML pipeline."""

from __future__ import annotations

import argparse
import json

from src.data.download import run_download
from src.data.preprocess import run_preprocess
from src.data.split import run_split
from src.models.evaluate import evaluate_model
from src.models.predict import predict_reviews
from src.models.train import run_training


def main() -> None:
    parser = argparse.ArgumentParser(
        description="ReviewTrust Phase 1 ML Pipeline (Baseline TF-IDF + Logistic Regression)"
    )
    parser.add_argument(
        "--stage",
        choices=["all", "download", "preprocess", "split", "train", "evaluate", "predict"],
        default="all",
        help="Pipeline stage to execute.",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Re-download raw dataset archive even if already cached locally.",
    )
    parser.add_argument(
        "--text",
        type=str,
        default=None,
        help="Review text for --stage predict.",
    )
    args = parser.parse_args()

    if args.stage in {"all", "download"}:
        df_raw, _ = run_download(force=args.force_download)
        print(f"[download] Raw records: {len(df_raw)}")

    if args.stage in {"all", "preprocess"}:
        df_clean, df_dupes, summary = run_preprocess()
        print(
            f"[preprocess] Clean rows: {len(df_clean)} | "
            f"Archive rows (with duplicates): {len(df_dupes)} | "
            f"Exact duplicates: {summary['exact_duplicates_detected']}"
        )

    if args.stage in {"all", "split"}:
        _, _, _, split_meta = run_split()
        print(f"[split] Counts: {split_meta['counts']} | Leakage checks: {split_meta['leakage_checks']}")

    if args.stage in {"all", "train"}:
        _, train_meta = run_training()
        print(
            f"[train] Selected: {train_meta['selected_candidate']} | "
            f"Val macro_f1: {train_meta['selected_validation_metrics']['macro_f1']}"
        )

    if args.stage in {"all", "evaluate"}:
        eval_metrics = evaluate_model()
        print(f"[evaluate] Test metrics: {json.dumps(eval_metrics['metrics'])}")

    if args.stage == "predict":
        if not args.text:
            parser.error("--text is required when --stage predict is specified.")
        result = predict_reviews(args.text)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
