"""End-to-end Phase 1 pipeline smoke test (Cleaning -> Splitting -> Training -> Evaluation -> Prediction)."""

from pathlib import Path

import pandas as pd

from src.data.preprocess import run_preprocess
from src.data.split import run_split
from src.models.evaluate import evaluate_model
from src.models.predict import predict_reviews
from src.models.train import CandidateConfig, run_training
from src.features.text_features import FeatureConfig


def test_full_pipeline_smoke(tmp_path: Path, monkeypatch) -> None:
    """Verify every Phase 1 stage produces expected artifacts end-to-end."""
    # Build a small synthetic raw dataset spanning 6 hotels
    rows = []
    for h_idx in range(6):
        hotel = f"hotel_{h_idx}"
        for r_idx in range(8):
            is_dec = r_idx % 2 == 1
            text = (
                f"Hotel {hotel} amazing paradise luxury best stay ever number {r_idx}!"
                if is_dec
                else f"Stayed at {hotel} room {r_idx}, clean sheets, quiet street, fair rate."
            )
            rows.append(
                {
                    "review_id": f"{hotel}_{r_idx}",
                    "review_text": text,
                    "label": 1 if is_dec else 0,
                    "label_name": "deceptive" if is_dec else "truthful",
                    "polarity": "positive",
                    "hotel_id": hotel,
                    "original_fold": "fold1",
                    "source_platform": "MTurk" if is_dec else "TripAdvisor",
                    "source_dir": "smoke",
                    "source_path": f"{hotel}_{r_idx}.txt",
                }
            )

    raw_csv = tmp_path / "raw.csv"
    clean_csv = tmp_path / "clean.csv"
    dupes_csv = tmp_path / "dupes.csv"
    eda_json = tmp_path / "eda.json"
    eda_md = tmp_path / "eda.md"
    figures_dir = tmp_path / "figures"
    splits_dir = tmp_path / "splits"
    model_path = tmp_path / "model.joblib"
    model_meta = tmp_path / "model_metadata.json"
    eval_json = tmp_path / "eval.json"
    metrics_csv = tmp_path / "metrics.csv"
    cls_csv = tmp_path / "cls.csv"
    err_json = tmp_path / "err.json"
    err_md = tmp_path / "err.md"

    pd.DataFrame(rows).to_csv(raw_csv, index=False)

    # Stage 1: Preprocess
    df_clean, df_dupes, _ = run_preprocess(
        raw_csv_path=raw_csv,
        clean_csv_path=clean_csv,
        with_dupes_csv_path=dupes_csv,
        eda_summary_path=eda_json,
        eda_report_path=eda_md,
        figures_dir=figures_dir,
    )
    assert clean_csv.exists() and dupes_csv.exists() and eda_json.exists() and eda_md.exists()
    assert len(df_clean) == 48 and len(df_dupes) == 48

    # Stage 2: Split
    train_df, val_df, test_df, split_meta = run_split(
        clean_csv_path=clean_csv,
        splits_dir=splits_dir,
        seed=42,
    )
    assert (splits_dir / "train.csv").exists()
    assert (splits_dir / "val.csv").exists()
    assert (splits_dir / "test.csv").exists()
    assert split_meta["leakage_checks"]["exact_text_overlap"] == 0
    assert len(train_df) > 0 and len(val_df) > 0 and len(test_df) > 0

    # Stage 3: Train (use lightweight candidate list for fast smoke execution)
    monkeypatch.setattr(
        "src.models.train.DEFAULT_CANDIDATES",
        [
            CandidateConfig(
                name="smoke_word_1_2",
                feature_config=FeatureConfig(min_df=1, max_features=500),
                c_value=1.0,
                class_weight="balanced",
            )
        ],
    )
    _, train_meta = run_training(
        train_path=splits_dir / "train.csv",
        val_path=splits_dir / "val.csv",
        model_path=model_path,
        metadata_path=model_meta,
        seed=42,
    )
    assert model_path.exists() and model_meta.exists()
    assert train_meta["selected_candidate"] == "smoke_word_1_2"

    # Stage 4: Evaluate
    eval_out = evaluate_model(
        model_path=model_path,
        metadata_path=model_meta,
        test_path=splits_dir / "test.csv",
        eval_metrics_path=eval_json,
        metrics_table_path=metrics_csv,
        classification_report_path=cls_csv,
        error_json_path=err_json,
        error_md_path=err_md,
        figures_dir=figures_dir,
    )
    assert eval_json.exists() and metrics_csv.exists() and cls_csv.exists()
    assert err_json.exists() and err_md.exists()
    assert (figures_dir / "confusion_matrix.png").exists()
    assert 0.0 <= eval_out["metrics"]["accuracy"] <= 1.0

    # Stage 5: Predict
    pred = predict_reviews(
        "Amazing luxury paradise best stay ever!",
        model_path=model_path,
        metadata_path=model_meta,
    )
    assert isinstance(pred, dict)
    assert pred["predicted_class"] in {"truthful", "deceptive"}
    assert 0.0 <= pred["uncalibrated_deceptive_probability"] <= 1.0
