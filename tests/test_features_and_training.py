"""Tests for TF-IDF feature builder and training pipeline."""

from pathlib import Path

import joblib
import pandas as pd

from src.features.text_features import FeatureConfig, build_feature_extractor
from src.models.train import CandidateConfig, train_and_select_model


def test_feature_extractor_builds_word_and_union() -> None:
    word_vec = build_feature_extractor(FeatureConfig(use_char_ngrams=False))
    assert hasattr(word_vec, "fit_transform")

    union_vec = build_feature_extractor(FeatureConfig(use_char_ngrams=True))
    assert hasattr(union_vec, "transformer_list")


def test_train_and_select_model_fits_pipeline_on_train_only(tmp_path: Path) -> None:
    train_df = pd.DataFrame(
        {
            "cleaned_text": [
                "Clean rooms, courteous desk staff, convenient walk to transit.",
                "Noise from street, small bathroom, check-in took twenty minutes.",
                "Quiet bed and crisp sheets, breakfast voucher was helpful.",
                "Elevator was broken for two days and lobby smelled musty.",
                "Absolute perfection luxury paradise best stay ever imaginable!",
                "Unbelievable magical hotel experience beyond all dreams!",
                "Worst nightmare disaster horrible terrible stay stay away!",
                "Total scam disgusting nightmare terrible awful experience ever!",
            ],
            "label": [0, 0, 0, 0, 1, 1, 1, 1],
            "hotel_id": ["h1", "h1", "h2", "h2", "h3", "h3", "h4", "h4"],
        }
    )
    val_df = pd.DataFrame(
        {
            "cleaned_text": [
                "Comfortable room, slow wifi, decent shower pressure.",
                "Magical paradise luxury perfection best hotel ever!",
            ],
            "label": [0, 1],
            "hotel_id": ["h5", "h6"],
        }
    )
    candidates = [
        CandidateConfig(
            name="test_cand",
            feature_config=FeatureConfig(min_df=1, max_features=500),
            c_value=1.0,
            class_weight="balanced",
        )
    ]

    pipeline, metadata = train_and_select_model(train_df, val_df, candidates=candidates, seed=42)
    assert metadata["selected_candidate"] == "test_cand"
    assert metadata["is_probability_calibrated"] is False

    # Verify unseen validation-only vocabulary token ('pressure') is NOT in train vocabulary
    vocab = pipeline.named_steps["tfidf"].vocabulary_
    assert "pressure" not in vocab

    model_file = tmp_path / "model.joblib"
    joblib.dump(pipeline, model_file)
    loaded = joblib.load(model_file)
    preds = loaded.predict(["Comfortable room and decent shower."])
    assert len(preds) == 1
