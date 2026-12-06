"""Tests for ReviewTrust Phase 1 inference module."""

from pathlib import Path

import joblib
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.models.predict import CALIBRATION_STATUS, ReviewTrustPredictor, predict_reviews
from src.utils.config import MODEL_PATH


@pytest.fixture()
def temp_model_path(tmp_path: Path) -> Path:
    texts = [
        "Clean room, quiet floor, helpful concierge at check-in.",
        "Shower drain was slow and lobby noise continued past midnight.",
        "Amazing luxury paradise best hotel experience in the universe!",
        "Worst nightmare disaster horrible terrible hotel stay away!",
    ]
    labels = [0, 0, 1, 1]
    pipe = Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1)),
            ("clf", LogisticRegression(random_state=42)),
        ]
    )
    pipe.fit(texts, labels)
    path = tmp_path / "dummy_model.joblib"
    joblib.dump(pipe, path)
    return path


def test_predict_single_and_batch_output_format(temp_model_path: Path) -> None:
    single = predict_reviews("Clean room and quiet floor.", model_path=temp_model_path)
    assert isinstance(single, dict)
    assert single["predicted_class"] in {"truthful", "deceptive"}
    assert single["predicted_label"] in {0, 1}
    assert 0.0 <= single["uncalibrated_deceptive_probability"] <= 1.0
    assert single["calibration_status"] == CALIBRATION_STATUS
    assert single["was_truncated"] is False
    assert "model_id" in single

    batch = predict_reviews(
        ["Clean room and helpful concierge.", "Worst nightmare disaster terrible!"],
        model_path=temp_model_path,
    )
    assert isinstance(batch, list)
    assert len(batch) == 2
    assert all(item["predicted_class"] in {"truthful", "deceptive"} for item in batch)


def test_predict_rejects_empty_and_invalid_inputs(temp_model_path: Path) -> None:
    predictor = ReviewTrustPredictor(model_path=temp_model_path)

    with pytest.raises(ValueError):
        predictor.predict("")
    with pytest.raises(ValueError):
        predictor.predict("   \n\t  ")
    with pytest.raises(ValueError):
        predictor.predict([])
    with pytest.raises(ValueError):
        predictor.predict(["Valid review.", "   "])
    with pytest.raises(TypeError):
        predictor.predict(None)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        predictor.predict(12345)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        predictor.predict(["Valid review.", 99])  # type: ignore[list-item]


def test_predict_truncates_extremely_long_input(temp_model_path: Path) -> None:
    predictor = ReviewTrustPredictor(model_path=temp_model_path, max_chars=200)
    long_text = "Great hotel stay. " * 50
    result = predictor.predict(long_text)
    assert isinstance(result, dict)
    assert result["was_truncated"] is True


def test_predict_missing_model_raises_file_not_found(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        ReviewTrustPredictor(model_path=tmp_path / "missing.joblib")


def test_trained_artifact_loads_and_predicts_if_present() -> None:
    if not MODEL_PATH.exists():
        pytest.skip("Trained model artifact not present yet.")
    result = predict_reviews("The bed was comfortable and the check-in desk was quick.")
    assert isinstance(result, dict)
    assert result["predicted_class"] in {"truthful", "deceptive"}
