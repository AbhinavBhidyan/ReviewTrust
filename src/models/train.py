"""Supervised model training for ReviewTrust Phase 1 (TF-IDF + Logistic Regression)."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline

from src.features.text_features import FeatureConfig, build_feature_extractor
from src.utils.config import (
    DATASET_METADATA_PATH,
    LABEL_TO_NAME,
    MODEL_ID,
    MODEL_METADATA_PATH,
    MODEL_PATH,
    MODEL_VERSION,
    POSITIVE_CLASS_LABEL,
    RANDOM_SEED,
    SPLIT_METADATA_PATH,
    TRAIN_SPLIT_PATH,
    VAL_SPLIT_PATH,
)


@dataclass(frozen=True)
class CandidateConfig:
    """Candidate TF-IDF + LogisticRegression hyperparameter configuration."""

    name: str
    feature_config: FeatureConfig
    c_value: float = 1.0
    class_weight: str | None = "balanced"
    max_iter: int = 2000


DEFAULT_CANDIDATES: list[CandidateConfig] = [
    CandidateConfig(
        name="word_1_2_max10k_c1",
        feature_config=FeatureConfig(
            use_char_ngrams=False,
            word_ngram_range=(1, 2),
            min_df=2,
            max_df=0.95,
            max_features=10000,
        ),
        c_value=1.0,
        class_weight="balanced",
    ),
    CandidateConfig(
        name="word_1_2_max20k_c1",
        feature_config=FeatureConfig(
            use_char_ngrams=False,
            word_ngram_range=(1, 2),
            min_df=2,
            max_df=0.95,
            max_features=20000,
        ),
        c_value=1.0,
        class_weight="balanced",
    ),
    CandidateConfig(
        name="word_1_2_max20k_c2",
        feature_config=FeatureConfig(
            use_char_ngrams=False,
            word_ngram_range=(1, 2),
            min_df=2,
            max_df=0.95,
            max_features=20000,
        ),
        c_value=2.0,
        class_weight="balanced",
    ),
    CandidateConfig(
        name="word_1_2_min3_c05",
        feature_config=FeatureConfig(
            use_char_ngrams=False,
            word_ngram_range=(1, 2),
            min_df=3,
            max_df=0.95,
            max_features=20000,
        ),
        c_value=0.5,
        class_weight="balanced",
    ),
    CandidateConfig(
        name="word_1_2_char_3_5_c1",
        feature_config=FeatureConfig(
            use_char_ngrams=True,
            word_ngram_range=(1, 2),
            char_ngram_range=(3, 5),
            min_df=2,
            max_df=0.95,
            max_features=20000,
            char_max_features=20000,
        ),
        c_value=1.0,
        class_weight="balanced",
    ),
]


def build_training_pipeline(candidate: CandidateConfig, seed: int = RANDOM_SEED) -> Pipeline:
    """Build an unfitted scikit-learn Pipeline combining TF-IDF and LogisticRegression."""
    vectorizer = build_feature_extractor(candidate.feature_config)
    classifier = LogisticRegression(
        C=candidate.c_value,
        class_weight=candidate.class_weight,
        max_iter=candidate.max_iter,
        solver="lbfgs",
        random_state=seed,
    )
    return Pipeline(
        steps=[
            ("tfidf", vectorizer),
            ("clf", classifier),
        ]
    )


def _compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    """Compute classification metrics with positive class = 1 (deceptive)."""
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, pos_label=POSITIVE_CLASS_LABEL, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, pos_label=POSITIVE_CLASS_LABEL, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, pos_label=POSITIVE_CLASS_LABEL, zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
    }


def _run_group_cv(
    candidate: CandidateConfig,
    x_train: pd.Series,
    y_train: np.ndarray,
    groups: pd.Series | None,
    seed: int,
) -> float | None:
    """Run GroupKFold CV on training split when sufficient distinct groups exist."""
    if groups is None or groups.nunique() < 3:
        return None
    n_splits = min(5, int(groups.nunique()))
    gkf = GroupKFold(n_splits=n_splits)
    fold_f1s: list[float] = []
    for tr_idx, va_idx in gkf.split(x_train, y_train, groups=groups):
        pipe = build_training_pipeline(candidate, seed=seed)
        pipe.fit(x_train.iloc[tr_idx], y_train[tr_idx])
        preds = pipe.predict(x_train.iloc[va_idx])
        fold_f1s.append(float(f1_score(y_train[va_idx], preds, average="macro", zero_division=0)))
    return round(float(np.mean(fold_f1s)), 4)


def train_and_select_model(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    candidates: list[CandidateConfig] | None = None,
    text_col: str = "cleaned_text",
    label_col: str = "label",
    group_col: str = "hotel_id",
    seed: int = RANDOM_SEED,
) -> tuple[Pipeline, dict[str, Any]]:
    """Train candidate pipelines strictly on train_df and select best on val_df."""
    candidate_list = candidates or DEFAULT_CANDIDATES
    x_train = train_df[text_col].astype(str)
    y_train = train_df[label_col].astype(int).to_numpy()
    x_val = val_df[text_col].astype(str)
    y_val = val_df[label_col].astype(int).to_numpy()
    groups = train_df[group_col] if group_col in train_df.columns else None

    results: list[dict[str, Any]] = []
    best_pipeline: Pipeline | None = None
    best_candidate: CandidateConfig | None = None
    best_score_tuple: tuple[float, float, int] = (-1.0, -1.0, -1)

    for candidate in candidate_list:
        pipeline = build_training_pipeline(candidate, seed=seed)
        pipeline.fit(x_train, y_train)

        val_pred = pipeline.predict(x_val)
        val_prob = pipeline.predict_proba(x_val)[:, 1]
        val_metrics = _compute_metrics(y_val, val_pred, val_prob)
        train_cv_macro_f1 = _run_group_cv(candidate, x_train, y_train, groups, seed=seed)

        entry = {
            "name": candidate.name,
            "c_value": candidate.c_value,
            "class_weight": candidate.class_weight,
            "feature_config": candidate.feature_config.to_dict(),
            "train_group_cv_macro_f1": train_cv_macro_f1,
            "val_metrics": val_metrics,
        }
        results.append(entry)

        # Prefer higher validation macro_f1, then pr_auc, then simpler (non-char) model
        simplicity_bonus = 0 if candidate.feature_config.use_char_ngrams else 1
        score_tuple = (val_metrics["macro_f1"], val_metrics["pr_auc"], simplicity_bonus)
        if score_tuple > best_score_tuple:
            best_score_tuple = score_tuple
            best_pipeline = pipeline
            best_candidate = candidate

    if best_pipeline is None or best_candidate is None:
        raise RuntimeError("No candidate models were trained.")

    tfidf_step = best_pipeline.named_steps["tfidf"]
    if hasattr(tfidf_step, "vocabulary_"):
        vocab_size = int(len(tfidf_step.vocabulary_))
    elif hasattr(tfidf_step, "transformer_list"):
        vocab_size = int(
            sum(len(trans.vocabulary_) for _, trans in tfidf_step.transformer_list if hasattr(trans, "vocabulary_"))
        )
    else:
        vocab_size = 0

    best_entry = next(r for r in results if r["name"] == best_candidate.name)

    metadata: dict[str, Any] = {
        "model_id": MODEL_ID,
        "model_version": MODEL_VERSION,
        "algorithm": "LogisticRegression (scikit-learn Pipeline with TF-IDF)",
        "random_seed": seed,
        "positive_class": {"label": POSITIVE_CLASS_LABEL, "name": LABEL_TO_NAME[POSITIVE_CLASS_LABEL]},
        "label_mapping": {str(k): v for k, v in LABEL_TO_NAME.items()},
        "is_probability_calibrated": False,
        "calibration_note": (
            "Outputs raw LogisticRegression predict_proba scores. "
            "Not calibrated on a separate calibration fold and not a verified trustworthiness score."
        ),
        "selected_candidate": best_candidate.name,
        "training_configuration": {
            "solver": "lbfgs",
            "C": best_candidate.c_value,
            "class_weight": best_candidate.class_weight,
            "max_iter": best_candidate.max_iter,
        },
        "feature_configuration": best_candidate.feature_config.to_dict(),
        "fitted_vocabulary_size": vocab_size,
        "training_samples": int(len(train_df)),
        "validation_samples": int(len(val_df)),
        "selected_validation_metrics": best_entry["val_metrics"],
        "candidate_comparison": results,
    }

    return best_pipeline, metadata


def run_training(
    train_path: Path = TRAIN_SPLIT_PATH,
    val_path: Path = VAL_SPLIT_PATH,
    model_path: Path = MODEL_PATH,
    metadata_path: Path = MODEL_METADATA_PATH,
    seed: int = RANDOM_SEED,
) -> tuple[Pipeline, dict[str, Any]]:
    """Load train/val splits, train and select model, and persist artifacts."""
    if not train_path.exists() or not val_path.exists():
        raise FileNotFoundError(f"Training/validation splits missing: {train_path}, {val_path}")

    train_df = pd.read_csv(train_path)
    val_df = pd.read_csv(val_path)

    pipeline, metadata = train_and_select_model(train_df=train_df, val_df=val_df, seed=seed)

    if DATASET_METADATA_PATH.exists():
        metadata["dataset_info"] = json.loads(DATASET_METADATA_PATH.read_text(encoding="utf-8"))
    if SPLIT_METADATA_PATH.exists():
        split_meta = json.loads(SPLIT_METADATA_PATH.read_text(encoding="utf-8"))
        metadata["split_info"] = {
            "split_strategy": split_meta.get("split_strategy"),
            "counts": split_meta.get("counts"),
            "class_distributions": split_meta.get("class_distributions"),
        }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_path)
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    return pipeline, metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ReviewTrust Phase 1 TF-IDF + LogisticRegression baseline.")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    args = parser.parse_args()
    _, metadata = run_training(seed=args.seed)
    print(f"Selected candidate: {metadata['selected_candidate']}")
    print(f"Validation metrics: {json.dumps(metadata['selected_validation_metrics'], indent=2)}")
    print(f"Saved model to {MODEL_PATH}")


if __name__ == "__main__":
    main()
