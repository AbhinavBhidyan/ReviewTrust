"""Held-out test evaluation, visualization, and error analysis for ReviewTrust Phase 1."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_cache")

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.utils.config import (
    CLASSIFICATION_REPORT_PATH,
    ERROR_ANALYSIS_JSON_PATH,
    ERROR_ANALYSIS_MD_PATH,
    EVAL_METRICS_PATH,
    FIGURES_DIR,
    LABEL_TO_NAME,
    METRICS_TABLE_PATH,
    MODEL_METADATA_PATH,
    MODEL_PATH,
    POSITIVE_CLASS_LABEL,
    TEST_SPLIT_PATH,
)


def _truncate_excerpt(text: str, max_chars: int = 240) -> str:
    """Return a clean excerpt for error analysis without dumping full reviews."""
    text = text.strip()
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3].rstrip() + "..."


def evaluate_model(
    model_path: Path = MODEL_PATH,
    metadata_path: Path = MODEL_METADATA_PATH,
    test_path: Path = TEST_SPLIT_PATH,
    eval_metrics_path: Path = EVAL_METRICS_PATH,
    metrics_table_path: Path = METRICS_TABLE_PATH,
    classification_report_path: Path = CLASSIFICATION_REPORT_PATH,
    error_json_path: Path = ERROR_ANALYSIS_JSON_PATH,
    error_md_path: Path = ERROR_ANALYSIS_MD_PATH,
    figures_dir: Path = FIGURES_DIR,
) -> dict[str, Any]:
    """Evaluate the saved pipeline on the untouched test split and export reports."""
    if not model_path.exists():
        raise FileNotFoundError(f"Trained model artifact not found: {model_path}")
    if not test_path.exists():
        raise FileNotFoundError(f"Test split not found: {test_path}")

    pipeline = joblib.load(model_path)
    model_meta = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}
    test_df = pd.read_csv(test_path)

    x_test = test_df["cleaned_text"].astype(str)
    y_true = test_df["label"].astype(int).to_numpy()

    y_pred = pipeline.predict(x_test)
    y_prob = pipeline.predict_proba(x_test)[:, 1]

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    metrics: dict[str, Any] = {
        "model_id": model_meta.get("model_id", "reviewtrust-tfidf-logreg-v1.0.0"),
        "model_version": model_meta.get("model_version", "1.0.0-phase1-baseline"),
        "selected_candidate": model_meta.get("selected_candidate", "unknown"),
        "positive_class_definition": {
            "label": POSITIVE_CLASS_LABEL,
            "name": LABEL_TO_NAME[POSITIVE_CLASS_LABEL],
            "interpretation": (
                "In Ott Deceptive Opinion Spam Corpus v1.4, label=1 ('deceptive') denotes "
                "crowdsourced MTurk hotel reviews written under simulated deceptive instructions, "
                "not verified real-world commercial fraud."
            ),
        },
        "test_samples": int(len(test_df)),
        "test_class_distribution": {
            LABEL_TO_NAME[0]: int((y_true == 0).sum()),
            LABEL_TO_NAME[1]: int((y_true == 1).sum()),
        },
        "metrics": {
            "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
            "precision_deceptive": round(float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
            "recall_deceptive": round(float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
            "f1_deceptive": round(float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)), 4),
            "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
            "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
            "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        },
        "confusion_matrix": {
            "labels": ["truthful (0)", "deceptive (1)"],
            "matrix": cm.tolist(),
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        },
        "calibration_status": "uncalibrated_logistic_regression_probability",
    }

    eval_metrics_path.parent.mkdir(parents=True, exist_ok=True)
    eval_metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # Metrics summary table CSV
    metrics_rows = [{"metric": k, "value": v} for k, v in metrics["metrics"].items()]
    pd.DataFrame(metrics_rows).to_csv(metrics_table_path, index=False)

    # Full classification report CSV
    cls_report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=[LABEL_TO_NAME[0], LABEL_TO_NAME[1]],
        output_dict=True,
        zero_division=0,
    )
    pd.DataFrame(cls_report).transpose().to_csv(classification_report_path)

    # Visualizations
    figures_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1. Confusion Matrix
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Predicted Truthful (0)", "Predicted Deceptive (1)"],
        yticklabels=["Actual Truthful (0)", "Actual Deceptive (1)"],
        ax=ax,
    )
    ax.set_title("Test Set Confusion Matrix (TF-IDF + Logistic Regression)")
    fig.tight_layout()
    fig.savefig(figures_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    # 2. Test Set Class Distribution (Actual vs Predicted)
    dist_df = pd.DataFrame(
        {
            "Class": ["truthful", "deceptive", "truthful", "deceptive"],
            "Count": [int((y_true == 0).sum()), int((y_true == 1).sum()), int((y_pred == 0).sum()), int((y_pred == 1).sum())],
            "Type": ["Actual", "Actual", "Predicted", "Predicted"],
        }
    )
    fig, ax = plt.subplots(figsize=(6, 4.5))
    sns.barplot(data=dist_df, x="Class", y="Count", hue="Type", palette="Set2", ax=ax)
    ax.set_title("Test Set Class Distribution (Actual vs Predicted)")
    for container in ax.containers:
        ax.bar_label(container)
    fig.tight_layout()
    fig.savefig(figures_dir / "test_class_distribution.png", dpi=150)
    plt.close(fig)

    # 3. ROC and Precision-Recall Curves
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    prec_curve, rec_curve, _ = precision_recall_curve(y_true, y_prob)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5))
    axes[0].plot(fpr, tpr, label=f"ROC-AUC = {metrics['metrics']['roc_auc']:.4f}", linewidth=2)
    axes[0].plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random")
    axes[0].set_title("Test Set ROC Curve")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right")

    axes[1].plot(rec_curve, prec_curve, label=f"PR-AUC = {metrics['metrics']['pr_auc']:.4f}", linewidth=2)
    axes[1].set_title("Test Set Precision-Recall Curve")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(figures_dir / "roc_pr_curves.png", dpi=150)
    plt.close(fig)

    # Error analysis
    analysis_df = test_df.copy()
    analysis_df["y_true"] = y_true
    analysis_df["y_pred"] = y_pred
    analysis_df["uncalibrated_prob_deceptive"] = np.round(y_prob, 4)

    fp_df = analysis_df[(analysis_df["y_true"] == 0) & (analysis_df["y_pred"] == 1)].sort_values(
        "uncalibrated_prob_deceptive", ascending=False
    )
    fn_df = analysis_df[(analysis_df["y_true"] == 1) & (analysis_df["y_pred"] == 0)].sort_values(
        "uncalibrated_prob_deceptive", ascending=True
    )

    def _serialize_errors(sub_df: pd.DataFrame, limit: int = 5) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for _, row in sub_df.head(limit).iterrows():
            rows.append(
                {
                    "review_id": str(row.get("review_id", "")),
                    "polarity": str(row.get("polarity", "")),
                    "word_count": int(row.get("word_count", len(str(row["cleaned_text"]).split()))),
                    "actual_class": LABEL_TO_NAME[int(row["y_true"])],
                    "predicted_class": LABEL_TO_NAME[int(row["y_pred"])],
                    "uncalibrated_prob_deceptive": float(row["uncalibrated_prob_deceptive"]),
                    "excerpt": _truncate_excerpt(str(row["cleaned_text"])),
                }
            )
        return rows

    error_payload = {
        "total_false_positives": int(len(fp_df)),
        "total_false_negatives": int(len(fn_df)),
        "representative_false_positives": _serialize_errors(fp_df),
        "representative_false_negatives": _serialize_errors(fn_df),
        "linguistic_observations": [
            "Bag-of-words/bigram TF-IDF relies on surface lexical cues (e.g., first-person pronouns, generic superlatives, or spatial descriptions) rather than deep semantic coherence.",
            "Truthful reviews that use emphatic praise, dramatic storytelling, or broad hotel-experience wording can resemble crowdsourced deceptive texts (false positives).",
            "Deceptive reviews that mimic factual room/location details or restrain hyperbole can bypass surface n-gram weights (false negatives).",
            "Because Ott v1.4 is a controlled crowdsourced corpus covering 20 Chicago hotels, lexical weights reflect MTurk vs TripAdvisor/travel-site writing styles and do not directly measure real-world Yelp or e-commerce fraud.",
        ],
    }
    error_json_path.write_text(json.dumps(error_payload, indent=2), encoding="utf-8")

    md_lines = [
        "# ReviewTrust Phase 1 — Error Analysis Report",
        "",
        f"- **Test samples:** {metrics['test_samples']}",
        f"- **False positives (Truthful predicted as Deceptive):** {error_payload['total_false_positives']}",
        f"- **False negatives (Deceptive predicted as Truthful):** {error_payload['total_false_negatives']}",
        "",
        "## Representative False Positives",
    ]
    for item in error_payload["representative_false_positives"]:
        md_lines.append(
            f"- `{item['review_id']}` ({item['polarity']}, {item['word_count']} words, "
            f"uncalibrated_prob={item['uncalibrated_prob_deceptive']}): \"{item['excerpt']}\""
        )
    md_lines.extend(["", "## Representative False Negatives"])
    for item in error_payload["representative_false_negatives"]:
        md_lines.append(
            f"- `{item['review_id']}` ({item['polarity']}, {item['word_count']} words, "
            f"uncalibrated_prob={item['uncalibrated_prob_deceptive']}): \"{item['excerpt']}\""
        )
    md_lines.extend(["", "## Interpretation & Model Limitations"])
    for obs in error_payload["linguistic_observations"]:
        md_lines.append(f"- {obs}")

    error_md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate ReviewTrust Phase 1 baseline on test split.")
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument("--test", type=Path, default=TEST_SPLIT_PATH)
    args = parser.parse_args()
    metrics = evaluate_model(model_path=args.model, test_path=args.test)
    print(json.dumps(metrics["metrics"], indent=2))
    print("Confusion Matrix:", metrics["confusion_matrix"]["matrix"])


if __name__ == "__main__":
    main()
