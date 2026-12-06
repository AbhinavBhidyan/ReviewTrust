"""Phase 1 Model Evaluation & Academic Methodology page."""

from __future__ import annotations

import streamlit as st

from app.components.charts import build_confusion_matrix_chart, render_plotly_chart
from app.components.metric_cards import (
    render_domain_shift_banner,
    render_hero_header,
    render_kpi_card,
    render_section_header,
)
from app.services.analysis_service import load_phase1_evaluation_artifacts


def render_model_evaluation_page() -> None:
    render_hero_header(
        "Phase 1 Model Evaluation",
        "Held-out test metrics, dataset provenance, confusion matrix, and methodological limitations "
        "loaded dynamically from Phase 1 evaluation artifacts.",
        eyebrow="Validation · Classical ML Baseline",
    )

    artifacts = load_phase1_evaluation_artifacts()
    if not artifacts.get("available"):
        st.error(
            "Phase 1 evaluation artifacts are missing and cannot be displayed. "
            f"Missing files: {artifacts.get('missing_files')}. "
            "Run `python main.py --stage all` to generate Phase 1 artifacts."
        )
        return

    render_domain_shift_banner(
        "These evaluation results apply to the Ott hotel-review dataset and do not establish "
        "equivalent performance on general e-commerce product reviews."
    )

    eval_m = artifacts["evaluation_metrics"]
    m = eval_m["metrics"]
    cm = eval_m["confusion_matrix"]
    model_meta = artifacts["model_metadata"]
    split_meta = artifacts["split_metadata"]
    eda = artifacts["eda_summary"]
    ds_meta = artifacts.get("dataset_metadata", {})

    render_section_header("Held-Out Test Metrics (Ott Corpus)")
    r1 = st.columns(3)
    with r1[0]:
        render_kpi_card("Test Accuracy", f"{m['accuracy']:.4f}", f"n = {eval_m['test_samples']} reviews")
    with r1[1]:
        render_kpi_card("Precision (Deceptive)", f"{m['precision_deceptive']:.4f}", "Positive class = 1")
    with r1[2]:
        render_kpi_card("Recall (Deceptive)", f"{m['recall_deceptive']:.4f}", "Positive class = 1")

    r2 = st.columns(3)
    with r2[0]:
        render_kpi_card("F1-Score (Deceptive)", f"{m['f1_deceptive']:.4f}", f"Macro F1: {m['macro_f1']:.4f}")
    with r2[1]:
        render_kpi_card("ROC-AUC", f"{m['roc_auc']:.4f}", "Held-out test split")
    with r2[2]:
        render_kpi_card("PR-AUC", f"{m['pr_auc']:.4f}", "Average precision")

    render_section_header("Confusion Matrix & Classification Report")
    c_cm, c_rep = st.columns([1.05, 1.25])
    with c_cm:
        render_plotly_chart(build_confusion_matrix_chart(cm["matrix"]))
    with c_rep:
        st.markdown("**Per-Class Classification Report**")
        st.dataframe(artifacts["classification_report_df"], width="stretch")
        st.caption(
            f"Model ID: `{eval_m['model_id']}` · Candidate: `{eval_m['selected_candidate']}` · "
            f"Calibration: `{eval_m['calibration_status']}`"
        )

    render_section_header("Dataset & Leakage-Aware Split Methodology")
    c_ds, c_sp = st.columns(2)
    with c_ds:
        st.write(f"**Dataset:** {ds_meta.get('dataset_name', 'Ott Deceptive Opinion Spam Corpus v1.4')}")
        st.write(f"**License:** {ds_meta.get('license', 'CC BY-NC-SA 3.0')}")
        st.write(
            f"**Records:** {eda.get('raw_records')} raw → {eda.get('clean_deduplicated_records')} clean "
            f"({eda.get('exact_duplicates_detected')} exact duplicates separated)"
        )
        st.write(f"**Clean Class Distribution:** {eda.get('class_distribution_clean')}")
        st.caption(eval_m["positive_class_definition"]["interpretation"])

    with c_sp:
        counts = split_meta.get("counts", {})
        leak = split_meta.get("leakage_checks", {})
        st.write(f"**Split Strategy:** `{split_meta.get('split_strategy')}` (seed `{split_meta.get('random_seed')}`)")
        st.write(
            f"**Partition Sizes:** Train `{counts.get('train')}` · "
            f"Validation `{counts.get('val')}` · Test `{counts.get('test')}`"
        )
        st.write(
            f"**Leakage Audit:** Group overlap `{leak.get('group_overlap')}`, "
            f"Exact text overlap `{leak.get('exact_text_overlap')}`"
        )
        st.caption(split_meta.get("limitations", ""))

    figures = artifacts.get("figures", {})
    if figures:
        render_section_header("Saved Phase 1 Evaluation & EDA Figures")
        fig_cols = st.columns(2)
        ordered_figs = [
            ("roc_pr_curves", "ROC & Precision-Recall Curves (Test Split)"),
            ("test_class_distribution", "Test Split Class Distribution (Actual vs Predicted)"),
            ("class_distribution", "Clean Dataset Class & Polarity Distribution"),
            ("review_length_distribution", "Clean Dataset Review Length Distribution"),
        ]
        slot = 0
        for key, caption in ordered_figs:
            if key in figures:
                with fig_cols[slot % 2]:
                    st.image(str(figures[key]), caption=caption, width="stretch")
                slot += 1

    if artifacts.get("error_analysis_md"):
        with st.expander("Phase 1 Error Analysis Report", expanded=False):
            st.markdown(artifacts["error_analysis_md"])

    with st.expander("Model Configuration & Candidate Comparison Metadata", expanded=False):
        st.json(model_meta)


render_model_evaluation_page()
