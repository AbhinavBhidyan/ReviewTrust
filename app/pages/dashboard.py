"""Main Dashboard page for ReviewTrust."""

from __future__ import annotations

import streamlit as st

from app.components.charts import (
    build_classification_chart,
    build_rating_distribution_chart,
    build_review_length_chart,
    build_sentiment_chart,
    build_similarity_distribution_chart,
    render_plotly_chart,
)
from app.components.metric_cards import (
    render_domain_shift_banner,
    render_hero_header,
    render_kpi_card,
    render_section_header,
)
from app.services.analysis_service import (
    build_results_dataframe,
    compute_reviews_fingerprint,
    get_demo_reviews,
    get_gemini_status,
    run_bulk_nlp_analysis,
)


def render_dashboard_page() -> None:
    render_hero_header(
        "ReviewTrust",
        "AI-Powered Product Review Fraud Detection & Trust Analysis Platform — "
        "Combining classical ML risk scoring, RoBERTa sentiment, MiniLM semantic similarity, "
        "linguistic heuristics, and citation-verified Gemini explanations.",
        eyebrow="Overview · Trust Analytics",
    )

    bulk = st.session_state.get("bulk_analysis")
    gemini_info = get_gemini_status()

    if bulk is None:
        st.info(
            "No review batch has been analyzed in this session yet. Load the built-in synthetic "
            "demonstration dataset below, or open **Single Review** or **Bulk Analysis** to evaluate your own reviews."
        )
        col_btn, col_info = st.columns([1, 2])
        with col_btn:
            if st.button("Load & Analyze Demo Dataset", type="primary", width="stretch"):
                demo_reviews = get_demo_reviews()
                cat = "consumer_electronics_and_appliances"
                with st.spinner("Running Phase 1 & Phase 2 NLP pipeline on demonstration reviews..."):
                    out = run_bulk_nlp_analysis(demo_reviews, product_category=cat)
                st.session_state["active_source_type"] = "demo"
                st.session_state["active_source_label"] = "Built-in Synthetic Demo"
                st.session_state["active_product_category"] = cat
                st.session_state["active_reviews"] = demo_reviews
                st.session_state["active_fingerprint"] = compute_reviews_fingerprint(demo_reviews, cat)
                st.session_state["bulk_analysis"] = out
                st.session_state["bulk_explanations"] = {}
                st.session_state["bulk_product_summary"] = None
                st.session_state["bulk_comparative_summary"] = None
                st.rerun()
        with col_info:
            st.caption(
                "Includes 7 synthetic product reviews illustrating detailed feedback, promotional wording, "
                "exact duplicates, paraphrases, and rating-sentiment mismatches."
            )

        render_section_header("Workspace Readiness")
        c1, c2, c3 = st.columns(3)
        with c1:
            render_kpi_card("Total Reviews Analyzed", "—", "Run an analysis to populate metrics")
        with c2:
            render_kpi_card(
                "Gemini Status",
                "Ready" if gemini_info["configured"] else "NLP-Only",
                gemini_info["model"] or "GEMINI_API_KEY not configured",
            )
        with c3:
            render_kpi_card("Phase 1 Baseline", "Ott Corpus", "See Model Evaluation for test metrics")
        return

    render_domain_shift_banner(bulk.get("domain_shift_warning"))

    df = build_results_dataframe(bulk)
    sim_report = bulk.get("similarity_report", {})
    total_n = len(df)
    flagged_n = int((df["predicted_class"] == "deceptive").sum())
    pos_n = int((df["sentiment"] == "positive").sum())
    neg_n = int((df["sentiment"] == "negative").sum())
    sim_pairs_n = len(sim_report.get("pairs", []))
    exact_dupes_n = len(sim_report.get("exact_duplicates", []))

    has_genai = bool(
        st.session_state.get("bulk_explanations")
        or st.session_state.get("bulk_product_summary")
        or st.session_state.get("bulk_comparative_summary")
    )
    if has_genai:
        genai_state = "Generated"
        genai_help = gemini_info["model"] or "Session insights ready"
    elif gemini_info["configured"]:
        genai_state = "Ready"
        genai_help = f"{gemini_info['model']} · Run in GenAI Insights"
    else:
        genai_state = "NLP-Only"
        genai_help = "GEMINI_API_KEY not set"

    render_section_header("Session Summary Metrics")
    row1 = st.columns(3)
    with row1[0]:
        render_kpi_card("Total Analyzed", total_n, st.session_state.get("active_source_label", ""))
    with row1[1]:
        render_kpi_card("Flagged (Inspect)", flagged_n, "Exploratory Phase 1 class")
    with row1[2]:
        render_kpi_card("Similar Pairs", sim_pairs_n, f"{exact_dupes_n} exact duplicate(s)")

    row2 = st.columns(3)
    with row2[0]:
        render_kpi_card("Positive Reviews", pos_n, "RoBERTa sentiment")
    with row2[1]:
        render_kpi_card("Negative Reviews", neg_n, "RoBERTa sentiment")
    with row2[2]:
        render_kpi_card("Gemini Status", genai_state, genai_help)

    render_section_header("Interactive Analytics")
    r1c1, r1c2 = st.columns(2)
    with r1c1:
        render_plotly_chart(build_sentiment_chart(df))
    with r1c2:
        render_plotly_chart(build_classification_chart(df))

    r2c1, r2c2 = st.columns(2)
    rating_fig = build_rating_distribution_chart(df)
    with r2c1:
        render_plotly_chart(build_similarity_distribution_chart(sim_report))
    with r2c2:
        if rating_fig is not None:
            render_plotly_chart(rating_fig)
        else:
            render_plotly_chart(build_review_length_chart(df))

    if rating_fig is not None:
        render_plotly_chart(build_review_length_chart(df))

    timings = bulk.get("timings_ms", {})
    st.caption(
        f"Source: `{st.session_state.get('active_source_type')}` · "
        f"Category: `{bulk.get('product_category')}` · "
        f"Phase 1+2 runtime: `{timings.get('total_analysis_ms', 0):.1f} ms`"
    )


render_dashboard_page()
