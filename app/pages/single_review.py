"""Interactive Single Review Analyzer page."""

from __future__ import annotations

import streamlit as st

from app.components.evidence_viewer import render_evidence_packet_details, render_genai_explanation_card
from app.components.metric_cards import (
    render_domain_shift_banner,
    render_hero_header,
    render_kpi_card,
    render_section_header,
)
from app.services.analysis_service import (
    accumulate_session_usage,
    get_gemini_status,
    run_genai_explanation,
    run_single_review_analysis,
)


def render_single_review_page() -> None:
    render_hero_header(
        "Single Review Analyzer",
        "Inspect an individual review across the Phase 1 classifier, RoBERTa sentiment, "
        "linguistic heuristics, rating consistency, optional collection similarity, and Gemini explanation.",
        eyebrow="Analysis · Single Review",
    )

    active_batch = st.session_state.get("active_reviews", [])
    gemini_info = get_gemini_status()

    with st.form("single_review_form"):
        review_text = st.text_area(
            "Product Review Text",
            height=120,
            placeholder="Paste or type a product review to evaluate...",
            value=(
                "Battery lasts around 9 hours on my commute and call audio is crisp, "
                "though the plastic hinge feels slightly stiff out of the box."
            ),
        )
        c1, c2, c3 = st.columns([1, 1, 1])
        with c1:
            include_rating = st.checkbox("Include star rating", value=True)
            rating_val = st.slider("Star Rating (1–5)", min_value=1, max_value=5, value=4, disabled=not include_rating)
        with c2:
            product_category = st.text_input("Product Category", value="consumer_electronics")
        with c3:
            compare_with_batch = st.checkbox(
                f"Compare against active batch ({len(active_batch)} reviews)",
                value=False,
                disabled=len(active_batch) == 0,
            )

        submitted = st.form_submit_button("Analyze Review", type="primary")

    if submitted:
        if not review_text or not review_text.strip():
            st.error("Please enter non-empty review text before running analysis.")
        else:
            ref_list = active_batch if (compare_with_batch and active_batch) else None
            with st.spinner("Running Phase 1 ML & Phase 2 NLP analysis..."):
                out = run_single_review_analysis(
                    text=review_text,
                    rating=float(rating_val) if include_rating else None,
                    product_category=product_category.strip() or "retail_product",
                    reference_reviews=ref_list,
                )
            st.session_state["single_analysis"] = out
            st.session_state["single_genai_explanation"] = None

    single = st.session_state.get("single_analysis")
    if not single:
        st.info("Submit a review above to inspect ML, NLP, and evidence outputs.")
        return

    result = single["result"]
    packet = single["evidence_packet"]
    fraud = result["fraud_risk"]
    sent = result["sentiment"]
    rating_c = result["rating_consistency"]

    render_domain_shift_banner(single.get("domain_shift_warning"))

    render_section_header("Review Assessment Overview")
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card(
            "Phase 1 Class",
            fraud["predicted_class"].title(),
            fraud["model_id"],
        )
    with k2:
        render_kpi_card(
            "Uncalibrated Score",
            f"{fraud['uncalibrated_deceptive_probability']:.4f}",
            "Raw LogisticRegression score",
        )
    with k3:
        render_kpi_card(
            "Sentiment",
            sent["sentiment"].title(),
            f"Confidence: {sent['confidence']:.4f}",
        )
    with k4:
        sim_display = (
            f"{len(result['similar_reviews'])} match(es)"
            if single["similarity_evaluated"]
            else "Not evaluated"
        )
        render_kpi_card("Similarity", sim_display, single["similarity_note"])

    render_section_header("Detailed Signal Breakdown")
    if not single["similarity_evaluated"]:
        st.info(f"**Semantic Similarity:** {single['similarity_note']}")

    st.write(
        f"**Rating–Sentiment Consistency:** `{rating_c['status']}` — {rating_c['explanation']}"
    )
    st.caption(rating_c.get("caveat", ""))

    render_evidence_packet_details(packet)

    render_section_header("Evidence-Grounded Gemini Explanation")
    if not st.session_state.get("genai_enabled", True):
        st.info("GenAI is toggled off in GenAI Insights. You can still trigger an explicit explanation below.")

    if not gemini_info["configured"]:
        st.warning(
            "Gemini API key is not configured (`GEMINI_API_KEY` missing). "
            "Phase 1 & Phase 2 NLP analysis remains fully operational in NLP-only mode."
        )
    else:
        if st.button("Generate Gemini Explanation", type="primary", key="single_gen_btn"):
            with st.spinner(f"Calling {gemini_info['model']} and verifying citations..."):
                gen_out = run_genai_explanation(packet)
            st.session_state["single_genai_explanation"] = gen_out
            accumulate_session_usage(st.session_state, gen_out.get("usage"))

    gen_res = st.session_state.get("single_genai_explanation")
    if gen_res:
        if gen_res["status"] == "success":
            render_genai_explanation_card(gen_res["explanation"], gen_res["verification"])
            if gen_res.get("usage"):
                u = gen_res["usage"]
                st.caption(
                    f"API calls: `{u.get('requests_made', 0)}` · Cache hits: `{u.get('cache_hits', 0)}` · "
                    f"Tokens: `{u.get('total_tokens', 0)}`"
                )
        else:
            st.error(f"Gemini explanation failed: {gen_res['error']}")


render_single_review_page()
