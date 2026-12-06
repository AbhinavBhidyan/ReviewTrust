"""Gemini GenAI Insights page (Explanations, Product Summary, Comparative Summary)."""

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
    run_genai_comparison,
    run_genai_explanation,
    run_genai_summary,
)


def _render_product_summary_block(summary: dict, verification: dict | None, title: str) -> None:
    render_section_header(title)
    is_ver = bool(verification and verification.get("is_verified"))
    if not is_ver:
        st.error(
            "Product summary failed citation verification and cannot be shown as verified. "
            f"Errors: {verification.get('errors') if verification else 'Missing report'}"
        )
        return

    st.success("Citation & numerical verification passed.")
    st.write(summary["overall_summary"])

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Frequently Mentioned Strengths**")
        if summary.get("strengths"):
            for item in summary["strengths"]:
                st.write(f"- {item['statement']} *(Citations: {', '.join(item['evidence_ids'])})*")
        else:
            st.caption("No recurring strengths reported.")

    with c2:
        st.markdown("**Frequently Mentioned Weaknesses**")
        if summary.get("weaknesses"):
            for item in summary["weaknesses"]:
                st.write(f"- {item['statement']} *(Citations: {', '.join(item['evidence_ids'])})*")
        else:
            st.caption("No recurring weaknesses reported.")

    if summary.get("common_aspects"):
        st.markdown("**Common Product Aspects**")
        for asp in summary["common_aspects"]:
            st.write(
                f"- **{asp['aspect']}:** {asp['summary']} "
                f"*(Citations: {', '.join(asp['evidence_ids'])})*"
            )

    if summary.get("contradictory_feedback"):
        st.markdown("**Mixed or Contradictory Feedback**")
        for item in summary["contradictory_feedback"]:
            st.write(f"- {item['statement']} *(Citations: {', '.join(item['evidence_ids'])})*")

    if summary.get("limitations"):
        with st.expander("Summary Limitations & Provenance", expanded=False):
            for lim in summary["limitations"]:
                st.write(f"- {lim}")
            if summary.get("provenance"):
                st.json(summary["provenance"])


def render_genai_insights_page() -> None:
    render_hero_header(
        "Gemini GenAI Insights",
        "Generate citation-verified review explanations, product summaries, and experimental "
        "comparative summaries on demand. API calls are triggered strictly by explicit button clicks.",
        eyebrow="Analysis · Generative AI",
    )

    gemini_info = get_gemini_status()
    bulk = st.session_state.get("bulk_analysis")

    c_toggle, c_status, c_tokens = st.columns([1.1, 1.3, 1.3])
    with c_toggle:
        genai_enabled = st.toggle(
            "Enable Gemini GenAI Controls",
            value=bool(st.session_state.get("genai_enabled", True)),
            key="genai_toggle_widget",
        )
        st.session_state["genai_enabled"] = genai_enabled
    with c_status:
        render_kpi_card(
            "Gemini Status",
            "Ready" if gemini_info["configured"] else "NLP-Only",
            gemini_info["model"] or "GEMINI_API_KEY missing",
        )
    with c_tokens:
        usage = st.session_state.get("session_token_usage", {})
        render_kpi_card(
            "Session Usage",
            f"{usage.get('requests_made', 0)} calls",
            f"{usage.get('cache_hits', 0)} cached · {usage.get('total_tokens', 0)} tokens",
        )

    if not gemini_info["configured"]:
        st.warning(
            "Gemini API key is not configured. Phase 1 & Phase 2 NLP analysis and Evidence Packets "
            "remain available; configure `GEMINI_API_KEY` in `.env` to unlock live Gemini insights."
        )

    if not bulk:
        st.info("No active review batch loaded. Load the demo batch or upload a CSV in **Bulk Analysis** first.")
        return

    render_domain_shift_banner(bulk.get("domain_shift_warning"))

    packets = bulk.get("evidence_packets", [])
    packets_by_id = {p["review_id"]: p for p in packets}
    category = bulk.get("product_category", "retail_product")

    tab_exp, tab_sum, tab_comp = st.tabs(
        [
            "Feature A: Review Explanations",
            "Feature B: Product Summary",
            "Feature C: Comparative Summary (Experimental)",
        ]
    )

    with tab_exp:
        selected_id = st.selectbox("Select Review ID", options=list(packets_by_id.keys()))
        selected_pkt = packets_by_id[selected_id]

        with st.expander("Inspect Input Evidence Packet", expanded=False):
            render_evidence_packet_details(selected_pkt)

        disabled_reason = not (genai_enabled and gemini_info["configured"])
        if st.button(
            f"Generate Grounded Explanation for {selected_id}",
            type="primary",
            disabled=disabled_reason,
            key="btn_gen_exp",
        ):
            with st.spinner(f"Generating & verifying explanation for {selected_id}..."):
                res = run_genai_explanation(selected_pkt)
            st.session_state["bulk_explanations"][selected_id] = res
            accumulate_session_usage(st.session_state, res.get("usage"))

        stored_exp = st.session_state.get("bulk_explanations", {}).get(selected_id)
        if stored_exp:
            if stored_exp["status"] == "success":
                render_genai_explanation_card(stored_exp["explanation"], stored_exp["verification"])
                if stored_exp.get("usage"):
                    u = stored_exp["usage"]
                    st.caption(
                        f"Call stats — API requests: `{u.get('requests_made', 0)}` · "
                        f"Cache hits: `{u.get('cache_hits', 0)}` · Tokens: `{u.get('total_tokens', 0)}`"
                    )
            else:
                st.error(f"Explanation error: {stored_exp['error']}")
        else:
            st.caption("Click the button above to generate a citation-verified explanation for this review.")

    with tab_sum:
        st.caption(
            f"Summarizes up to 25 representative Evidence Packets across {len(packets)} total reviews."
        )
        if st.button(
            "Generate Product Review Summary",
            type="primary",
            disabled=not (genai_enabled and gemini_info["configured"]),
            key="btn_gen_sum",
        ):
            with st.spinner("Generating & verifying product-level summary..."):
                sum_res = run_genai_summary(packets, product_category=category)
            st.session_state["bulk_product_summary"] = sum_res
            accumulate_session_usage(st.session_state, sum_res.get("usage"))

        stored_sum = st.session_state.get("bulk_product_summary")
        if stored_sum:
            if stored_sum["status"] == "success":
                _render_product_summary_block(
                    stored_sum["summary"],
                    stored_sum["verification"],
                    "Product Review Summary",
                )
                if stored_sum.get("usage"):
                    u = stored_sum["usage"]
                    st.caption(
                        f"Call stats — API requests: `{u.get('requests_made', 0)}` · "
                        f"Cache hits: `{u.get('cache_hits', 0)}` · Tokens: `{u.get('total_tokens', 0)}`"
                    )
            else:
                st.error(f"Product summary error: {stored_sum['error']}")

    with tab_comp:
        st.info(
            "**Experimental High-Risk Review Exclusion:** Filters reviews using an exploratory "
            "hotel-trained threshold plus optional exact-duplicate exclusion. Excluded reviews are "
            "**not** confirmed fake reviews."
        )
        c_th, c_dup = st.columns(2)
        with c_th:
            score_thresh = st.slider(
                "Experimental Uncalibrated Score Threshold",
                min_value=0.30,
                max_value=0.90,
                value=0.50,
                step=0.05,
            )
        with c_dup:
            excl_dupes = st.checkbox("Exclude exact textual duplicate matches", value=True)

        if st.button(
            "Generate Comparative Summary",
            type="primary",
            disabled=not (genai_enabled and gemini_info["configured"]),
            key="btn_gen_comp",
        ):
            with st.spinner("Generating & verifying comparative summary (All vs. Experimental Filter)..."):
                comp_res = run_genai_comparison(
                    packets,
                    product_category=category,
                    score_threshold=float(score_thresh),
                    exclude_exact_duplicates=excl_dupes,
                )
            st.session_state["bulk_comparative_summary"] = comp_res
            accumulate_session_usage(st.session_state, comp_res.get("usage"))

        stored_comp = st.session_state.get("bulk_comparative_summary")
        if stored_comp:
            if stored_comp["status"] != "success":
                st.error(f"Comparative summary error: {stored_comp['error']}")
            else:
                comp = stored_comp["comparison"]
                ver = stored_comp["verification"]
                if comp.get("status") == "insufficient_evidence":
                    st.warning(comp["message"])
                    st.write("**Excluded Reviews:**", comp.get("excluded_reviews", []))
                else:
                    st.write(f"**Exclusion Rule:** {comp['exclusion_rule_description']}")
                    st.write(f"**Excluded Review IDs:** `{comp.get('excluded_review_ids', [])}`")
                    for item in comp.get("excluded_details", []):
                        st.caption(f"- `{item['review_id']}`: {', '.join(item['reasons'])}")

                    st.markdown("**Key Differences Observed**")
                    for diff in comp.get("key_differences", []):
                        st.write(f"- {diff}")

                    col_a, col_b = st.columns(2)
                    with col_a:
                        _render_product_summary_block(
                            comp["summary_a_all_reviews"],
                            ver.get("summary_a_verification") if ver else None,
                            "Summary A — All Reviews",
                        )
                    with col_b:
                        _render_product_summary_block(
                            comp["summary_b_filtered_reviews"],
                            ver.get("summary_b_verification") if ver else None,
                            "Summary B — Post Experimental Exclusion",
                        )


render_genai_insights_page()
