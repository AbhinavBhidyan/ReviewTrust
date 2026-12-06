"""Bulk Review Analysis page supporting CSV upload, built-in demo, and pasted text."""

from __future__ import annotations

import streamlit as st

from app.components.evidence_viewer import render_evidence_packet_details
from app.components.metric_cards import (
    render_domain_shift_banner,
    render_hero_header,
    render_section_header,
)
from app.components.review_tables import filter_results_dataframe, render_filtered_review_table
from app.services.analysis_service import (
    MAX_BULK_REVIEWS,
    build_results_dataframe,
    compute_reviews_fingerprint,
    export_results_to_csv,
    export_results_to_json,
    generate_csv_template,
    get_demo_reviews,
    parse_and_validate_csv,
    parse_pasted_reviews,
    run_bulk_nlp_analysis,
)


def _store_and_run_bulk(
    reviews: list[dict],
    source_type: str,
    source_label: str,
    product_category: str,
) -> None:
    fingerprint = compute_reviews_fingerprint(reviews, product_category)
    with st.spinner(f"Analyzing {len(reviews)} reviews with Phase 1 ML + RoBERTa + MiniLM..."):
        out = run_bulk_nlp_analysis(reviews, product_category=product_category)

    st.session_state["active_source_type"] = source_type
    st.session_state["active_source_label"] = source_label
    st.session_state["active_product_category"] = product_category
    st.session_state["active_reviews"] = reviews
    st.session_state["active_fingerprint"] = fingerprint
    st.session_state["bulk_analysis"] = out
    st.session_state["bulk_explanations"] = {}
    st.session_state["bulk_product_summary"] = None
    st.session_state["bulk_comparative_summary"] = None


def render_bulk_analysis_page() -> None:
    render_hero_header(
        "Bulk Review Analysis",
        f"Upload a CSV, paste multiple reviews, or load the synthetic demonstration batch "
        f"(bounded to {MAX_BULK_REVIEWS} reviews per batch for responsive local CPU inference).",
        eyebrow="Analysis · Batch Processing",
    )

    tab_csv, tab_demo, tab_paste = st.tabs(
        ["Upload CSV", "Built-in Demonstration Batch", "Paste Multiple Reviews"]
    )

    with tab_csv:
        c_up, c_tpl = st.columns([2, 1])
        with c_tpl:
            st.markdown("**CSV Schema**")
            st.caption("Required: `text` (or `review_text`). Optional: `review_id`, `rating` (1–5), `product_category`.")
            st.download_button(
                "Download CSV Template",
                data=generate_csv_template(),
                file_name="reviewtrust_template.csv",
                mime="text/csv",
                width="stretch",
            )
        with c_up:
            uploaded = st.file_uploader("Choose a `.csv` file (max 2 MB)", type=["csv"])
            csv_cat = st.text_input("Default Product Category (fallback)", value="retail_product", key="csv_cat")
            if uploaded is not None and st.button("Validate & Analyze CSV", type="primary"):
                try:
                    records, val_summary = parse_and_validate_csv(
                        uploaded.getvalue(),
                        uploaded.name,
                        default_category=csv_cat.strip() or "retail_product",
                    )
                    effective_cat = (
                        val_summary["categories"][0]
                        if len(val_summary["categories"]) == 1
                        else (csv_cat.strip() or "retail_product")
                    )
                    _store_and_run_bulk(
                        records,
                        source_type="csv",
                        source_label=f"CSV: {uploaded.name}",
                        product_category=effective_cat,
                    )
                    st.success(
                        f"Analyzed {val_summary['valid_rows']} valid rows "
                        f"(skipped {val_summary['skipped_empty_rows']} empty row(s))."
                    )
                except ValueError as exc:
                    st.error(f"CSV Validation Error: {exc}")

    with tab_demo:
        st.write(
            "Load 7 synthetic product reviews demonstrating detailed feedback, promotional wording, "
            "exact duplicates, paraphrases, and rating-sentiment mismatches."
        )
        if st.button("Load & Analyze Built-in Demo Reviews", type="primary", key="bulk_demo_btn"):
            demo = get_demo_reviews()
            _store_and_run_bulk(
                demo,
                source_type="demo",
                source_label="Built-in Synthetic Demo",
                product_category="consumer_electronics_and_appliances",
            )
            st.success("Analyzed 7 synthetic demonstration reviews.")

    with tab_paste:
        pasted_text = st.text_area(
            "Paste one review per line",
            height=140,
            placeholder=(
                "Battery lasts 8 hours cleanly and audio is balanced.\n"
                "Amazing product!!! Must buy!!! Best product ever!!!"
            ),
        )
        paste_cat = st.text_input("Product Category", value="retail_product", key="paste_cat")
        if st.button("Analyze Pasted Reviews", type="primary", key="paste_btn"):
            try:
                records = parse_pasted_reviews(
                    pasted_text,
                    default_category=paste_cat.strip() or "retail_product",
                )
                _store_and_run_bulk(
                    records,
                    source_type="pasted",
                    source_label="Pasted Multi-Review Input",
                    product_category=paste_cat.strip() or "retail_product",
                )
                st.success(f"Analyzed {len(records)} pasted reviews.")
            except ValueError as exc:
                st.error(str(exc))

    bulk = st.session_state.get("bulk_analysis")
    if not bulk:
        st.info("Select an input option above to run batch NLP analysis.")
        return

    render_domain_shift_banner(bulk.get("domain_shift_warning"))

    df = build_results_dataframe(bulk)

    render_section_header("Interactive Review Results")
    f1, f2, f3, f4, f5 = st.columns([2, 1.3, 1.3, 1.2, 1.2])
    with f1:
        search_q = st.text_input("Search text, ID, or signal", value="")
    with f2:
        cls_filter = st.multiselect(
            "Exploratory Class",
            options=["truthful", "deceptive"],
            default=["truthful", "deceptive"],
        )
    with f3:
        sent_filter = st.multiselect(
            "Sentiment",
            options=["positive", "neutral", "negative"],
            default=["positive", "neutral", "negative"],
        )
    with f4:
        rating_filter = st.selectbox(
            "Rating Filter",
            options=["All", "Rated Only", "Unrated Only", "Mismatch Only"],
        )
    with f5:
        only_sim = st.checkbox("Has Similar Matches", value=False)

    filtered_df = filter_results_dataframe(
        df,
        search_query=search_q,
        class_filter=cls_filter,
        sentiment_filter=sent_filter,
        rating_filter=rating_filter,
        only_with_similar=only_sim,
    )
    st.caption(f"Showing {len(filtered_df)} of {len(df)} analyzed reviews.")
    render_filtered_review_table(filtered_df)

    render_section_header("Export Analyzed Results")
    genai_bundle = {
        "explanations": st.session_state.get("bulk_explanations"),
        "product_summary": st.session_state.get("bulk_product_summary"),
        "comparative_summary": st.session_state.get("bulk_comparative_summary"),
    }
    e1, e2 = st.columns(2)
    with e1:
        st.download_button(
            "Download Analyzed Reviews (CSV)",
            data=export_results_to_csv(bulk),
            file_name="reviewtrust_analyzed_reviews.csv",
            mime="text/csv",
            width="stretch",
        )
    with e2:
        st.download_button(
            "Download Full Analysis & Evidence Packets (JSON)",
            data=export_results_to_json(bulk, genai_bundle=genai_bundle),
            file_name="reviewtrust_full_analysis.json",
            mime="application/json",
            width="stretch",
        )

    render_section_header("Expandable Evidence Inspector")
    packets_by_id = {p["review_id"]: p for p in bulk.get("evidence_packets", [])}
    for rid in filtered_df["review_id"].tolist():
        pkt = packets_by_id.get(rid)
        if pkt:
            label = (
                f"{rid} · class={pkt['fraud_risk']['predicted_class']} "
                f"({pkt['fraud_risk']['score']:.3f}) · sentiment={pkt['sentiment']['label']}"
            )
            with st.expander(label, expanded=False):
                render_evidence_packet_details(pkt)


render_bulk_analysis_page()
