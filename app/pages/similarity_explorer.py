"""Semantic Similarity Explorer page."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.components.charts import (
    build_similarity_distribution_chart,
    build_similarity_heatmap,
    render_plotly_chart,
)
from app.components.metric_cards import (
    render_domain_shift_banner,
    render_hero_header,
    render_kpi_card,
    render_section_header,
)
from app.services.analysis_service import MAX_HEATMAP_REVIEWS


def render_similarity_explorer_page() -> None:
    render_hero_header(
        "Semantic Similarity Explorer",
        "Inspect exact duplicates, near-duplicates, and potential paraphrases detected by "
        "Sentence Transformers (all-MiniLM-L6-v2). Self-comparisons are strictly excluded.",
        eyebrow="Analysis · Semantic Similarity",
    )

    bulk = st.session_state.get("bulk_analysis")
    if not bulk:
        st.info("No batch is currently loaded. Load the demo batch or upload reviews on **Bulk Analysis** first.")
        return

    sim_report = bulk.get("similarity_report", {})
    pairs = sim_report.get("pairs", [])
    exact_dupes = sim_report.get("exact_duplicates", [])
    paraphrases = sim_report.get("potential_paraphrases", [])
    reviews = st.session_state.get("active_reviews", [])

    render_domain_shift_banner(
        "High semantic similarity or paraphrased wording is an exploratory grouping signal and "
        "is not proof of coordinated review fraud. Display bands (0.70–0.85 moderate, 0.85–0.95 high, "
        "0.95–1.00 very high) are provisional thresholds."
    )

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Reviews Compared", sim_report.get("total_reviews", 0), "all-MiniLM-L6-v2")
    with k2:
        render_kpi_card("Pairs >= 70%", len(pairs), "Self-comparisons excluded")
    with k3:
        render_kpi_card("Exact Duplicates", len(exact_dupes), "100% / normalized match")
    with k4:
        render_kpi_card("Potential Paraphrases", len(paraphrases), "Similarity >= 85% (non-exact)")

    if not pairs:
        st.info("No review pairs exceeded the 0.70 similarity threshold in the current batch.")
        return

    render_section_header("Detected Similar Pairs")
    pairs_df = pd.DataFrame(pairs)[
        [
            "review_id_a",
            "review_id_b",
            "similarity_percent",
            "category",
            "is_exact_duplicate",
            "is_potential_paraphrase",
            "snippet_a",
            "snippet_b",
        ]
    ]

    pair_filter = st.radio(
        "Filter Pair Type",
        options=["All Similar Pairs (>= 70%)", "Exact Duplicates Only", "Potential Paraphrases Only"],
        horizontal=True,
    )
    if pair_filter == "Exact Duplicates Only":
        view_df = pairs_df[pairs_df["is_exact_duplicate"]]
    elif pair_filter == "Potential Paraphrases Only":
        view_df = pairs_df[pairs_df["is_potential_paraphrase"]]
    else:
        view_df = pairs_df

    st.dataframe(
        view_df,
        width="stretch",
        hide_index=True,
        column_config={
            "review_id_a": "Review A",
            "review_id_b": "Review B",
            "similarity_percent": st.column_config.NumberColumn("Similarity (%)", format="%.2f%%"),
            "category": "Band",
            "is_exact_duplicate": "Exact Duplicate",
            "is_potential_paraphrase": "Potential Paraphrase",
            "snippet_a": "Snippet A",
            "snippet_b": "Snippet B",
        },
    )

    render_section_header("Side-by-Side Pair Inspector")
    text_by_id = {str(r["review_id"]): str(r["text"]) for r in reviews}
    pair_labels = [
        f"{p['review_id_a']} ↔ {p['review_id_b']} ({p['similarity_percent']:.2f}% · {p['category']})"
        for p in pairs
    ]
    selected_idx = st.selectbox(
        "Select a review pair to inspect in full",
        options=range(len(pair_labels)),
        format_func=lambda i: pair_labels[i],
    )
    chosen = pairs[int(selected_idx)]
    c_a, c_b = st.columns(2)
    with c_a:
        st.markdown(f"**{chosen['review_id_a']}**")
        st.text(text_by_id.get(chosen["review_id_a"], chosen["snippet_a"]))
    with c_b:
        st.markdown(f"**{chosen['review_id_b']}**")
        st.text(text_by_id.get(chosen["review_id_b"], chosen["snippet_b"]))

    render_section_header("Similarity Visualizations")
    render_plotly_chart(build_similarity_distribution_chart(sim_report))

    if 2 <= len(reviews) <= MAX_HEATMAP_REVIEWS:
        render_plotly_chart(build_similarity_heatmap(reviews, sim_report))
    elif len(reviews) > MAX_HEATMAP_REVIEWS:
        st.caption(
            f"Pairwise heatmap hidden for batches larger than {MAX_HEATMAP_REVIEWS} reviews "
            f"(current batch: {len(reviews)}) to preserve readability."
        )


render_similarity_explorer_page()
