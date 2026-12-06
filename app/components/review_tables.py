"""Interactive filterable review tables for Bulk Analysis and Similarity Explorer."""

from __future__ import annotations

import pandas as pd
import streamlit as st


def filter_results_dataframe(
    df: pd.DataFrame,
    search_query: str = "",
    class_filter: list[str] | None = None,
    sentiment_filter: list[str] | None = None,
    rating_filter: str = "All",
    only_with_similar: bool = False,
) -> pd.DataFrame:
    """Filter analyzed review DataFrame deterministically by search and facet controls."""
    filtered = df.copy()
    if search_query and search_query.strip():
        q = search_query.strip().lower()
        mask = (
            filtered["review_id"].astype(str).str.lower().str.contains(q, regex=False)
            | filtered["text"].astype(str).str.lower().str.contains(q, regex=False)
            | filtered["signals"].astype(str).str.lower().str.contains(q, regex=False)
        )
        filtered = filtered[mask]

    if class_filter:
        filtered = filtered[filtered["predicted_class"].isin(class_filter)]

    if sentiment_filter:
        filtered = filtered[filtered["sentiment"].isin(sentiment_filter)]

    if rating_filter == "Rated Only":
        filtered = filtered[filtered["rating"].notna()]
    elif rating_filter == "Unrated Only":
        filtered = filtered[filtered["rating"].isna()]
    elif rating_filter == "Mismatch Only":
        filtered = filtered[filtered["mismatch_detected"] == True]  # noqa: E712

    if only_with_similar:
        filtered = filtered[filtered["similar_matches"] > 0]

    return filtered.reset_index(drop=True)


def render_filtered_review_table(df: pd.DataFrame) -> None:
    """Render clean read-only interactive dataframe with formatted columns."""
    if df.empty:
        st.info("No reviews match the selected filters.")
        return

    display_cols = [
        "review_id",
        "predicted_class",
        "uncalibrated_score",
        "sentiment",
        "sentiment_confidence",
        "rating",
        "mismatch_detected",
        "risk_signal_count",
        "similar_matches",
        "max_similarity",
        "text",
    ]
    st.dataframe(
        df[display_cols],
        width="stretch",
        hide_index=True,
        column_config={
            "review_id": "Review ID",
            "predicted_class": "Exploratory Class",
            "uncalibrated_score": st.column_config.NumberColumn("Uncalibrated Score", format="%.4f"),
            "sentiment": "Sentiment",
            "sentiment_confidence": st.column_config.NumberColumn("Sent. Conf.", format="%.4f"),
            "rating": st.column_config.NumberColumn("Rating", format="%.1f"),
            "mismatch_detected": "Rating Mismatch",
            "risk_signal_count": "Risk Signals",
            "similar_matches": "Similar Matches",
            "max_similarity": st.column_config.NumberColumn("Max Sim.", format="%.4f"),
            "text": st.column_config.TextColumn("Review Text", width="large"),
        },
    )
