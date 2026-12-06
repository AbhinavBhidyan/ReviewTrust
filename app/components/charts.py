"""Standardized interactive Plotly visualization builders for ReviewTrust Phase 4."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PLOTLY_DISPLAY_CONFIG: dict[str, Any] = {"displayModeBar": False, "responsive": True}


def render_plotly_chart(fig: go.Figure) -> None:
    """Render a standardized Plotly chart with unnecessary toolbar controls hidden."""
    st.plotly_chart(fig, width="stretch", config=PLOTLY_DISPLAY_CONFIG)


def _apply_clean_layout(
    fig: go.Figure,
    title: str,
    x_title: str = "",
    y_title: str = "",
    height: int = 320,
) -> go.Figure:
    fig.update_layout(
        title=dict(text=title, font=dict(size=14, color="#0F172A"), x=0.01, xanchor="left"),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font=dict(family="Inter, -apple-system, sans-serif", color="#334155", size=12),
        margin=dict(l=16, r=16, t=44, b=28),
        height=height,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0, title=None),
    )
    fig.update_xaxes(
        title_text=x_title,
        showgrid=False,
        linecolor="#CBD5E1",
        automargin=True,
        tickfont=dict(size=11, color="#475569"),
    )
    fig.update_yaxes(
        title_text=y_title,
        gridcolor="#F1F5F9",
        linecolor="#CBD5E1",
        automargin=True,
        tickfont=dict(size=11, color="#475569"),
    )
    return fig


def build_sentiment_chart(df: pd.DataFrame) -> go.Figure:
    """Bar chart of transformer sentiment counts."""
    counts = (
        df["sentiment"]
        .value_counts()
        .reindex(["positive", "neutral", "negative"], fill_value=0)
        .reset_index()
    )
    counts.columns = ["sentiment", "count"]
    color_map = {"positive": "#0F766E", "neutral": "#64748B", "negative": "#DC2626"}
    fig = px.bar(
        counts,
        x="sentiment",
        y="count",
        color="sentiment",
        color_discrete_map=color_map,
        text="count",
    )
    fig.update_traces(textposition="outside", cliponaxis=False, showlegend=False)
    return _apply_clean_layout(fig, "Transformer Sentiment Distribution", x_title="Sentiment", y_title="Reviews")


def build_classification_chart(df: pd.DataFrame) -> go.Figure:
    """Bar chart of Phase 1 exploratory classification counts."""
    counts = (
        df["predicted_class"]
        .value_counts()
        .reindex(["truthful", "deceptive"], fill_value=0)
        .reset_index()
    )
    counts.columns = ["predicted_class", "count"]
    color_map = {"truthful": "#0369A1", "deceptive": "#D97706"}
    fig = px.bar(
        counts,
        x="predicted_class",
        y="count",
        color="predicted_class",
        color_discrete_map=color_map,
        text="count",
    )
    fig.update_traces(textposition="outside", cliponaxis=False, showlegend=False)
    return _apply_clean_layout(
        fig,
        "Exploratory Phase 1 Class Distribution",
        x_title="Predicted Class (Hotel-Trained)",
        y_title="Reviews",
    )


def build_similarity_distribution_chart(similarity_report: dict[str, Any]) -> go.Figure:
    """Bar breakdown of pairwise similarity pairs above display threshold."""
    pairs = similarity_report.get("pairs", [])
    if not pairs:
        fig = go.Figure()
        fig.add_annotation(
            text="No review pairs exceeded the 0.70 similarity threshold.",
            xref="paper",
            yref="paper",
            x=0.5,
            y=0.5,
            showarrow=False,
            font=dict(size=12, color="#64748B"),
        )
        return _apply_clean_layout(fig, "Pairwise Semantic Similarity (>= 0.70)")

    pairs_df = pd.DataFrame(pairs)
    order = ["very_high", "high", "moderate", "lower"]
    counts = pairs_df["category"].value_counts().reindex(order, fill_value=0).reset_index()
    counts.columns = ["category", "pair_count"]
    color_map = {
        "very_high": "#B91C1C",
        "high": "#D97706",
        "moderate": "#0369A1",
        "lower": "#64748B",
    }
    fig = px.bar(
        counts,
        x="category",
        y="pair_count",
        color="category",
        color_discrete_map=color_map,
        text="pair_count",
    )
    fig.update_traces(textposition="outside", cliponaxis=False, showlegend=False)
    return _apply_clean_layout(
        fig,
        "Similar Review Pairs by Provisional Band",
        x_title="Similarity Band",
        y_title="Review Pairs",
    )


def build_rating_distribution_chart(df: pd.DataFrame) -> go.Figure | None:
    """Bar chart of star ratings when numeric ratings exist."""
    rated = df.dropna(subset=["rating"])
    if rated.empty:
        return None
    counts = rated["rating"].round().astype(int).value_counts().sort_index().reset_index()
    counts.columns = ["rating", "count"]
    counts["rating"] = counts["rating"].astype(str) + " ★"
    fig = px.bar(counts, x="rating", y="count", text="count", color_discrete_sequence=["#0369A1"])
    fig.update_traces(textposition="outside", cliponaxis=False)
    return _apply_clean_layout(fig, "Star Rating Distribution", x_title="Rating", y_title="Reviews")


def build_review_length_chart(df: pd.DataFrame) -> go.Figure:
    """Histogram of review word counts colored by exploratory Phase 1 class."""
    fig = px.histogram(
        df,
        x="word_count",
        color="predicted_class",
        nbins=min(20, max(5, len(df))),
        barmode="overlay",
        color_discrete_map={"truthful": "#0369A1", "deceptive": "#D97706"},
    )
    fig.update_traces(opacity=0.78)
    return _apply_clean_layout(
        fig,
        "Review Length Distribution",
        x_title="Word Count",
        y_title="Reviews",
    )


def build_similarity_heatmap(
    reviews: list[dict[str, Any]],
    similarity_report: dict[str, Any],
) -> go.Figure:
    """Build an interactive similarity heatmap for small batches (self diagonal = 1.0)."""
    ids = [str(r["review_id"]) for r in reviews]
    n = len(ids)
    mat = np.eye(n, dtype=float)
    id_to_idx = {rid: i for i, rid in enumerate(ids)}

    for pair in similarity_report.get("pairs", []):
        i = id_to_idx.get(str(pair["review_id_a"]))
        j = id_to_idx.get(str(pair["review_id_b"]))
        if i is not None and j is not None:
            mat[i, j] = float(pair["similarity"])
            mat[j, i] = float(pair["similarity"])

    fig = px.imshow(
        np.round(mat, 3),
        x=ids,
        y=ids,
        color_continuous_scale="Teal",
        zmin=0.0,
        zmax=1.0,
        text_auto=".2f",
    )
    return _apply_clean_layout(
        fig,
        "Pairwise Semantic Similarity Matrix (Small Batch)",
        x_title="Review ID",
        y_title="Review ID",
        height=380,
    )


def build_confusion_matrix_chart(cm_matrix: list[list[int]]) -> go.Figure:
    """Interactive Plotly heatmap for Phase 1 held-out test confusion matrix."""
    fig = px.imshow(
        cm_matrix,
        x=["Pred: Truthful (0)", "Pred: Deceptive (1)"],
        y=["Actual: Truthful (0)", "Actual: Deceptive (1)"],
        text_auto=True,
        color_continuous_scale="Blues",
    )
    fig.update_layout(coloraxis_showscale=False)
    return _apply_clean_layout(
        fig,
        "Held-Out Test Confusion Matrix (Ott Corpus)",
        x_title="Predicted Label",
        y_title="True Label",
        height=340,
    )
