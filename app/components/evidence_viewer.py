"""Reusable Evidence Packet and GenAI explanation viewer components."""

from __future__ import annotations

import html
from typing import Any

import streamlit as st

from app.components.metric_cards import render_badge


def render_evidence_packet_details(packet: dict[str, Any]) -> None:
    """Safely render a Phase 2 Evidence Packet without HTML injection."""
    fraud = packet["fraud_risk"]
    sent = packet["sentiment"]
    rating_c = packet["rating_consistency"]

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown("**Phase 1 Classifier (Exploratory)**")
        st.write(f"Predicted Class: `{fraud['predicted_class']}`")
        st.write(f"Uncalibrated Score: `{fraud['score']:.4f}`")
        st.caption(f"Calibration: `{fraud['calibration_status']}` | Model: `{fraud['model']}`")

    with c2:
        st.markdown("**Transformer Sentiment**")
        st.write(f"Sentiment: `{sent['label']}`")
        st.write(f"Confidence: `{sent['confidence']:.4f}`")
        st.caption(f"Model: `{sent['model']}`")

    with c3:
        st.markdown("**Rating Consistency**")
        rating_str = f"{rating_c['rating']:g}/5" if rating_c.get("rating") is not None else "Not provided"
        st.write(f"Rating: `{rating_str}`")
        st.write(f"Status: `{rating_c['status']}` (mismatch={rating_c['mismatch_detected']})")
        st.caption(rating_c.get("explanation", ""))

    st.markdown("**Bounded Review Excerpt**")
    st.text(packet["review_excerpt"])

    signals = packet.get("signals", [])
    if signals:
        st.markdown("**Extracted Signals & Provenance**")
        for sig in signals:
            st.write(
                f"- `{sig['type']}` (severity=`{sig['severity']}`, source=`{sig['source']}`): "
                f"{sig['evidence']}"
            )
    else:
        st.caption("No linguistic risk or mismatch signals triggered.")

    sims = packet.get("similar_reviews", [])
    if sims:
        st.markdown("**Similar Reviews Detected**")
        for sim in sims:
            tag = "Exact Duplicate" if sim["is_exact_duplicate"] else (
                "Potential Paraphrase" if sim["is_potential_paraphrase"] else sim["category"]
            )
            st.write(
                f"- `{sim['review_id']}` — similarity `{sim['similarity'] * 100:.2f}%` ({tag})"
            )

    with st.expander("Limitations & Raw Evidence Packet JSON", expanded=False):
        for lim in packet.get("limitations", []):
            st.write(f"- {lim}")
        st.json(packet)


def render_genai_explanation_card(
    explanation: dict[str, Any],
    verification: dict[str, Any] | None,
) -> None:
    """Render a citation-verified Gemini explanation safely."""
    is_verified = bool(verification and verification.get("is_verified"))
    badge = (
        render_badge("Citation Check Passed", "teal")
        if is_verified
        else render_badge("Unverified / Rejected Output", "red")
    )
    st.markdown(f"**Gemini Grounded Explanation** {badge}", unsafe_allow_html=True)

    if not is_verified:
        st.error(
            "Verification failed; unverified content is withheld from verified display. "
            f"Errors: {verification.get('errors') if verification else 'Missing verification report.'}"
        )
        return

    st.write(explanation["summary"])

    factors = explanation.get("risk_factors", [])
    if factors:
        st.markdown("**Grounded Risk & Evidence Factors**")
        for factor in factors:
            cited = ", ".join(factor.get("evidence_ids", []))
            nums = factor.get("cited_numeric_values", [])
            num_txt = f" | Cited values: {nums}" if nums else ""
            st.write(
                f"- **[{factor['signal_type']}]** {factor['description']} "
                f"*(Evidence IDs: {cited}{num_txt})*"
            )

    lims = explanation.get("limitations", [])
    if lims:
        st.markdown("**Stated Limitations**")
        for lim in lims:
            st.write(f"- {lim}")

    prov = explanation.get("provenance", {})
    if prov:
        st.caption(
            f"Gemini model: `{prov.get('gemini_model')}` | Cached: `{prov.get('cached')}` | "
            f"Scope note: {verification.get('validation_scope_note', '')}"
        )
