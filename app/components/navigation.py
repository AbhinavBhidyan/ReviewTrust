"""Compact sidebar status card and session controls for ReviewTrust."""

from __future__ import annotations

import html
import streamlit as st

from app.services.analysis_service import get_gemini_status, reset_analysis_session


def render_sidebar_status() -> None:
    """Render compact sidebar branding, session summary, Gemini status, and reset action."""
    with st.sidebar:
        st.markdown(
            """
            <div class="rt-brand-box">
              <div class="rt-brand-title">ReviewTrust</div>
              <div class="rt-brand-sub">ML · NLP · Evidence-Grounded GenAI</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        src_label = str(st.session_state.get("active_source_label", "No dataset"))
        n_reviews = len(st.session_state.get("active_reviews", []))
        gemini_info = get_gemini_status()
        gemini_status_short = "Ready" if gemini_info["configured"] else "NLP-Only"
        gemini_model_full = (
            str(gemini_info["model"])
            if gemini_info["configured"] and gemini_info.get("model")
            else "GEMINI_API_KEY not configured"
        )
        usage = st.session_state.get("session_token_usage", {})
        calls = int(usage.get("requests_made", 0))
        cached = int(usage.get("cache_hits", 0))
        tokens = int(usage.get("total_tokens", 0))

        st.markdown(
            f"""
            <div class="rt-sidebar-card">
              <div class="rt-sidebar-row">
                <span class="rt-sidebar-k">Dataset</span>
                <span class="rt-sidebar-v" title="{html.escape(src_label)}">{html.escape(src_label)}</span>
              </div>
              <div class="rt-sidebar-row">
                <span class="rt-sidebar-k">Reviews</span>
                <span class="rt-sidebar-v">{n_reviews}</span>
              </div>
              <div class="rt-sidebar-row">
                <span class="rt-sidebar-k">Gemini</span>
                <span class="rt-sidebar-v">{html.escape(gemini_status_short)}</span>
              </div>
              <div class="rt-sidebar-row">
                <span class="rt-sidebar-k">GenAI Usage</span>
                <span class="rt-sidebar-v">{calls} call · {cached} hit · {tokens} tok</span>
              </div>
              <div class="rt-sidebar-model">
                <span class="rt-sidebar-k">Model:</span> {html.escape(gemini_model_full)}
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        if st.button("Reset Session", width="stretch", key="sidebar_reset_session"):
            reset_analysis_session(st.session_state)
            st.rerun()

        st.markdown(
            '<div class="rt-sidebar-foot">Abhinav Bhidyan · B.Tech CSE (DS) · UPES</div>',
            unsafe_allow_html=True,
        )
