"""Main Streamlit application entrypoint for ReviewTrust Phase 4."""

from __future__ import annotations

from pathlib import Path
import sys

# Ensure project root is importable when invoked via `streamlit run app/streamlit_app.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from app.components.navigation import render_sidebar_status
from app.services.analysis_service import init_session_state

st.set_page_config(
    page_title="ReviewTrust — Product Review Trust Analytics",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

THEME_CSS_PATH = Path(__file__).resolve().parent / "styles" / "theme.css"
if THEME_CSS_PATH.exists():
    st.markdown(f"<style>{THEME_CSS_PATH.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

init_session_state(st.session_state)
render_sidebar_status()

pages = {
    "Overview": [
        st.Page("pages/dashboard.py", title="Dashboard", icon=":material/dashboard:", default=True),
    ],
    "Analysis": [
        st.Page("pages/single_review.py", title="Single Review", icon=":material/search:"),
        st.Page("pages/bulk_analysis.py", title="Bulk Analysis", icon=":material/table_chart:"),
        st.Page("pages/similarity_explorer.py", title="Similarity Explorer", icon=":material/compare:"),
        st.Page("pages/genai_insights.py", title="GenAI Insights", icon=":material/auto_awesome:"),
    ],
    "Validation": [
        st.Page("pages/model_evaluation.py", title="Model Evaluation", icon=":material/analytics:"),
    ],
}

nav = st.navigation(pages)
nav.run()
