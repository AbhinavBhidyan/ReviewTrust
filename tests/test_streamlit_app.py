"""Streamlit AppTest integration tests for ReviewTrust Phase 4 UI."""

from streamlit.testing.v1 import AppTest

from app.services.analysis_service import get_demo_reviews, run_bulk_nlp_analysis
from src.utils.config import PROJECT_ROOT
from tests.test_app_services import _StubAnalyzer


def test_streamlit_app_boots_and_renders_dashboard() -> None:
    at = AppTest.from_file(PROJECT_ROOT / "app" / "streamlit_app.py", default_timeout=15)
    at.run()
    assert not at.exception
    assert len(at.info) >= 1


def test_streamlit_pages_render_with_loaded_session_and_mocked_gemini(monkeypatch) -> None:
    stub_bulk = run_bulk_nlp_analysis(get_demo_reviews(), analyzer=_StubAnalyzer())  # type: ignore[arg-type]

    # Dashboard with loaded analysis
    at_dash = AppTest.from_file(PROJECT_ROOT / "app" / "pages" / "dashboard.py", default_timeout=15)
    at_dash.session_state["active_reviews"] = get_demo_reviews()
    at_dash.session_state["active_source_type"] = "demo"
    at_dash.session_state["active_source_label"] = "Built-in Synthetic Demo"
    at_dash.session_state["bulk_analysis"] = stub_bulk
    at_dash.run()
    assert not at_dash.exception

    # Single Review page
    at_single = AppTest.from_file(PROJECT_ROOT / "app" / "pages" / "single_review.py", default_timeout=15)
    at_single.run()
    assert not at_single.exception

    # Bulk Analysis page with loaded analysis
    at_bulk = AppTest.from_file(PROJECT_ROOT / "app" / "pages" / "bulk_analysis.py", default_timeout=15)
    at_bulk.session_state["active_reviews"] = get_demo_reviews()
    at_bulk.session_state["bulk_analysis"] = stub_bulk
    at_bulk.run()
    assert not at_bulk.exception

    # Model Evaluation page loading real Phase 1 artifacts
    at_eval = AppTest.from_file(PROJECT_ROOT / "app" / "pages" / "model_evaluation.py", default_timeout=15)
    at_eval.run()
    assert not at_eval.exception
    assert any("Ott hotel-review dataset" in m.value for m in at_eval.markdown)

    # Similarity Explorer with pre-populated session state
    at_sim = AppTest.from_file(PROJECT_ROOT / "app" / "pages" / "similarity_explorer.py", default_timeout=15)
    at_sim.session_state["active_reviews"] = get_demo_reviews()
    at_sim.session_state["bulk_analysis"] = stub_bulk
    at_sim.run()
    assert not at_sim.exception

    # GenAI Insights with unavailable Gemini gracefully
    monkeypatch.setattr(
        "app.services.analysis_service.get_gemini_status",
        lambda: {"configured": False, "model": None, "temperature": None, "max_output_tokens": None, "error": "Missing key"},
    )
    at_genai = AppTest.from_file(PROJECT_ROOT / "app" / "pages" / "genai_insights.py", default_timeout=15)
    at_genai.session_state["bulk_analysis"] = stub_bulk
    at_genai.run()
    assert not at_genai.exception
    assert len(at_genai.warning) >= 1
