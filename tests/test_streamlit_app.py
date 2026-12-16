"""
Headless UI integration tests for DiagnoWise using Streamlit's AppTest framework.
"""

from __future__ import annotations

import os

from streamlit.testing.v1 import AppTest

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
APP_PATH = os.path.join(BASE_DIR, "app.py")


def test_symptom_checker_flow():
    at = AppTest.from_file(APP_PATH, default_timeout=20).run()
    assert not at.exception

    # Click first sample clinical case button ("Skin rash & itching")
    sample_btn = at.button(key="sample_Skin rash & itching")
    sample_btn.click().run()
    assert not at.exception
    assert len(at.session_state["selected_symptoms"]) == 3

    # Run risk assessment
    run_btn = at.button(key="run_assessment_btn")
    run_btn.click().run()
    assert not at.exception

    result = at.session_state["prediction_result"]
    assert result is not None
    assert result["primary_prediction"] == "Fungal infection"
    assert len(at.session_state["history"]) == 1
    assert len(at.metric) >= 4


def test_model_analytics_page():
    at = AppTest.from_file(APP_PATH, default_timeout=20).run()
    at.switch_page("app_pages/model_analytics.py").run()
    assert not at.exception
    assert len(at.metric) >= 4
    assert len(at.dataframe) >= 1


def test_architecture_about_page():
    at = AppTest.from_file(APP_PATH, default_timeout=20).run()
    at.switch_page("app_pages/architecture_about.py").run()
    assert not at.exception
    assert len(at.table) >= 1
