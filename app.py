"""
DiagnoWise - Symptom-Based Disease Risk Assessment System
Main Streamlit Entrypoint using native st.navigation and st.Page.
"""

from __future__ import annotations

import os
import sys

import streamlit as st

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

st.set_page_config(
    page_title="DiagnoWise | Symptom-Based Risk Assessment",
    page_icon=":material/medical_services:",
    layout="wide",
    initial_sidebar_state="expanded",
)

pages = [
    st.Page(
        "app_pages/symptom_checker.py",
        title="Symptom checker",
        icon=":material/stethoscope:",
        default=True,
    ),
    st.Page(
        "app_pages/model_analytics.py",
        title="Model benchmark & audit",
        icon=":material/analytics:",
    ),
    st.Page(
        "app_pages/architecture_about.py",
        title="Architecture & safety",
        icon=":material/architecture:",
    ),
]

nav = st.navigation(pages)

with st.sidebar:
    st.markdown("### DiagnoWise ML")
    st.caption("Educational symptom-based differential risk assessment across 41 conditions.")
    st.caption("Theme mode (Light / Dark) can be switched in the top-right Settings menu.")

nav.run()
