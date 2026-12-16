"""
Shared Streamlit Caching, Metadata Loaders, and Session State Helpers.
"""

from __future__ import annotations

import json
import os
from typing import Any

import streamlit as st

from ml.data_loader import DataLoader
from ml.predictor import AVAILABLE_MODELS, DiseasePredictor

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAVED_MODEL_DIR = os.path.join(BASE_DIR, "saved_model")

SAMPLE_CLINICAL_CASES: dict[str, list[str]] = {
    "Skin rash & itching": ["itching", "skin_rash", "nodal_skin_eruptions"],
    "Fatigue & glucose shifts": [
        "fatigue",
        "weight_loss",
        "restlessness",
        "lethargy",
        "irregular_sugar_level",
    ],
    "High fever & chills": ["chills", "vomiting", "high_fever", "sweating", "headache"],
    "Sneezing & nasal allergy": ["continuous_sneezing", "shivering", "chills", "watering_from_eyes"],
}


@st.cache_resource(show_spinner="Loading ML inference model...")
def get_predictor_engine(model_name: str = "soft_voting_ensemble") -> DiseasePredictor:
    """Cached loader for the trained DiseasePredictor instance."""
    return DiseasePredictor(model_name=model_name)


@st.cache_data(ttl="1h")
def get_symptoms_catalog() -> dict[str, Any]:
    """Cached loader for active symptom metadata and clinical categories."""
    meta_path = os.path.join(SAVED_MODEL_DIR, "model_metadata.json")
    feature_cols = None
    if os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as f:
            feature_cols = json.load(f).get("symptoms")
    loader = DataLoader()
    return loader.get_symptoms_list(feature_columns=feature_cols)


@st.cache_data(ttl="1h")
def get_model_metadata() -> dict[str, Any]:
    """Load serialized model metadata, audit summary, and benchmark metrics."""
    meta_path = os.path.join(SAVED_MODEL_DIR, "model_metadata.json")
    if not os.path.exists(meta_path):
        get_predictor_engine("soft_voting_ensemble")
    with open(meta_path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(ttl="1h")
def get_evaluation_report() -> dict[str, Any]:
    """Load detailed holdout evaluation report JSON."""
    report_path = os.path.join(SAVED_MODEL_DIR, "evaluation_report.json")
    if not os.path.exists(report_path):
        get_predictor_engine("soft_voting_ensemble")
    with open(report_path, "r", encoding="utf-8") as f:
        return json.load(f)


def init_session_state() -> None:
    """Initialize all Streamlit session state defaults in one centralized place."""
    defaults: dict[str, Any] = {
        "patient_name": "",
        "patient_age": 28,
        "patient_gender": "Male",
        "selected_model": "soft_voting_ensemble",
        "selected_symptoms": [],
        "symptom_multiselect": [],
        "active_category": "General & Systemic",
        "prediction_result": None,
        "history": [],
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val

    if st.session_state.selected_model not in AVAILABLE_MODELS:
        st.session_state.selected_model = "soft_voting_ensemble"
