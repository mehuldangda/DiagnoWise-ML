"""
Automated test suite for DiagnoWise data loading, ML inference, and PDF generation.
"""

from __future__ import annotations

import json
import os
import re
import zlib

import pytest

from ml.data_loader import DataLoader
from ml.disease_db import DEFAULT_DISEASE_INFO, DISEASE_DETAILS, get_disease_info
from ml.predictor import AVAILABLE_MODELS, DiseasePredictor
from utils.streamlit_pdf import generate_health_report_pdf

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_data_loader_deduplication_and_audit():
    loader = DataLoader()
    X, y, cols, audit = loader.load_clean_training_data()

    assert audit["raw_train_rows"] == 4920
    assert audit["unique_train_profiles"] == 304
    assert audit["duplicate_train_rows"] == 4616
    assert audit["test_rows_present_in_train"] == 41
    assert "fluid_overload" in audit["zero_variance_features_removed"]
    assert "fluid_overload" not in cols
    assert "fluid_overload.1" in cols
    assert len(cols) == 131
    assert len(X) == 304
    assert y.nunique() == 41
    assert audit["feature_label_conflicts"] == 0


def test_disease_db_covers_all_dataset_classes():
    loader = DataLoader()
    _, y, _, _ = loader.load_clean_training_data()
    for disease_class in sorted(y.unique()):
        assert disease_class in DISEASE_DETAILS, f"Missing key in DISEASE_DETAILS: {disease_class!r}"
        info = get_disease_info(disease_class)
        assert info is not DEFAULT_DISEASE_INFO
        assert len(info["precautions"]) >= 3
        assert info["doctor"]


def test_metadata_is_portable_and_consistent():
    meta_path = os.path.join(BASE_DIR, "saved_model", "model_metadata.json")
    assert os.path.exists(meta_path)
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)

    assert len(meta["symptoms"]) == 131
    assert len(meta["classes"]) == 41
    for model_key, res in meta["results"].items():
        assert "D:\\" not in res["artifact_file"]
        assert not os.path.isabs(res["artifact_file"])
        assert os.path.exists(os.path.join(BASE_DIR, "saved_model", res["artifact_file"]))


@pytest.mark.parametrize("model_name", list(AVAILABLE_MODELS.keys()))
def test_predictor_all_models_predict_consistently(model_name):
    predictor = DiseasePredictor(model_name=model_name)
    symptoms = ["itching", "skin_rash", "nodal_skin_eruptions"]
    res1 = predictor.predict(symptoms)
    res2 = predictor.predict(["  ITCHING ", "skin_rash", "itching", "nodal_skin_eruptions"])

    assert res1["primary_prediction"] == res2["primary_prediction"]
    assert res1["confidence_percentage"] == res2["confidence_percentage"]
    assert res1["primary_prediction"] == "Fungal infection"
    assert len(res1["top_3_predictions"]) == 3
    assert res1["matched_symptoms_count"] == 3
    assert res1["disclaimer"]
    assert sum(p["confidence_score"] for p in res1["top_3_predictions"]) <= 1.01


def test_predictor_uncertainty_and_mixed_inputs():
    predictor = DiseasePredictor()
    res = predictor.predict(["high_fever", "unknown_made_up_symptom"])
    assert res["matched_symptoms_count"] == 1
    assert res["unmatched_symptoms"] == ["unknown_made_up_symptom"]
    assert res["uncertainty_note"] is not None


def test_predictor_input_validation_errors():
    predictor = DiseasePredictor()
    with pytest.raises(ValueError):
        predictor.predict([])
    with pytest.raises(ValueError):
        predictor.predict(["nonexistent_symptom_xyz"])
    with pytest.raises(TypeError):
        predictor.predict("itching")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        predictor.predict([123])  # type: ignore[list-item]


def test_pdf_generation_with_many_symptoms():
    predictor = DiseasePredictor()
    long_symptoms = predictor.symptoms_list[:24]
    result = predictor.predict(long_symptoms)
    result["patient_name"] = "Aarav Sharma"
    result["patient_age"] = 24
    result["patient_gender"] = "Male"

    pdf_bytes = generate_health_report_pdf(result)
    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 1500

    decompressed = []
    for match in re.finditer(rb"stream[\r\n]+(.*?)[\r\n]+endstream", pdf_bytes, re.DOTALL):
        try:
            decompressed.append(zlib.decompress(match.group(1)).decode("latin1", errors="ignore"))
        except Exception:
            pass
    full_text = "\n".join(decompressed)
    assert "Aarav Sharma" in full_text
    assert "24 Years" in full_text
    assert "Disclaimer" in full_text
