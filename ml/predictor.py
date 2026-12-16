"""
Inference Engine Module for DiagnoWise Disease Prediction.

Loads serialized classifier + metadata, validates user symptoms, constructs
an ordered 131-dimensional binary feature vector, ranks Top-3 differential
predictions, computes matching symptom evidence, and attaches clinical context
with educational medical disclaimers.
"""

from __future__ import annotations

import json
import os
from typing import Any

import joblib
import numpy as np

from ml.data_loader import format_symptom_name, load_config
from ml.disease_db import format_disease_name, get_disease_info

AVAILABLE_MODELS = {
    "soft_voting_ensemble": "Soft Voting Ensemble (Recommended)",
    "multinomial_nb": "Multinomial Naive Bayes",
    "random_forest": "Random Forest Classifier",
    "logistic_regression": "Logistic Regression",
    "linear_svm": "Calibrated Linear SVM",
    "gradient_boosting": "Gradient Boosting Classifier",
}

MEDICAL_DISCLAIMER = (
    "Educational ML Decision-Support Only: DiagnoWise is not a clinically validated "
    "diagnostic tool. Predictions reflect statistical patterns in a 304-profile symptom "
    "dataset and must not replace evaluation by a licensed healthcare professional."
)


class DiseasePredictor:
    """Thread-safe inference wrapper around a trained scikit-learn classifier."""

    def __init__(self, model_name: str | None = None):
        config = load_config()
        default_name = config.get("model", {}).get("default_model", "soft_voting_ensemble")
        self.model_name = model_name or default_name
        self.base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.save_dir = os.path.normpath(os.path.join(self.base_dir, config["model_save_path"]))

        self.model = None
        self.symptoms_list: list[str] = []
        self.classes: list[str] = []
        self.disease_symptoms: dict[str, list[str]] = {}
        self.model_results: dict[str, Any] = {}
        self._normalized_lookup: dict[str, tuple[int, str]] = {}
        self._load_resources()

    def _load_resources(self) -> None:
        model_path = os.path.join(self.save_dir, f"{self.model_name}.joblib")
        metadata_path = os.path.join(self.save_dir, "model_metadata.json")

        if not os.path.exists(model_path) or not os.path.exists(metadata_path):
            if self.model_name not in AVAILABLE_MODELS and self.model_name != "decision_tree":
                raise ValueError(
                    f"Unknown model '{self.model_name}'. Available models: {list(AVAILABLE_MODELS.keys())}"
                )
            from ml.train import ModelTrainer

            ModelTrainer().train_all()

        self.model = joblib.load(model_path)
        with open(metadata_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        self.symptoms_list = list(meta["symptoms"])
        self.classes = [str(c) for c in self.model.classes_]
        self.disease_symptoms = meta.get("disease_symptoms", {})
        self.model_results = meta.get("results", {})
        self._normalized_lookup = {
            sym.strip().lower(): (idx, sym) for idx, sym in enumerate(self.symptoms_list)
        }

    @staticmethod
    def _confidence_tier(prob_pct: float) -> str:
        if prob_pct >= 70.0:
            return "High"
        if prob_pct >= 35.0:
            return "Moderate"
        return "Low"

    def predict(self, input_symptoms: list[str] | tuple[str, ...] | set[str], top_k: int = 3) -> dict[str, Any]:
        """Validate symptoms, run classifier inference, and return Top-K differential results."""
        if not isinstance(input_symptoms, (list, tuple, set)):
            raise TypeError("input_symptoms must be a list, tuple, or set of symptom strings.")

        cleaned_inputs: list[str] = []
        seen_norm: set[str] = set()
        for item in input_symptoms:
            if not isinstance(item, str):
                raise TypeError(f"Each symptom must be a string, got {type(item).__name__}.")
            norm = item.strip().lower()
            if norm and norm not in seen_norm:
                seen_norm.add(norm)
                cleaned_inputs.append(item.strip())

        if not cleaned_inputs:
            raise ValueError("At least one valid symptom must be selected for assessment.")

        vector = np.zeros((1, len(self.symptoms_list)), dtype=np.float64)
        matched_symptoms: list[str] = []
        unmatched_symptoms: list[str] = []

        for raw_sym in cleaned_inputs:
            match = self._normalized_lookup.get(raw_sym.lower())
            if match is not None:
                idx, canonical_key = match
                vector[0, idx] = 1.0
                matched_symptoms.append(canonical_key)
            else:
                unmatched_symptoms.append(raw_sym)

        if not matched_symptoms:
            raise ValueError(
                f"None of the provided symptoms ({', '.join(cleaned_inputs)}) match the model vocabulary."
            )

        if hasattr(self.model, "predict_proba"):
            probs = self.model.predict_proba(vector)[0]
        else:
            pred_class = str(self.model.predict(vector)[0])
            probs = np.array([1.0 if c == pred_class else 0.0 for c in self.classes], dtype=np.float64)

        ranked_indices = np.argsort(probs)[::-1]
        matched_set = set(matched_symptoms)

        top_predictions: list[dict[str, Any]] = []
        for rank_idx in ranked_indices[:top_k]:
            disease_key = str(self.classes[rank_idx]).strip()
            prob = float(probs[rank_idx])
            prob_pct = round(prob * 100.0, 2)
            info = get_disease_info(disease_key)
            known_profile = set(self.disease_symptoms.get(disease_key, []))
            supporting = [s for s in matched_symptoms if s in known_profile]

            top_predictions.append({
                "disease": format_disease_name(disease_key),
                "raw_class_name": disease_key,
                "probability": prob_pct,
                "confidence_score": round(prob, 4),
                "confidence_tier": self._confidence_tier(prob_pct),
                "description": info["description"],
                "severity": info["severity"],
                "doctor": info["doctor"],
                "precautions": info["precautions"],
                "supporting_symptoms": supporting,
                "supporting_symptoms_labels": [format_symptom_name(s) for s in supporting],
                "known_profile_size": len(known_profile),
            })

        primary = top_predictions[0]
        uncertainty_note = None
        if len(matched_symptoms) < 3 or primary["probability"] < 40.0:
            uncertainty_note = (
                "Low symptom specificity: only a small number of symptoms were matched or the "
                "symptoms overlap across multiple conditions. Adding more observed symptoms can "
                "narrow the differential ranking."
            )

        return {
            "primary_prediction": primary["disease"],
            "raw_primary_class": primary["raw_class_name"],
            "confidence_percentage": primary["probability"],
            "confidence_score": primary["confidence_score"],
            "confidence_tier": primary["confidence_tier"],
            "severity": primary["severity"],
            "recommended_doctor": primary["doctor"],
            "description": primary["description"],
            "precautions": primary["precautions"],
            "supporting_symptoms": primary["supporting_symptoms"],
            "supporting_symptoms_labels": primary["supporting_symptoms_labels"],
            "top_3_predictions": top_predictions,
            "matched_symptoms_count": len(matched_symptoms),
            "matched_symptoms": matched_symptoms,
            "matched_symptoms_labels": [format_symptom_name(s) for s in matched_symptoms],
            "unmatched_symptoms": unmatched_symptoms,
            "model_used": self.model_name,
            "model_display_name": AVAILABLE_MODELS.get(self.model_name, self.model_name),
            "uncertainty_note": uncertainty_note,
            "disclaimer": MEDICAL_DISCLAIMER,
        }


if __name__ == "__main__":
    predictor = DiseasePredictor()
    sample = ["itching", "skin_rash", "nodal_skin_eruptions"]
    print(json.dumps(predictor.predict(sample), indent=2))
