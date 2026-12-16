"""
Data Loader & Dataset Audit Module for DiagnoWise Disease Prediction.

Responsibilities:
1. Load raw CSV datasets and remove malformed trailing unnamed columns.
2. Validate feature binary integrity and clean class labels.
3. Deduplicate identical symptom-disease profiles to eliminate split leakage.
4. Remove zero-variance features (e.g., `fluid_overload`, always 0) while
   preserving active features (e.g., `fluid_overload.1`).
5. Provide clean symptom metadata and clinical domain categorization.
"""

from __future__ import annotations

import os
from typing import Any

import pandas as pd
import yaml

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_PATH = os.path.join(BASE_DIR, "config.yaml")

# Explicit display-name overrides for dataset typos / awkward raw column names
SYMPTOM_DISPLAY_OVERRIDES = {
    "fluid_overload.1": "Fluid Overload",
    "cold_hands_and_feets": "Cold Hands And Feet",
    "swollen_extremeties": "Swollen Extremities",
    "spotting_ urination": "Spotting Urination",
    "foul_smell_of urine": "Foul Smell Of Urine",
    "dischromic _patches": "Dischromic Patches",
    "toxic_look_(typhos)": "Toxic Look (Typhos)",
    "scurring": "Skin Scaling / Scurring",
}


def load_config(config_path: str = CONFIG_PATH) -> dict[str, Any]:
    """Load YAML project configuration with sensible defaults."""
    if not os.path.exists(config_path):
        return {
            "random_state": 42,
            "verbose": True,
            "dataset": {
                "training_data_path": "./dataset/training_data.csv",
                "test_data_path": "./dataset/test_data.csv",
                "holdout_test_size": 0.20,
                "cv_folds": 5,
                "deduplicate": True,
                "drop_zero_variance": True,
            },
            "model": {
                "default_model": "soft_voting_ensemble",
                "multinomial_nb": {"alpha": 0.2},
                "random_forest": {"n_estimators": 200},
                "logistic_regression": {"C": 2.0, "max_iter": 1000},
                "linear_svm": {"C": 0.5, "cv": 3},
                "gradient_boosting": {"n_estimators": 100, "learning_rate": 0.1, "max_depth": 3},
                "decision_tree": {"criterion": "entropy"},
                "soft_voting_ensemble": {"weights": [2, 1, 1]},
            },
            "model_save_path": "./saved_model/",
        }
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def format_symptom_name(raw_name: str) -> str:
    """Format a raw dataset symptom column name into a clean display label."""
    stripped = raw_name.strip()
    if stripped in SYMPTOM_DISPLAY_OVERRIDES:
        return SYMPTOM_DISPLAY_OVERRIDES[stripped]
    clean = stripped.replace("_", " ").replace(".", " ")
    clean = " ".join(clean.split())
    return clean.title()


def categorize_symptom(symptom: str) -> str:
    """Map a symptom column key to a clinically coherent medical category."""
    s = symptom.lower().strip()

    if any(w in s for w in [
        "receiving_", "extra_marital", "family_history", "history_of_alcohol"
    ]):
        return "Clinical History & Risk Factors"

    if any(w in s for w in [
        "urine", "micturition", "bladder", "polyuria", "spotting_"
    ]):
        return "Urinary & Renal"

    if any(w in s for w in [
        "stomach", "vomiting", "nausea", "diarrhoea", "indigestion", "acidity",
        "ulcer", "belly", "abdominal", "constipation", "bowel", "stool",
        "gases", "anal", "anus", "liver", "distention"
    ]):
        return "Gastrointestinal & Hepatic"

    if any(w in s for w in [
        "rash", "skin", "pimple", "itching", "blister", "dusting", "blackhead",
        "peeling", "nails", "scurring", "dischromic", "red_spots", "red_sore",
        "yellow_crust", "bruising", "nodal_skin"
    ]):
        return "Dermatological & Skin"

    if any(w in s for w in [
        "sneezing", "cough", "throat", "breath", "sinus", "runny", "phlegm",
        "chest", "sputum", "congestion", "smell"
    ]):
        return "Respiratory & ENT"

    if any(w in s for w in [
        "eye", "vision", "visual"
    ]):
        return "Ophthalmic & Vision"

    if any(w in s for w in [
        "heart", "palpitation", "vein", "blood_vessels", "swollen_legs",
        "fluid_overload", "cold_hands"
    ]):
        return "Cardiovascular & Vascular"

    if any(w in s for w in [
        "joint", "muscle", "back_pain", "neck_pain", "knee", "hip", "stiff",
        "limbs", "walking", "cramps", "swollen_extremeties"
    ]):
        return "Musculoskeletal"

    if any(w in s for w in [
        "headache", "dizziness", "spinning", "balance", "sensorium", "slurred",
        "unsteadiness", "anxiety", "depression", "concentration", "irritability",
        "mood_swings", "restlessness", "coma", "one_body_side"
    ]):
        return "Neurological & Mental Health"

    if any(w in s for w in [
        "sugar", "thyroid", "obesity", "hunger", "appetite", "weight",
        "menstruation", "drying_and_tingling"
    ]):
        return "Metabolic & Endocrine"

    return "General & Systemic"


class DataLoader:
    """Loads, validates, deduplicates, and summarizes the DiagnoWise dataset."""

    def __init__(self, config_path: str = CONFIG_PATH):
        self.config = load_config(config_path)
        self.base_dir = BASE_DIR

    def _resolve_path(self, relative_path: str) -> str:
        if os.path.isabs(relative_path):
            return relative_path
        return os.path.normpath(os.path.join(self.base_dir, relative_path))

    @staticmethod
    def _clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
        cleaned = df.loc[:, ~df.columns.str.contains("^Unnamed")].copy()
        if "prognosis" not in cleaned.columns:
            raise ValueError("Dataset is missing required target column 'prognosis'.")
        cleaned["prognosis"] = cleaned["prognosis"].astype(str).str.strip()
        return cleaned

    def load_raw_training_data(self) -> tuple[pd.DataFrame, pd.Series, list[str], pd.DataFrame]:
        train_path = self._resolve_path(self.config["dataset"]["training_data_path"])
        if not os.path.exists(train_path):
            raise FileNotFoundError(f"Training dataset not found at: {train_path}")
        df = self._clean_dataframe(pd.read_csv(train_path))
        symptom_cols = [c for c in df.columns if c != "prognosis"]
        return df[symptom_cols], df["prognosis"], symptom_cols, df

    def load_raw_test_data(self) -> tuple[pd.DataFrame, pd.Series, list[str], pd.DataFrame]:
        test_path = self._resolve_path(self.config["dataset"]["test_data_path"])
        if not os.path.exists(test_path):
            raise FileNotFoundError(f"Test dataset not found at: {test_path}")
        df = self._clean_dataframe(pd.read_csv(test_path))
        symptom_cols = [c for c in df.columns if c != "prognosis"]
        return df[symptom_cols], df["prognosis"], symptom_cols, df

    def load_clean_training_data(self) -> tuple[pd.DataFrame, pd.Series, list[str], dict[str, Any]]:
        """
        Return deduplicated, zero-variance-filtered training data and an audit summary.

        Deduplicating before train/test splitting prevents exact duplicate profiles
        (4,616 of 4,920 raw rows) from leaking across evaluation splits.
        """
        _, _, raw_cols, raw_df = self.load_raw_training_data()
        deduplicate = self.config.get("dataset", {}).get("deduplicate", True)
        drop_zero_var = self.config.get("dataset", {}).get("drop_zero_variance", True)

        df_clean = raw_df.drop_duplicates().reset_index(drop=True) if deduplicate else raw_df.copy()

        zero_variance_cols = [c for c in raw_cols if df_clean[c].nunique() <= 1]
        active_cols = (
            [c for c in raw_cols if c not in zero_variance_cols]
            if drop_zero_var
            else list(raw_cols)
        )

        X = df_clean[active_cols].astype(int)
        y = df_clean["prognosis"].astype(str).str.strip()

        # Validate binary domain {0, 1} and no missing values
        if X.isna().any().any() or y.isna().any():
            raise ValueError("Cleaned dataset contains missing values.")
        unique_vals = set(X.to_numpy().ravel().tolist())
        if not unique_vals.issubset({0, 1}):
            raise ValueError(f"Expected binary feature values {{0, 1}}, found: {unique_vals}")

        audit = self.get_dataset_audit()
        return X, y, active_cols, audit

    def get_dataset_audit(self) -> dict[str, Any]:
        """Compute exact, reproducible audit statistics on the raw and cleaned datasets."""
        _, _, raw_cols, train_raw = self.load_raw_training_data()
        _, _, _, test_raw = self.load_raw_test_data()

        train_unique = train_raw.drop_duplicates().reset_index(drop=True)
        zero_var_cols = [c for c in raw_cols if train_unique[c].nunique() <= 1]
        active_cols = [c for c in raw_cols if c not in zero_var_cols]

        train_tuples = set(map(tuple, train_unique.to_numpy()))
        test_in_train = sum(tuple(r) in train_tuples for r in test_raw.to_numpy())

        class_counts = train_unique["prognosis"].value_counts()
        sym_per_row = train_unique[active_cols].sum(axis=1)
        conflict_count = int((train_unique.groupby(active_cols)["prognosis"].nunique() > 1).sum())

        return {
            "raw_train_rows": int(len(train_raw)),
            "duplicate_train_rows": int(len(train_raw) - len(train_unique)),
            "unique_train_profiles": int(len(train_unique)),
            "duplication_rate_pct": round((len(train_raw) - len(train_unique)) / len(train_raw) * 100, 2),
            "raw_test_rows": int(len(test_raw)),
            "test_rows_present_in_train": int(test_in_train),
            "test_leakage_rate_pct": round(test_in_train / len(test_raw) * 100, 2),
            "raw_feature_count": int(len(raw_cols)),
            "zero_variance_features_removed": zero_var_cols,
            "active_feature_count": int(len(active_cols)),
            "disease_classes": int(train_unique["prognosis"].nunique()),
            "min_unique_profiles_per_class": int(class_counts.min()),
            "max_unique_profiles_per_class": int(class_counts.max()),
            "mean_unique_profiles_per_class": round(float(class_counts.mean()), 2),
            "min_symptoms_per_profile": int(sym_per_row.min()),
            "max_symptoms_per_profile": int(sym_per_row.max()),
            "mean_symptoms_per_profile": round(float(sym_per_row.mean()), 2),
            "feature_label_conflicts": conflict_count,
        }

    def get_symptom_metadata(self, feature_columns: list[str] | None = None) -> list[dict[str, Any]]:
        """Return structured symptom metadata sorted alphabetically by display label."""
        if feature_columns is None:
            _, _, feature_columns, _ = self.load_clean_training_data()

        metadata = []
        for idx, col in enumerate(feature_columns):
            metadata.append({
                "id": idx,
                "key": col,
                "label": format_symptom_name(col),
                "category": categorize_symptom(col),
            })
        return metadata

    def get_symptoms_list(self, feature_columns: list[str] | None = None) -> dict[str, Any]:
        """Return active symptom catalog and sorted clinical categories."""
        metadata = self.get_symptom_metadata(feature_columns)
        categories = sorted({item["category"] for item in metadata})
        return {
            "total_symptoms": len(metadata),
            "categories": categories,
            "symptoms": metadata,
        }


if __name__ == "__main__":
    loader = DataLoader()
    audit_info = loader.get_dataset_audit()
    for k, v in audit_info.items():
        print(f"{k}: {v}")
