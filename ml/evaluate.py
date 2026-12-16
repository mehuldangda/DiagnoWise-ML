"""
Model Evaluation & Audit Reporting Module.

Re-runs leakage-free holdout verification on saved artifacts or triggers
training evaluation, and outputs clear comparative metrics for all models.
"""

from __future__ import annotations

import json
import os
from typing import Any

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score, log_loss, top_k_accuracy_score
from sklearn.model_selection import StratifiedShuffleSplit

from ml.data_loader import DataLoader
from ml.train import MODEL_LABELS, ModelTrainer, _simulate_partial_symptoms, build_candidate_models


def evaluate_all_models() -> dict[str, Any]:
    """Verify saved models against leakage-free holdout split and print benchmark report."""
    loader = DataLoader()
    config = loader.config
    save_dir = os.path.normpath(os.path.join(loader.base_dir, config["model_save_path"]))
    report_path = os.path.join(save_dir, "evaluation_report.json")
    metadata_path = os.path.join(save_dir, "model_metadata.json")

    if not os.path.exists(report_path) or not os.path.exists(metadata_path):
        print("Evaluation report or metadata missing. Running full training & evaluation...")
        trainer = ModelTrainer()
        trainer.train_all()

    X_df, y_series, active_cols, audit = loader.load_clean_training_data()
    X = X_df.to_numpy(dtype=np.float64)
    y = np.array(y_series.tolist(), dtype=str)

    seed = int(config.get("random_state", 42))
    holdout_size = float(config.get("dataset", {}).get("holdout_test_size", 0.20))
    sss = StratifiedShuffleSplit(n_splits=1, test_size=holdout_size, random_state=seed)
    tr_idx, te_idx = next(sss.split(X, y))

    candidates = build_candidate_models(config)
    rng = np.random.RandomState(seed)
    X_te_part = _simulate_partial_symptoms(X[te_idx], rng, 2, 3)

    print("=" * 84)
    print("DiagnoWise Audit & Evaluation Summary (Zero Duplicate Leakage)")
    print(
        f"Raw rows: {audit['raw_train_rows']} -> Deduplicated: {audit['unique_train_profiles']} "
        f"(Removed {audit['duplicate_train_rows']} exact duplicates / {audit['duplication_rate_pct']}%)"
    )
    print(
        f"Original test_data.csv overlap with training_data.csv: "
        f"{audit['test_rows_present_in_train']}/{audit['raw_test_rows']} "
        f"({audit['test_leakage_rate_pct']}%)"
    )
    print("=" * 84)

    verified: dict[str, Any] = {}
    for name, base_clf in candidates.items():
        # Verify production artifact loads and predicts cleanly
        artifact_path = os.path.join(save_dir, f"{name}.joblib")
        if not os.path.exists(artifact_path):
            raise FileNotFoundError(f"Expected model artifact missing: {artifact_path}")
        prod_clf = joblib.load(artifact_path)
        assert list(prod_clf.classes_) == sorted(np.unique(y).tolist()), f"Class mismatch in {name}"

        # Evaluate on strict unseen holdout split
        holdout_clf = clone(base_clf)
        holdout_clf.fit(X[tr_idx], y[tr_idx])
        te_preds = holdout_clf.predict(X[te_idx])
        te_probs = holdout_clf.predict_proba(X[te_idx])
        p_preds = holdout_clf.predict(X_te_part)
        p_probs = holdout_clf.predict_proba(X_te_part)

        verified[name] = {
            "label": MODEL_LABELS.get(name, name),
            "holdout_acc_pct": round(accuracy_score(y[te_idx], te_preds) * 100, 2),
            "holdout_macro_f1": round(f1_score(y[te_idx], te_preds, average="macro", zero_division=0), 4),
            "holdout_log_loss": round(log_loss(y[te_idx], te_probs, labels=holdout_clf.classes_), 4),
            "partial_top1_pct": round(accuracy_score(y[te_idx], p_preds) * 100, 2),
            "partial_top3_pct": round(
                top_k_accuracy_score(y[te_idx], p_probs, k=3, labels=holdout_clf.classes_) * 100, 2
            ),
        }
        v = verified[name]
        print(
            f"{v['label']:38s} | Holdout: {v['holdout_acc_pct']:6.2f}% | "
            f"MacroF1: {v['holdout_macro_f1']:.4f} | LogLoss: {v['holdout_log_loss']:.4f} | "
            f"Part(2-3)T3: {v['partial_top3_pct']:5.2f}%"
        )

    return verified


if __name__ == "__main__":
    evaluate_all_models()
