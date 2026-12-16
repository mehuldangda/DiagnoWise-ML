"""
Multi-Model Training, Leakage-Free Evaluation & Serialization Pipeline.

Workflow:
1. Load raw data and apply deduplication + zero-variance feature removal.
2. Perform an 80/20 stratified holdout split (zero duplicate leakage) and
   5-fold stratified cross-validation across all candidate classifiers.
3. Evaluate both full-profile accuracy/macro-F1/log-loss and partial-symptom
   (2-3 symptoms) Top-1 / Top-3 robustness to reflect real Symptom Checker usage.
4. Refit validated classifiers on the deduplicated dataset (304 unique profiles)
   and serialize artifacts + metadata to `saved_model/`.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Any

import joblib
import numpy as np
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    top_k_accuracy_score,
)
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from ml.data_loader import DataLoader

MODEL_LABELS = {
    "soft_voting_ensemble": "Soft Voting Ensemble (MNB + RF + LR)",
    "multinomial_nb": "Multinomial Naive Bayes",
    "random_forest": "Random Forest Classifier",
    "logistic_regression": "Logistic Regression",
    "linear_svm": "Calibrated Linear SVM",
    "gradient_boosting": "Gradient Boosting Classifier",
    "decision_tree": "Decision Tree (Unconstrained Benchmark)",
}


def build_candidate_models(config: dict[str, Any]) -> dict[str, Any]:
    """Instantiate all candidate classifiers using hyperparameters from config.yaml."""
    seed = int(config.get("random_state", 42))
    m_cfg = config.get("model", {})

    mnb_alpha = float(m_cfg.get("multinomial_nb", {}).get("alpha", 0.2))
    rf_estimators = int(m_cfg.get("random_forest", {}).get("n_estimators", 200))
    lr_c = float(m_cfg.get("logistic_regression", {}).get("C", 2.0))
    lr_max_iter = int(m_cfg.get("logistic_regression", {}).get("max_iter", 1000))
    svm_c = float(m_cfg.get("linear_svm", {}).get("C", 0.5))
    svm_cv = int(m_cfg.get("linear_svm", {}).get("cv", 3))
    gb_estimators = int(m_cfg.get("gradient_boosting", {}).get("n_estimators", 100))
    gb_lr = float(m_cfg.get("gradient_boosting", {}).get("learning_rate", 0.1))
    gb_depth = int(m_cfg.get("gradient_boosting", {}).get("max_depth", 3))
    dt_crit = str(m_cfg.get("decision_tree", {}).get("criterion", "entropy"))
    vote_weights = list(m_cfg.get("soft_voting_ensemble", {}).get("weights", [2, 1, 1]))

    return {
        "soft_voting_ensemble": VotingClassifier(
            estimators=[
                ("mnb", MultinomialNB(alpha=mnb_alpha)),
                ("rf", RandomForestClassifier(n_estimators=rf_estimators, random_state=seed)),
                ("lr", LogisticRegression(C=lr_c, max_iter=lr_max_iter, random_state=seed)),
            ],
            voting="soft",
            weights=vote_weights,
        ),
        "multinomial_nb": MultinomialNB(alpha=mnb_alpha),
        "random_forest": RandomForestClassifier(n_estimators=rf_estimators, random_state=seed),
        "logistic_regression": LogisticRegression(C=lr_c, max_iter=lr_max_iter, random_state=seed),
        "linear_svm": CalibratedClassifierCV(
            LinearSVC(C=svm_c, random_state=seed),
            cv=svm_cv,
            ensemble=False,
        ),
        "gradient_boosting": GradientBoostingClassifier(
            n_estimators=gb_estimators,
            learning_rate=gb_lr,
            max_depth=gb_depth,
            random_state=seed,
        ),
        "decision_tree": DecisionTreeClassifier(criterion=dt_crit, random_state=seed),
    }


def _simulate_partial_symptoms(
    X_data: np.ndarray, rng: np.random.RandomState, min_k: int = 2, max_k: int = 3
) -> np.ndarray:
    """Keep only 2-3 active symptoms per profile to simulate realistic user input."""
    X_partial = np.zeros_like(X_data)
    for i in range(len(X_data)):
        active_indices = np.where(X_data[i] == 1)[0]
        if len(active_indices) == 0:
            continue
        k = min(len(active_indices), int(rng.randint(min_k, max_k + 1)))
        chosen = rng.choice(active_indices, size=k, replace=False)
        X_partial[i, chosen] = 1.0
    return X_partial


class ModelTrainer:
    """Runs leakage-free evaluation, selects and serializes trained DiagnoWise models."""

    def __init__(self, config_path: str | None = None):
        self.loader = DataLoader(config_path) if config_path else DataLoader()
        self.config = self.loader.config
        self.save_dir = os.path.normpath(
            os.path.join(self.loader.base_dir, self.config["model_save_path"])
        )
        os.makedirs(self.save_dir, exist_ok=True)

    def _cleanup_legacy_artifacts(self, valid_names: set[str]) -> None:
        legacy_files = {"mnb.joblib", "gradient_boost.joblib"}
        for fname in os.listdir(self.save_dir):
            if fname in legacy_files and fname.replace(".joblib", "") not in valid_names:
                os.remove(os.path.join(self.save_dir, fname))

    @staticmethod
    def _compute_disease_symptoms(
        X_df, y_series, active_cols: list[str]
    ) -> dict[str, list[str]]:
        """Map each disease to the list of symptoms observed in its training profiles."""
        disease_map: dict[str, list[str]] = {}
        df_tmp = X_df.copy()
        df_tmp["_prognosis"] = y_series.to_numpy()
        for disease, grp in df_tmp.groupby("_prognosis"):
            sym_counts = grp[active_cols].sum(axis=0)
            active_syms = sym_counts[sym_counts > 0].sort_values(ascending=False).index.tolist()
            disease_map[str(disease)] = active_syms
        return disease_map

    def train_all(self) -> dict[str, Any]:
        X_df, y_series, active_cols, audit = self.loader.load_clean_training_data()
        X = X_df.to_numpy(dtype=np.float64)
        y = np.array(y_series.tolist(), dtype=str)

        seed = int(self.config.get("random_state", 42))
        holdout_size = float(self.config.get("dataset", {}).get("holdout_test_size", 0.20))
        cv_folds = int(self.config.get("dataset", {}).get("cv_folds", 5))

        sss = StratifiedShuffleSplit(n_splits=1, test_size=holdout_size, random_state=seed)
        tr_idx, te_idx = next(sss.split(X, y))
        X_tr, y_tr = X[tr_idx], y[tr_idx]
        X_te, y_te = X[te_idx], y[te_idx]

        skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
        candidates = build_candidate_models(self.config)
        self._cleanup_legacy_artifacts(set(candidates.keys()))

        results: dict[str, Any] = {}
        detailed_reports: dict[str, Any] = {}

        print("=" * 72)
        print("DiagnoWise ML Pipeline: Leakage-Free Evaluation & Model Training")
        print(
            f"Deduplicated Dataset: {len(X)} unique profiles x {len(active_cols)} features "
            f"({audit['disease_classes']} classes)"
        )
        print(f"Holdout Split: {len(X_tr)} train / {len(X_te)} unseen test | {cv_folds}-Fold Stratified CV")
        print("=" * 72)

        for name, base_clf in candidates.items():
            # 1. Holdout split evaluation
            holdout_clf = clone(base_clf)
            holdout_clf.fit(X_tr, y_tr)

            tr_preds = holdout_clf.predict(X_tr)
            te_preds = holdout_clf.predict(X_te)
            te_probs = holdout_clf.predict_proba(X_te)

            tr_acc = accuracy_score(y_tr, tr_preds)
            te_acc = accuracy_score(y_te, te_preds)
            te_prec_macro = precision_score(y_te, te_preds, average="macro", zero_division=0)
            te_rec_macro = recall_score(y_te, te_preds, average="macro", zero_division=0)
            te_f1_macro = f1_score(y_te, te_preds, average="macro", zero_division=0)
            te_f1_weighted = f1_score(y_te, te_preds, average="weighted", zero_division=0)
            te_loss = log_loss(y_te, te_probs, labels=holdout_clf.classes_)

            rng_holdout = np.random.RandomState(seed)
            X_te_part = _simulate_partial_symptoms(X_te, rng_holdout, 2, 3)
            te_part_preds = holdout_clf.predict(X_te_part)
            te_part_probs = holdout_clf.predict_proba(X_te_part)
            te_part_top1 = accuracy_score(y_te, te_part_preds)
            te_part_top3 = top_k_accuracy_score(y_te, te_part_probs, k=3, labels=holdout_clf.classes_)

            # 2. Stratified K-Fold CV
            cv_tr_accs, cv_accs, cv_f1_macros, cv_f1_weighteds, cv_losses = [], [], [], [], []
            cv_part_t1, cv_part_t3 = [], []
            rng_cv = np.random.RandomState(seed)

            for fold_tr, fold_va in skf.split(X, y):
                fold_clf = clone(base_clf)
                fold_clf.fit(X[fold_tr], y[fold_tr])

                cv_tr_accs.append(accuracy_score(y[fold_tr], fold_clf.predict(X[fold_tr])))
                va_preds = fold_clf.predict(X[fold_va])
                va_probs = fold_clf.predict_proba(X[fold_va])
                cv_accs.append(accuracy_score(y[fold_va], va_preds))
                cv_f1_macros.append(f1_score(y[fold_va], va_preds, average="macro", zero_division=0))
                cv_f1_weighteds.append(f1_score(y[fold_va], va_preds, average="weighted", zero_division=0))
                cv_losses.append(log_loss(y[fold_va], va_probs, labels=fold_clf.classes_))

                X_va_part = _simulate_partial_symptoms(X[fold_va], rng_cv, 2, 3)
                cv_part_t1.append(accuracy_score(y[fold_va], fold_clf.predict(X_va_part)))
                cv_part_t3.append(
                    top_k_accuracy_score(
                        y[fold_va], fold_clf.predict_proba(X_va_part), k=3, labels=fold_clf.classes_
                    )
                )

            # 3. Refit validated model on full deduplicated profiles for deployment
            prod_clf = clone(base_clf)
            prod_clf.fit(X, y)
            artifact_filename = f"{name}.joblib"
            model_file = os.path.join(self.save_dir, artifact_filename)
            joblib.dump(prod_clf, model_file)

            metrics_summary = {
                "display_name": MODEL_LABELS.get(name, name),
                "artifact_file": artifact_filename,
                "holdout_train_accuracy_pct": round(tr_acc * 100, 2),
                "holdout_test_accuracy_pct": round(te_acc * 100, 2),
                "overfitting_gap_pct": round((tr_acc - te_acc) * 100, 2),
                "holdout_macro_precision": round(te_prec_macro, 4),
                "holdout_macro_recall": round(te_rec_macro, 4),
                "holdout_macro_f1": round(te_f1_macro, 4),
                "holdout_weighted_f1": round(te_f1_weighted, 4),
                "holdout_log_loss": round(te_loss, 4),
                "holdout_partial_top1_pct": round(te_part_top1 * 100, 2),
                "holdout_partial_top3_pct": round(te_part_top3 * 100, 2),
                "cv_train_accuracy_pct": round(float(np.mean(cv_tr_accs)) * 100, 2),
                "cv_accuracy_pct": round(float(np.mean(cv_accs)) * 100, 2),
                "cv_accuracy_std_pct": round(float(np.std(cv_accs)) * 100, 2),
                "cv_macro_f1": round(float(np.mean(cv_f1_macros)), 4),
                "cv_weighted_f1": round(float(np.mean(cv_f1_weighteds)), 4),
                "cv_log_loss": round(float(np.mean(cv_losses)), 4),
                "cv_partial_top1_pct": round(float(np.mean(cv_part_t1)) * 100, 2),
                "cv_partial_top3_pct": round(float(np.mean(cv_part_t3)) * 100, 2),
            }
            results[name] = metrics_summary

            cls_report = classification_report(y_te, te_preds, output_dict=True, zero_division=0)
            misclassified = [
                {"actual": str(yt), "predicted": str(yp)}
                for yt, yp in zip(y_te, te_preds)
                if yt != yp
            ]
            detailed_reports[name] = {
                "summary": metrics_summary,
                "holdout_misclassified_count": len(misclassified),
                "holdout_misclassified_examples": misclassified[:15],
                "holdout_classification_report": cls_report,
            }

            print(
                f"{name:22s} | Holdout: {metrics_summary['holdout_test_accuracy_pct']:6.2f}% "
                f"| CV: {metrics_summary['cv_accuracy_pct']:6.2f}% (+/-{metrics_summary['cv_accuracy_std_pct']:4.2f}%) "
                f"| MacroF1: {metrics_summary['cv_macro_f1']:.4f} "
                f"| Part(2-3)T3: {metrics_summary['cv_partial_top3_pct']:5.2f}%"
            )

        disease_symptoms = self._compute_disease_symptoms(X_df, y_series, active_cols)

        metadata = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "random_state": seed,
            "default_model": self.config.get("model", {}).get("default_model", "soft_voting_ensemble"),
            "symptoms": active_cols,
            "classes": [str(c) for c in prod_clf.classes_],
            "dataset_audit": audit,
            "disease_symptoms": disease_symptoms,
            "results": results,
        }

        with open(os.path.join(self.save_dir, "model_metadata.json"), "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2)

        with open(os.path.join(self.save_dir, "evaluation_report.json"), "w", encoding="utf-8") as f:
            json.dump(detailed_reports, f, indent=2)

        print("=" * 72)
        print(f"Training & leakage-free evaluation complete. Artifacts saved in: {self.save_dir}")
        print("=" * 72)
        return results


if __name__ == "__main__":
    trainer = ModelTrainer()
    trainer.train_all()
