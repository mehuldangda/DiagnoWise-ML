# DiagnoWise ML - Technical Project Report

## Abstract
DiagnoWise is an educational Machine Learning clinical decision-support application that predicts Top-3 differential disease possibilities from user-selected symptoms across 41 conditions. Following a rigorous data audit that uncovered 93.82% duplicate-row leakage (`4,920 -> 304` unique profiles), 97.62% train-test overlap (`41/42` test rows), and a zero-variance duplicate feature (`fluid_overload`), the ML pipeline was rebuilt around a leakage-free 80/20 stratified holdout split, 5-fold stratified cross-validation, and a partial-symptom robustness benchmark. The selected **Soft Voting Ensemble** (`MultinomialNB + RandomForest + LogisticRegression`) achieves **100.00% CV/holdout accuracy (1.0000 Macro F1)** on full profiles and **97.03% Top-3 accuracy** on 2–3 symptom inputs.

---

## 1. Dataset Audit & Preprocessing
- **Raw Dataset:** `4,920` training rows × `132` symptom features across `41` disease classes (`120` rows/class).
- **Cleaned Dataset (`ml/data_loader.py`):**
  - Removed malformed `Unnamed` columns and stripped whitespace on target labels.
  - Deduplicated exact profiles (`4,920 -> 304` unique profiles; `5` to `10` profiles per disease).
  - Removed zero-variance `fluid_overload` (`132 -> 131` active binary features).

---

## 2. Leakage-Free Evaluation Results

| Model | Holdout Acc | 5-Fold CV Acc | CV Macro F1 | Holdout Log Loss | Partial (2–3) Top-3 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Soft Voting Ensemble (Default)** | **100.00%** | **100.00%** | **1.0000** | 0.1117 | **97.03%** |
| **Multinomial Naive Bayes** | 98.36% | 99.67% | 0.9974 | **0.0290** | **97.04%** |
| **Calibrated Linear SVM** | 100.00% | 100.00% | 1.0000 | 0.1750 | 85.52% |
| **Random Forest (`n=200`)** | 100.00% | 100.00% | 1.0000 | 0.2498 | 82.90% |
| **Logistic Regression (`C=2.0`)** | 100.00% | 100.00% | 1.0000 | 0.1675 | 72.39% |
| **Gradient Boosting (`n=100`)** | 83.61% | 81.25% | 0.7529 | 0.9479 | 51.64% |
| **Decision Tree (`entropy`)** | 55.74% | 44.73% | 0.3712 | 15.9537 | 16.78% |

---

## 3. System Components
- **Application Entrypoint (`app.py`, `app_pages/`):** Multi-page Streamlit UI (`Symptom checker`, `Model benchmark & audit`, `Architecture & safety`) styled via `.streamlit/config.toml` and Altair charts.
- **Inference (`ml/predictor.py`, `ml/disease_db.py`):** Ordered 131-dim binary encoding, probability ranking, symptom-profile matching, uncertainty cues, and educational disclaimers.
- **PDF Reporting (`utils/streamlit_pdf.py`):** Dynamic-layout FPDF2 report generator.
- **Verification (`tests/`):** 15 automated tests covering ML pipeline, input validation, PDF export, and Streamlit `AppTest`.
