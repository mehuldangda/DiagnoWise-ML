# DiagnoWise — Symptom-Based Disease Risk Assessment System

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.57%2B-FF4B4B.svg)](https://streamlit.io/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.5%2B-F7931E.svg)](https://scikit-learn.org/)

An end-to-end Machine Learning clinical decision-support web application built with **Python**, **Scikit-Learn**, **Altair**, and **Streamlit** that predicts probable conditions from user-selected symptoms, presents calibrated Top-3 differential rankings with symptom-match evidence, and exports printable PDF summaries.

> **Medical Disclaimer:** DiagnoWise is an educational ML project and is **not** a clinically validated diagnostic tool. Predictions reflect statistical patterns in a 304-profile symptom dataset and must not replace consultation with a licensed healthcare professional.

---

## 1. Project Overview & Problem Statement

Many introductory symptom-checker projects train classifiers directly on duplicated CSV files and report 99–100% validation accuracy caused by exact row leakage across train/test splits, while failing badly when real users enter only 2–3 symptoms instead of full 8–17 symptom profiles.

DiagnoWise solves both issues by:
1. Auditing and deduplicating the symptom dataset prior to splitting (`4,920 -> 304` unique symptom profiles) and removing zero-variance columns (`fluid_overload`, leaving `131` active binary features).
2. Benchmarking 7 classification algorithms under **strict zero-leakage 80/20 stratified holdout**, **5-fold stratified cross-validation**, and **partial-symptom (2–3 symptom) evaluation**.
3. Deploying a **Soft Voting Ensemble** (`MultinomialNB + RandomForest + LogisticRegression`) inside a clean multi-page Streamlit application with interactive probability charts, symptom-alignment explanations, and dynamic PDF report generation.

---

## 2. Project Objectives

- Eliminate duplicate-row data leakage and build a reproducible training/evaluation pipeline.
- Compare interpretable and ensemble classifiers fairly using Accuracy, Macro F1, Log Loss, overfitting gap, and partial-symptom Top-3 recall.
- Provide an intuitive symptom selection interface with domain filtering, quick sample cases, uncertainty warnings, and downloadable PDF summaries.
- Maintain clean modular separation across data loading, training, evaluation, inference, PDF export, UI pages, and automated tests.

---

## 3. Technology Stack

| Layer | Technologies Used |
| :--- | :--- |
| **Language** | Python 3.10+ |
| **Web Application** | Streamlit (`st.navigation`, `st.Page`, `st.pills`, native Light/Dark theming via `.streamlit/config.toml`) |
| **Visualization** | Altair (Vega-Lite interactive bar charts) |
| **Machine Learning** | Scikit-Learn (`VotingClassifier`, `MultinomialNB`, `RandomForestClassifier`, `LogisticRegression`, `CalibratedClassifierCV` + `LinearSVC`, `GradientBoostingClassifier`, `DecisionTreeClassifier`) |
| **Data Processing & Serialization** | Pandas, NumPy, Joblib, PyYAML |
| **PDF Reporting** | FPDF2 |
| **Automated Testing** | `pytest`, Streamlit `AppTest` |

---

## 4. Dataset Description & Audit Findings

The raw CSV files (`dataset/training_data.csv` and `dataset/test_data.csv`) contain **41 disease classes** and **132 raw binary symptom columns**. An independent data audit uncovered three critical quality issues:

1. **93.82% Row Duplication in `training_data.csv`:** Out of `4,920` raw rows, `4,616` are exact duplicates (each of the `304` unique profiles is repeated 12–24 times so every class has 120 rows). Splitting before deduplication leaks identical rows into validation.
2. **97.62% Overlap in `test_data.csv`:** `41` out of `42` rows in `test_data.csv` already appear identically in `training_data.csv`.
3. **Zero-Variance Duplicate Feature:** `fluid_overload` is `0` across all rows in both train and test, whereas `fluid_overload.1` is active for `Alcoholic hepatitis`. `ml/data_loader.py` drops `fluid_overload` and formats `fluid_overload.1` cleanly as `Fluid Overload`, yielding **131 active binary symptom features**.

**Dataset Limitations:**
- Small unique sample size (`304` unique profiles; `5` to `10` profiles per disease, mean `7.41`).
- Purely binary features (`{0, 1}`) without symptom duration, intensity, patient age, vitals, or lab tests.
- Profiles are synthetic/template-derived rather than real longitudinal EHR records.

---

## 5. Project Architecture

```text
DiagnoWise/
├── app.py                              # Main Streamlit entrypoint (st.navigation)
├── streamlit_app.py                    # Alternate entrypoint wrapper
├── infer.py                            # CLI inference tool
├── config.yaml                         # Reproducible ML & dataset configuration
├── requirements.txt                    # Exact runtime & test dependencies
├── run_app.bat                         # Windows 1-click launcher
├── .streamlit/
│   └── config.toml                     # Native Light/Dark clinical theme
├── app_pages/
│   ├── symptom_checker.py              # Symptom intake, assessment, Altair chart & PDF
│   ├── model_analytics.py              # Dataset audit & 7-model benchmark dashboard
│   └── architecture_about.py           # Pipeline diagram, tech stack & limitations
├── ml/
│   ├── data_loader.py                  # Cleaning, deduplication, audit & symptom catalog
│   ├── train.py                        # Leakage-free training, CV & serialization
│   ├── evaluate.py                     # Holdout & partial-symptom evaluation runner
│   ├── predictor.py                    # Validation, Top-K inference & explainability
│   └── disease_db.py                   # 41 condition profiles, precautions & specialists
├── utils/
│   ├── app_state.py                    # Streamlit caching & session state helpers
│   └── streamlit_pdf.py                # Dynamic-layout FPDF2 report generator
├── dataset/
│   ├── training_data.csv               # Raw training CSV (4,920 rows)
│   └── test_data.csv                   # Raw reference test CSV (42 rows)
├── saved_model/
│   ├── *.joblib                        # Serialized trained model binaries
│   ├── model_metadata.json             # Active features, classes, audit & CV metrics
│   └── evaluation_report.json          # Detailed per-model holdout metrics
├── tests/
│   ├── test_ml_pipeline.py             # Unit tests for data, ML, validation & PDF
│   └── test_streamlit_app.py           # Headless Streamlit AppTest UI tests
├── docs/
│   ├── technical_documentation.md      # Beginner-friendly ML pipeline deep dive
│   ├── architecture_diagram.mermaid
│   ├── data_flow_diagram.mermaid
│   ├── project_report.md
│   ├── system_design.md
│   ├── installation_guide.md
│   └── user_manual.md
├── deployment/
│   ├── Dockerfile
│   ├── render.yaml
│   └── railway.json
└── DiagnoWise_Interview_Preparation.md # Interview Q&A + resume bullet points
```

---

## 6. ML Workflow & Model Selection

1. **Deduplication & Feature Filtering (`ml/data_loader.py`):** Remove `Unnamed:*` columns, strip target whitespace, deduplicate (`4,920 -> 304`), and drop zero-variance `fluid_overload` (`132 -> 131` features).
2. **Leakage-Free Splitting (`ml/train.py`):**
   - **80/20 Stratified Holdout:** `243` train / `61` unseen test profiles covering all `41` diseases (`random_state=42`).
   - **5-Fold Stratified Cross-Validation:** Evaluated across all `304` unique profiles.
   - **Partial-Symptom Stress Test:** Masks held-out profiles down to `2–3` random active symptoms to measure real-world Symptom Checker usability.
3. **Production Refit:** After holdout and CV validation, models are refitted on all `304` deduplicated profiles and serialized to `saved_model/`.

### Verified Leakage-Free Evaluation Results

| Model | Holdout Acc | 5-Fold CV Acc | CV Macro F1 | Holdout Log Loss | Partial (2–3) Top-1 | Partial (2–3) Top-3 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Soft Voting Ensemble (Default)** | **100.00%** | **100.00% (±0.00%)** | **1.0000** | 0.1117 | **86.85%** | **97.03%** |
| **Multinomial Naive Bayes (`alpha=0.2`)** | 98.36% | 99.67% (±0.66%) | 0.9974 | **0.0290** | 84.55% | **97.04%** |
| **Calibrated Linear SVM (`C=0.5`)** | 100.00% | 100.00% (±0.00%) | 1.0000 | 0.1750 | 76.27% | 85.52% |
| **Random Forest (`n=200`)** | 100.00% | 100.00% (±0.00%) | 1.0000 | 0.2498 | 62.78% | 82.90% |
| **Logistic Regression (`C=2.0`)** | 100.00% | 100.00% (±0.00%) | 1.0000 | 0.1675 | 57.23% | 72.39% |
| **Gradient Boosting (`n=100`)** | 83.61% | 81.25% (±3.06%) | 0.7529 | 0.9479 | 45.73% | 51.64% |
| **Decision Tree (`entropy`)** | 55.74% | 44.73% (±3.27%) | 0.3712 | 15.9537 | 12.17% | 16.78% |

### Overfitting & Model Selection Analysis

- **Why Decision Tree failed (`100%` train vs. `44.73%` CV):** Without duplicate leakage, an unconstrained single tree memorizes narrow paths across 41 classes and fails whenever a leave-one-symptom-out profile appears in validation (`44.26%` holdout overfitting gap).
- **Why Gradient Boosting struggled (`100%` train vs. `81.25%` CV):** Fitting 41 one-vs-rest shallow trees per boosting stage on only 5–10 unique profiles per class leads to high variance (`16.39%` holdout overfitting gap).
- **Why Soft Voting Ensemble (`MNB + RF + LR`, weights `[2, 1, 1]`) was selected:** Discriminative models (`RF`, `LogReg`) treat unselected symptoms (`0`) as negative evidence, hurting predictions when users only pick 2–3 symptoms. `MultinomialNB` scores strictly on observed `1` features. Blending `MNB (weight=2)` with `RF` and `LogReg` achieves **100.00% full-profile CV accuracy**, **97.03% Top-3 recall on 2–3 symptoms**, and well-calibrated uncertainty probabilities.

---

## 7. Installation & Local Execution

```bash
# 1. Clone the repository
git clone https://github.com/mehuldangda/DiagnoWise-ML.git
cd DiagnoWise-ML

# 2. Install dependencies
pip install -r requirements.txt

# 3. (Optional) Re-run leakage-free training & evaluation
python -m ml.train
python -m ml.evaluate

# 4. Run automated test suite (15 tests including Streamlit AppTest)
python -m pytest -v

# 5. Launch the Streamlit application
streamlit run app.py
```

Or run CLI inference directly:

```bash
python infer.py itching skin_rash nodal_skin_eruptions
```

---

## 8. Limitations & Future Improvements

- **Current Limitations:** Synthetic/small unique profile dataset (`304` rows), binary-only symptom representation (`0`/`1`), and lack of demographic/clinical vitals in the ML feature matrix.
- **Future Improvements:**
  - Integrate larger real-world, clinically reviewed symptom-disease datasets with severity/duration encoding.
  - Incorporate age, biological sex, and vital signs directly into the trained feature pipeline (currently collected only for intake context & PDF reporting).
  - Add probabilistic calibration curves and symptom-importance explanations (e.g., next-best symptom questions to narrow differential diagnoses).
