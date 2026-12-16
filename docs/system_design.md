# System Design Document - DiagnoWise ML

## 1. Functional & Non-Functional Requirements
- **FR1 (Symptom Catalog):** Serve 131 active symptoms grouped into 11 clinical domains with search and pill filtering.
- **FR2 (Leakage-Free Training & Evaluation):** Deduplicate profiles before splitting, evaluate across 80/20 holdout, 5-fold CV, and 2–3 symptom partial inputs.
- **FR3 (Differential Risk Assessment):** Rank Top-3 probable conditions with probability scores, profile symptom alignment, severity, precautions, and specialist guidance.
- **FR4 (PDF Report Export):** Generate dynamic-layout printable PDF summaries via FPDF2.
- **NFR1 (Reproducibility):** Fixed `random_state: 42` in `config.yaml`, relative artifact paths, consistent feature ordering.
- **NFR2 (Safety):** Prominent educational-use disclaimers and low-specificity warnings when `< 3` symptoms or `< 40%` probability.

## 2. Module Responsibilities
- `ml/data_loader.py`: CSV cleaning, deduplication, zero-variance filtering, audit calculation, symptom categorization.
- `ml/train.py`: Multi-model training, holdout + CV + partial-input benchmarking, `.joblib` and JSON artifact export.
- `ml/evaluate.py`: Independent verification against holdout and partial-symptom splits.
- `ml/predictor.py`: Input validation, vector construction, Top-3 ranking, evidence matching.
- `ml/disease_db.py`: Clinical descriptions, display formatting, severity levels, precautions, and specialist mappings for all 41 conditions.
- `app.py` & `app_pages/`: Native Streamlit multi-page application with Altair visualizations.
- `utils/streamlit_pdf.py`: FPDF2 report builder.
