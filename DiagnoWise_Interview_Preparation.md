# DiagnoWise — Placement & Technical Interview Preparation Guide

This guide is grounded strictly in the actual audited codebase, dataset statistics, and verified evaluation metrics of your **DiagnoWise** project.

---

## 1. What problem does DiagnoWise solve?
DiagnoWise is an educational clinical decision-support system that takes user-reported symptoms (from a catalog of 131 clinical features), predicts the Top-3 most probable conditions across 41 diseases using a machine learning ensemble, highlights which symptoms align with each condition's clinical profile, recommends an appropriate medical specialist, and exports a printable PDF health summary.

---

## 2. Why did I choose this project?
- It addresses a relatable healthcare triage problem: helping users organize symptoms into structured differential possibilities and know which specialist (e.g., Dermatologist, Hepatologist, Endocrinologist) to consult.
- Technically, it gave me hands-on experience auditing a flawed ML dataset, uncovering hidden data leakage, fixing severe single-tree overfitting, handling sparse partial-input inference, and deploying a full Python web application with automated tests.

---

## 3. What is the actual technology stack?
- **Language:** Python 3.10+
- **Machine Learning & Data:** Scikit-Learn (`VotingClassifier`, `MultinomialNB`, `RandomForestClassifier`, `LogisticRegression`, `CalibratedClassifierCV` + `LinearSVC`, `GradientBoostingClassifier`, `DecisionTreeClassifier`), Pandas, NumPy, Joblib
- **Frontend & Visualization:** Streamlit (`st.navigation`, `st.Page`, `st.pills`, `.streamlit/config.toml`), Altair (Vega-Lite charts)
- **Utilities & Config:** FPDF2 (PDF generation), PyYAML (`config.yaml`)
- **Testing:** `pytest` and Streamlit `AppTest` (`st.testing.v1.AppTest`)

---

## 4. Explain the complete architecture.
The project is organized into clean modular layers:
1. **Data & Audit Layer (`ml/data_loader.py`):** Loads CSVs, strips trailing `Unnamed` columns and label whitespace, deduplicates identical profiles (`4,920 -> 304`), removes the zero-variance `fluid_overload` column (`132 -> 131`), and categorizes symptoms into 11 clinical domains.
2. **Training & Evaluation Layer (`ml/train.py`, `ml/evaluate.py`):** Evaluates 7 models on a zero-leakage 80/20 stratified holdout split (`243` train / `61` test), 5-fold stratified CV, and a 2–3 symptom partial-input benchmark before saving production `.joblib` artifacts and `model_metadata.json` to `saved_model/`.
3. **Inference & Knowledge Base Layer (`ml/predictor.py`, `ml/disease_db.py`):** Validates inputs, builds the ordered 131-dim binary vector, computes `predict_proba()`, ranks Top-3 predictions with matching symptom evidence, and attaches clinical descriptions, 4-step precautions, and disclaimers.
4. **Presentation & Export Layer (`app.py`, `app_pages/`, `utils/app_state.py`, `utils/streamlit_pdf.py`):** Multi-page Streamlit UI with cached model loading (`@st.cache_resource`), Altair differential charts, model audit analytics, and dynamic-layout PDF export.

---

## 5. Explain the dataset.
- **Raw CSV (`training_data.csv`):** `4,920` rows, `132` binary symptom features, `41` disease classes (`120` rows per class).
- **What the audit uncovered:**
  - `4,616` of `4,920` rows (`93.82%`) are exact duplicates — there are only **`304` unique symptom profiles** (`5` to `10` unique profiles per disease, mean `7.41`).
  - `41` of `42` rows in `test_data.csv` (`97.62%`) are exact copies already present in `training_data.csv`.
  - Column `fluid_overload` is `0` everywhere (zero variance), while `fluid_overload.1` is active for `Alcoholic hepatitis`.
- **Cleaned Dataset:** `304` unique profiles × `131` active binary features across `41` classes, with `3` to `17` active symptoms per profile (mean `7.65`) and `0` conflicting labels.

---

## 6. How does symptom encoding work?
DiagnoWise uses **multi-hot binary encoding** (a 131-dimensional vector $x \in \{0, 1\}^{131}$). Each index corresponds to a specific symptom column in the exact order saved in `saved_model/model_metadata.json`. During inference, user inputs are normalized (trimmed and lowercased), deduplicated, and mapped via a lookup dictionary to set matching indices to `1.0` and all others to `0.0`.

---

## 7. Which ML algorithms were evaluated?
Seven algorithms were benchmarked under identical zero-leakage splits:
1. **Soft Voting Ensemble (`MultinomialNB` + `RandomForest` + `LogisticRegression`)**
2. **Multinomial Naive Bayes (`alpha=0.2`)**
3. **Calibrated Linear SVM (`LinearSVC`, `C=0.5`)**
4. **Random Forest (`n_estimators=200`)**
5. **Logistic Regression (`C=2.0`)**
6. **Gradient Boosting (`n_estimators=100`, `max_depth=3`)**
7. **Decision Tree (`criterion="entropy"`)**

---

## 8. Why was the final model selected?
I selected the **Soft Voting Ensemble** (`MultinomialNB(alpha=0.2)` with weight `2`, `RandomForest(n_estimators=200)` with weight `1`, `LogisticRegression(C=2.0)` with weight `1`) for three reasons:
1. **Perfect full-profile accuracy without leakage:** `100.00%` on both the 61-sample holdout set and 5-fold stratified CV (`1.0000` Macro F1).
2. **Superior partial-symptom performance:** Real users select 2–3 symptoms, not 8–17. Standard discriminative models (`RandomForest`, `LogisticRegression`) penalize unselected symptoms (`0`), giving only `72.39%`–`82.90%` Top-3 accuracy on 2–3 symptom inputs. `MultinomialNB` only accumulates log-likelihood on observed `1` symptoms, lifting the ensemble's Partial (2–3) Top-3 accuracy to **`97.03%`** (Top-1: **`86.85%`**).
3. **Balanced uncertainty calibration:** Blending `MNB` with `RF` and `LR` prevents overconfident 99% predictions when only 1–2 generic symptoms (like `itching` or `high_fever + headache`) are selected.

---

## 9. What is overfitting?
Overfitting occurs when a model memorizes noise or specific patterns in the training data instead of learning generalizable relationships, resulting in very high training accuracy but poor validation/test accuracy.
- **Concrete example in DiagnoWise:** After removing duplicates, `DecisionTreeClassifier` achieved **100.00% training accuracy** but dropped to **55.74% holdout accuracy** (`44.73%` 5-fold CV, `0.3712` Macro F1) — a **44.26% overfitting gap**!

---

## 10. What is underfitting?
Underfitting occurs when a model is too simple or over-constrained to capture the true structure of the data, causing poor accuracy on **both** training and test sets. For instance, when we tested constraining a single `DecisionTree` to `max_depth=15` across `41` classes, training accuracy itself dropped to `52.39%` and CV accuracy to `43.42%` because a shallow single tree lacks enough leaf capacity for 41 distinct diseases.

---

## 11. How did I identify and address these issues?
1. **Identified leakage first:** Checking `df.duplicated().sum()` revealed `4,616` duplicate rows in `training_data.csv` and `41/42` overlap in `test_data.csv`, which had masked overfitting.
2. **Compared Train vs. Holdout & 5-Fold CV on deduplicated data:** This immediately exposed single-tree overfitting (`44.73%` CV) and Gradient Boosting variance (`81.25%` CV).
3. **Tested partial-symptom robustness:** Evaluated models when only 2–3 active symptoms are retained, revealing that `RandomForest(n=10)` from the original code only achieved `46.03%` Top-1 (`66.74%` Top-3), and replaced it with the `MNB + RF + LR` Soft Voting Ensemble (`97.03%` Top-3).

---

## 12. What is data leakage?
Data leakage happens when information from outside the training set (such as test/validation samples or target-derived statistics) influences model training, producing artificially optimistic metrics that fail in production.
- **In this project:** Splitting the raw `4,920`-row dataset before deduplication placed exact copies of validation profiles inside the training fold, and `test_data.csv` shared `41/42` exact rows with `training_data.csv`. Deduplicating **before** splitting (`ml/data_loader.py` -> `ml/train.py`) completely eliminated this leakage.

---

## 13. Explain the evaluation metrics.
- **Accuracy:** Fraction of exact top-1 predictions matching the true disease (`100.00%` holdout & CV for Soft Voting).
- **Macro F1-Score:** Unweighted average of F1 across all 41 diseases (`1.0000` for Soft Voting vs. `0.3712` for Decision Tree), ensuring small classes (`5` profiles) count equally with larger classes (`10` profiles).
- **Log Loss:** Measures probability calibration quality by penalizing confident wrong predictions (`0.1117` for Soft Voting vs. `15.9537` for Decision Tree).
- **Partial-Symptom Top-3 Accuracy:** Measures whether the true disease appears in the Top-3 differential recommendations when only 2–3 symptoms are given (`97.03%` CV for Soft Voting).

---

## 14. How does a prediction happen internally?
1. User clicks symptoms in `app_pages/symptom_checker.py` -> stored in `st.session_state.selected_symptoms`.
2. `DiseasePredictor.predict()` normalizes strings, validates against the 131-symptom vocabulary, and populates a `(1, 131)` NumPy float array.
3. The cached `VotingClassifier` runs `predict_proba()` across `MultinomialNB`, `RandomForest`, and `LogisticRegression`, returning a weighted average probability distribution over all 41 diseases.
4. `np.argsort(probs)[::-1][:3]` selects the Top-3 diseases, intersects the user's symptoms with each disease's known profile (`disease_symptoms`), attaches severity/precautions/specialist from `ml/disease_db.py`, flags low specificity if `< 3` symptoms or `< 40%` probability, and returns the structured result.

---

## 15. What challenges did the project involve?
- Diagnosing why every model in the original repo reported 97.6–100% accuracy and proving it was duplicate-row leakage.
- Designing a model that stays 100% accurate on full profiles **and** handles sparse 2–3 symptom inputs gracefully.
- Refactoring hardcoded PDF coordinates, trailing-space dictionary keys (`"Diabetes "`), zero-variance duplicate features (`fluid_overload`), and local Windows paths into a clean, tested, portable codebase.

---

## 16. What are the limitations?
- Only `304` unique symptom profiles exist (`5–10` per class), derived from a static template dataset rather than hospital EHR records.
- Symptoms are binary (`0`/`1`), ignoring severity, onset, duration, and co-morbidities.
- Patient age and biological sex are captured for intake context and PDF export only — they are not features in the trained model.
- Not clinically validated; cannot be used for real medical diagnosis.

---

## 17. What improvements can be made in the future?
- Train on larger, clinically verified datasets containing continuous vitals, age/sex, and symptom severity weights.
- Add interactive follow-up symptom questioning (information-gain / entropy reduction) to ask users clarifying questions when confidence is below `50%`.
- Add probability calibration reliability plots and CI/CD GitHub Actions running `pytest` on every commit.

---

## Resume Bullet Points (Verified & Interview-Defensible)

- **Audited and re-engineered** a 41-class disease risk assessment ML pipeline (`Python`, `Scikit-Learn`), uncovering and eliminating **93.8% duplicate-row training leakage** (`4,920 -> 304` unique profiles) and **97.6% train-test overlap** via stratified holdout and 5-fold cross-validation.
- **Designed a Soft Voting Ensemble** (`MultinomialNB + RandomForest + LogisticRegression`) across 131 active symptom features, achieving **100% holdout accuracy (1.00 Macro F1)** on full profiles and improving **2–3 symptom partial-input Top-3 recall to 97.0%** (up from 66.7% in the baseline Random Forest).
- **Built and tested a multi-page Streamlit application** featuring `Altair` differential probability charts, symptom-profile matching, dynamic `FPDF2` clinical PDF export, and a **15-test automated `pytest` + `AppTest` suite**.
