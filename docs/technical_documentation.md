# DiagnoWise Technical Documentation

A plain-language engineering guide explaining how DiagnoWise works internally, what issues were discovered during the ML audit, and why each design decision was made.

---

## 1. End-to-End Data & Prediction Flow

```text
dataset/training_data.csv (4,920 raw rows, 132 symptoms, 41 diseases)
        │
        ▼  ml/data_loader.py
Deduplicate exact rows (4,920 -> 304 unique profiles)
Drop zero-variance feature (`fluid_overload`) -> 131 active binary features
        │
        ▼  ml/train.py
1. 80/20 Stratified Holdout Split (243 train / 61 unseen test)
2. 5-Fold Stratified Cross-Validation (304 unique profiles)
3. Partial-Symptom Stress Test (2-3 random active symptoms per test row)
4. Refit validated models on 304 unique profiles -> saved_model/*.joblib
        │
        ▼  ml/predictor.py
User selects symptoms -> normalized & deduplicated -> 131-dim binary vector
-> model.predict_proba(vector) -> Top-3 ranked conditions + matching evidence
        │
        ▼  app_pages/symptom_checker.py + utils/streamlit_pdf.py
Interactive Streamlit UI (Altair bar chart, badges, disclaimers, FPDF2 export)
```

---

## 2. How Symptom Encoding Works

Machine learning classifiers require fixed-length numerical arrays, not variable-length lists of text strings.

1. During training, `ml/train.py` records the exact ordered list of `131` active symptom columns in `saved_model/model_metadata.json` (`"symptoms": [...]`).
2. At inference time (`ml/predictor.py`), `DiseasePredictor` builds a lookup dictionary mapping normalized lowercase symptom names to their column index `0..130`.
3. When a user selects `["itching", "skin_rash", "nodal_skin_eruptions"]`, the predictor creates a zero vector `np.zeros((1, 131))` and sets positions `0`, `1`, and `2` to `1.0`.
4. Keeping the exact column order from `model_metadata.json` guarantees training-inference consistency even if the user selects symptoms in any order or with mixed casing.

---

## 3. What Was Wrong With the Original Pipeline?

### Issue A: 93.82% Duplicate-Row Leakage
`dataset/training_data.csv` had `4,920` rows, but `4,616` were exact copies (`304` unique rows repeated 12–24 times each). Splitting `4,920` rows randomly placed identical copies in both train and validation, artificially giving Decision Tree and Gradient Boosting **100% validation accuracy**.

### Issue B: 97.62% Test Set Overlap
`dataset/test_data.csv` had `42` rows, and `41` of them were exact copies of rows in `training_data.csv`. Measuring test accuracy on `test_data.csv` only tested memorization.

### Issue C: Zero-Variance Column & Duplicate Label
Column `fluid_overload` was `0` in every single row, while `fluid_overload.1` held the actual active values for `Alcoholic hepatitis`. Also, `ml/disease_db.py` had trailing spaces on `"Diabetes "` and `"Hypertension "`. Both were cleaned up.

### Issue D: Partial-Symptom Blindness in Discriminative Models
Each unique training profile contains `3` to `17` active symptoms (mean `7.65`). When a user in the web app selects only `2` or `3` symptoms, tree and linear models interpret the remaining `128` zeros as strong negative evidence against diseases with many symptoms (for example, predicting `AIDS` or `Paralysis` for `high_fever + headache`).

---

## 4. Why Soft Voting Ensemble (`MNB + RF + LR`) Solves Partial Inputs

- **Multinomial Naive Bayes (`alpha=0.2`, weight `2`):** Under the Multinomial NB formulation, log-likelihood adds $\sum_i x_i \log P(x_i \mid y)$. Unselected symptoms have $x_i = 0$, so they add **zero penalty**. Only the symptoms the user actually reported contribute evidence! On 2–3 symptom queries, `MultinomialNB` achieves **97.04% Top-3 accuracy** (vs. **66.74%** for the original `RandomForest(n=10)` and **16.78%** for `DecisionTree`).
- **Random Forest (`n_estimators=200`, weight `1`) & Logistic Regression (`C=2.0`, weight `1`):** Provide strong non-linear and linear boundary refinement when more symptoms are available and smooth out extreme probability spikes when only 1–2 common symptoms are selected.
- **Combined Result:** `100.00%` 5-fold CV accuracy, `100.00%` 80/20 holdout accuracy, `1.0000` Macro F1, `0.1117` holdout log loss, and `97.03%` partial-symptom Top-3 recall.

---

## 5. Key Engineering Improvements

1. **Portable Metadata:** Removed hardcoded Windows paths (`D:\machine_learning\...`) from `model_metadata.json`.
2. **Dynamic PDF Layout (`utils/streamlit_pdf.py`):** Replaced hardcoded `y` pixel offsets with dynamic `pdf.get_y()` tracking so long symptom lists never overlap cards, and eliminated `fpdf2` `ln=` deprecation warnings.
3. **Native Streamlit Architecture (`app.py`, `app_pages/`):** Replaced raw HTML/CSS injection and 132 individual `st.button` reruns with `st.navigation`, `st.Page`, `st.multiselect`, `st.pills`, Altair charts, and `.streamlit/config.toml` theming.
4. **Automated Testing (`tests/`):** Added `pytest` coverage for data deduplication, input validation, all 6 selectable models, PDF generation, and headless UI verification via `st.testing.v1.AppTest`.
