"""
DiagnoWise Architecture, Pipeline & Medical Safety Documentation Page.
"""

from __future__ import annotations

import streamlit as st

from ml.predictor import MEDICAL_DISCLAIMER

st.title("Architecture & methodology", anchor=False)
st.caption("End-to-end engineering design, symptom encoding, and responsible ML boundaries.")

st.subheader("System pipeline", anchor=False)

with st.container(border=True):
    st.markdown(
        """
        ```
        User Symptoms (131-symptom catalog)
                │
                ▼
        Input Validation & Normalization (ml/predictor.py)
        - Deduplicates inputs, checks vocabulary, tracks unmatched tokens
        - Builds ordered 131-dim binary vector x ∈ {0, 1}^131
                │
                ▼
        Trained Classifier Inference (saved_model/*.joblib)
        - Default: Soft Voting Ensemble (MultinomialNB + RandomForest + LogisticRegression)
        - Outputs calibrated probabilities across all 41 prognosis classes
                │
                ▼
        Clinical Knowledge Enrichment & Output (ml/disease_db.py + utils/streamlit_pdf.py)
        - Ranks Top-3 differential conditions + matching symptom evidence
        - Attaches description, severity tier, 4-step precautions, specialist referral
        - Exports dynamic-layout clinical summary PDF via FPDF2
        ```
        """
    )

col1, col2 = st.columns(2)
with col1:
    with st.container(border=True, height="stretch"):
        st.subheader("Technology stack", anchor=False)
        st.table(
            {
                "Language": "Python 3.10+",
                "Frontend & App": "Streamlit (`st.navigation`, `st.pills`, Altair)",
                "ML & Evaluation": "Scikit-Learn, NumPy, Pandas, Joblib",
                "PDF Export": "FPDF2",
                "Configuration": "PyYAML (`config.yaml`), `.streamlit/config.toml`",
                "Testing": "`pytest` & Streamlit `AppTest`",
            },
            border="horizontal",
        )

with col2:
    with st.container(border=True, height="stretch"):
        st.subheader("Known limitations & safety", anchor=False)
        st.markdown(
            """
            - **Synthetic / template-based dataset:** The underlying dataset contains 304 unique binary symptom profiles across 41 conditions (5–10 unique profiles per disease) without patient age, vitals, lab biomarkers, or symptom duration/severity.
            - **Binary symptom encoding:** Symptoms are encoded strictly as present (`1`) or absent (`0`), which cannot distinguish mild vs. severe presentations.
            - **Non-clinical status:** {disclaimer}
            """.format(disclaimer=MEDICAL_DISCLAIMER)
        )
