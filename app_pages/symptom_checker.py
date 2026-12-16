"""
DiagnoWise Symptom Checker & Clinical Risk Assessment Page.
"""

from __future__ import annotations

from datetime import datetime

import altair as alt
import pandas as pd
import streamlit as st

from ml.predictor import AVAILABLE_MODELS, MEDICAL_DISCLAIMER
from utils.app_state import (
    SAMPLE_CLINICAL_CASES,
    get_predictor_engine,
    get_symptoms_catalog,
    init_session_state,
)
from utils.streamlit_pdf import generate_health_report_pdf

init_session_state()
catalog = get_symptoms_catalog()
all_symptoms = catalog["symptoms"]
categories = catalog["categories"]
symptom_labels = {item["key"]: item["label"] for item in all_symptoms}
valid_keys = set(symptom_labels.keys())

if st.session_state.active_category not in categories and categories:
    st.session_state.active_category = categories[0]


def _sync_from_multiselect() -> None:
    st.session_state.selected_symptoms = [
        k for k in st.session_state.symptom_multiselect if k in valid_keys
    ]


def _sync_from_category_pills(cat_keys: list[str], pill_key: str) -> None:
    picked_in_cat = set(st.session_state.get(pill_key) or [])
    cat_key_set = set(cat_keys)
    preserved = [k for k in st.session_state.selected_symptoms if k not in cat_key_set]
    updated = preserved + [k for k in cat_keys if k in picked_in_cat]
    st.session_state.selected_symptoms = updated
    st.session_state.symptom_multiselect = list(updated)


def _apply_sample_case(case_name: str | None) -> None:
    if not case_name or case_name not in SAMPLE_CLINICAL_CASES:
        return
    chosen = [k for k in SAMPLE_CLINICAL_CASES[case_name] if k in valid_keys]
    st.session_state.selected_symptoms = chosen
    st.session_state.symptom_multiselect = list(chosen)


def _clear_symptoms() -> None:
    st.session_state.selected_symptoms = []
    st.session_state.symptom_multiselect = []
    st.session_state.prediction_result = None


def _run_assessment() -> None:
    if not st.session_state.selected_symptoms:
        return
    predictor = get_predictor_engine(st.session_state.selected_model)
    result = predictor.predict(st.session_state.selected_symptoms)

    p_name = str(st.session_state.get("patient_name") or "").strip() or "Anonymous Patient"
    p_age = int(st.session_state.get("patient_age") or 28)
    p_gender = str(st.session_state.get("patient_gender") or "Male")

    result["patient_name"] = p_name
    result["patient_age"] = p_age
    result["patient_gender"] = p_gender
    st.session_state.prediction_result = result

    history_entry = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "patient": f"{p_name} ({p_age}y, {p_gender})",
        "prediction": result["primary_prediction"],
        "confidence": result["confidence_percentage"],
        "symptoms_count": result["matched_symptoms_count"],
        "model": result["model_display_name"],
        "result": result,
    }
    st.session_state.history = [history_entry] + st.session_state.history[:9]


# ------------------------------------------------------------------
# Header & Educational Medical Disclaimer
# ------------------------------------------------------------------
st.title("Symptom checker & risk assessment", anchor=False)
st.caption(
    "Select observed symptoms across 131 clinical features to evaluate top differential "
    "predictions across 41 conditions using our leakage-free ML ensemble."
)
st.info(MEDICAL_DISCLAIMER, icon=":material/medical_information:")

# ------------------------------------------------------------------
# 1. Patient Intake & Model Selection
# ------------------------------------------------------------------
with st.container(border=True):
    st.subheader("Patient intake & classifier", anchor=False)
    col_name, col_age, col_gender, col_model = st.columns([2.2, 1.0, 1.4, 2.4])
    with col_name:
        st.text_input(
            "Patient name (optional)",
            placeholder="e.g. Aarav Sharma",
            key="patient_name",
        )
    with col_age:
        st.number_input(
            "Age (years)",
            min_value=1,
            max_value=120,
            step=1,
            key="patient_age",
        )
    with col_gender:
        st.selectbox(
            "Biological sex",
            options=["Male", "Female", "Other", "Prefer not to say"],
            key="patient_gender",
        )
    with col_model:
        st.selectbox(
            "ML classifier",
            options=list(AVAILABLE_MODELS.keys()),
            format_func=lambda k: AVAILABLE_MODELS[k],
            key="selected_model",
        )

# ------------------------------------------------------------------
# 2. Symptom Selection Workspace
# ------------------------------------------------------------------
with st.container(border=True):
    st.subheader("Select observed symptoms", anchor=False)

    # Quick sample cases for easy demonstration
    with st.container(horizontal=True, vertical_alignment="center"):
        st.caption("Quick sample cases:")
        for case_title in SAMPLE_CLINICAL_CASES:
            st.button(
                case_title,
                key=f"sample_{case_title}",
                icon=":material/bolt:",
                on_click=_apply_sample_case,
                args=(case_title,),
            )

    # Searchable multiselect across all 131 symptoms
    st.session_state.symptom_multiselect = list(st.session_state.selected_symptoms)
    st.multiselect(
        "Search all 131 symptoms",
        options=[item["key"] for item in all_symptoms],
        format_func=lambda k: symptom_labels.get(k, k),
        key="symptom_multiselect",
        on_change=_sync_from_multiselect,
        placeholder="Type to search (e.g., high fever, skin rash, joint pain, headache)...",
    )

    # Clinical domain filter + fast pill selector
    active_cat = st.selectbox(
        "Browse by clinical category",
        options=categories,
        key="active_category",
    )
    cat_items = [s for s in all_symptoms if s["category"] == active_cat]
    cat_keys = [s["key"] for s in cat_items]
    pill_key = f"cat_pills_{active_cat}"
    st.session_state[pill_key] = [k for k in st.session_state.selected_symptoms if k in cat_keys]

    st.pills(
        f"Symptoms in {active_cat}",
        options=cat_keys,
        format_func=lambda k: symptom_labels.get(k, k),
        selection_mode="multi",
        key=pill_key,
        on_change=_sync_from_category_pills,
        args=(cat_keys, pill_key),
    )

    selected_count = len(st.session_state.selected_symptoms)
    with st.container(horizontal=True, vertical_alignment="center"):
        st.markdown(f"**Selected symptoms ({selected_count}):**")
        if selected_count > 0:
            badges = " ".join(
                f":teal-badge[{symptom_labels.get(k, k)}]"
                for k in st.session_state.selected_symptoms
            )
            st.markdown(badges)
        else:
            st.caption("None selected yet.")

    with st.container(horizontal=True, horizontal_alignment="right"):
        st.button(
            "Clear selection",
            icon=":material/clear_all:",
            disabled=(selected_count == 0),
            on_click=_clear_symptoms,
        )
        run_clicked = st.button(
            f"Run risk assessment ({selected_count} selected)",
            type="primary",
            icon=":material/analytics:",
            disabled=(selected_count == 0),
            key="run_assessment_btn",
        )

if run_clicked:
    try:
        _run_assessment()
    except Exception as exc:
        st.error(f"Prediction failed: {exc}", icon=":material/error:")

# ------------------------------------------------------------------
# 3. Diagnostic Report Output
# ------------------------------------------------------------------
result = st.session_state.prediction_result
if result:
    st.subheader("Diagnostic risk assessment report", anchor=False)

    if result.get("uncertainty_note"):
        st.warning(result["uncertainty_note"], icon=":material/warning:")

    # Top KPI summary row
    with st.container(horizontal=True):
        st.metric(
            "Primary predicted condition",
            result["primary_prediction"],
            border=True,
        )
        st.metric(
            "Model probability",
            f"{result['confidence_percentage']}%",
            delta=f"{result['confidence_tier']} confidence",
            border=True,
        )
        st.metric(
            "Clinical severity",
            result["severity"],
            border=True,
        )
        st.metric(
            "Evaluated symptoms",
            str(result["matched_symptoms_count"]),
            delta=result["model_display_name"],
            delta_color="off",
            border=True,
        )

    col_left, col_right = st.columns([1.05, 1.0])

    with col_left:
        with st.container(border=True, height="stretch"):
            st.markdown("**Top 3 differential predictions**")
            top3 = result.get("top_3_predictions", [])
            chart_df = pd.DataFrame(
                [
                    {
                        "Condition": item["disease"],
                        "Probability (%)": item["probability"],
                        "Specialist": item["doctor"],
                        "Matching Symptoms": len(item.get("supporting_symptoms", [])),
                    }
                    for item in top3
                ]
            )
            chart = (
                alt.Chart(chart_df)
                .mark_bar(cornerRadiusEnd=6)
                .encode(
                    x=alt.X("Probability (%):Q", scale=alt.Scale(domain=[0, 100]), title="Probability (%)"),
                    y=alt.Y("Condition:N", sort="-x", title=None),
                    color=alt.condition(
                        alt.datum["Condition"] == result["primary_prediction"],
                        alt.value("#0D9488"),
                        alt.value("#64748B"),
                    ),
                    tooltip=["Condition", "Probability (%)", "Specialist", "Matching Symptoms"],
                )
                .properties(height=180)
            )
            st.altair_chart(chart)

            st.dataframe(
                chart_df,
                column_config={
                    "Probability (%)": st.column_config.ProgressColumn(
                        "Probability (%)", min_value=0, max_value=100, format="%.2f%%"
                    ),
                },
                hide_index=True,
            )

    with col_right:
        with st.container(border=True, height="stretch"):
            st.markdown(f"**About {result['primary_prediction']}**")
            st.write(result["description"])

            # Explainability: which selected symptoms align with this condition's profile
            supporting = set(result.get("supporting_symptoms", []))
            matched_keys = result.get("matched_symptoms", [])
            if matched_keys:
                st.markdown("**Selected symptom alignment**")
                alignment_badges = []
                for sym_key in matched_keys:
                    lbl = symptom_labels.get(sym_key, sym_key)
                    if sym_key in supporting:
                        alignment_badges.append(f":green-badge[{lbl} (profile match)]")
                    else:
                        alignment_badges.append(f":gray-badge[{lbl}]")
                st.markdown(" ".join(alignment_badges))

            st.markdown(f"**Recommended specialist:** :blue-badge[{result['recommended_doctor']}]")
            st.markdown("**General precautions**")
            for idx, step in enumerate(result.get("precautions", []), start=1):
                st.markdown(f"{idx}. {step}")

            try:
                pdf_bytes = generate_health_report_pdf(result)
                safe_name = result["patient_name"].replace(" ", "_")
                safe_pred = result["primary_prediction"].replace(" ", "_")
                st.download_button(
                    label="Download clinical PDF report",
                    data=pdf_bytes,
                    file_name=f"DiagnoWise_Report_{safe_name}_{safe_pred}.pdf",
                    mime="application/pdf",
                    type="primary",
                    icon=":material/download:",
                    width="stretch",
                )
            except Exception as pdf_err:
                st.error(f"PDF export unavailable: {pdf_err}")

# ------------------------------------------------------------------
# 4. Session Prediction History
# ------------------------------------------------------------------
if st.session_state.history:
    with st.expander(f"Recent session assessments ({len(st.session_state.history)})", icon=":material/history:"):
        hist_rows = [
            {
                "Time": item["timestamp"],
                "Patient": item["patient"],
                "Predicted Condition": item["prediction"],
                "Probability (%)": item["confidence"],
                "Symptoms": item["symptoms_count"],
                "Classifier": item["model"],
            }
            for item in st.session_state.history
        ]
        st.dataframe(
            pd.DataFrame(hist_rows),
            column_config={
                "Probability (%)": st.column_config.NumberColumn("Probability (%)", format="%.2f%%"),
            },
            hide_index=True,
        )
        if st.button("Clear session history", icon=":material/delete_sweep:"):
            st.session_state.history = []
            st.rerun()
