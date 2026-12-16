"""
DiagnoWise Model Evaluation & Dataset Audit Analytics Page.
"""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from utils.app_state import get_evaluation_report, get_model_metadata

meta = get_model_metadata()
audit = meta.get("dataset_audit", {})
results = meta.get("results", {})
eval_report = get_evaluation_report()

st.title("Model benchmark & dataset audit", anchor=False)
st.caption(
    "Honest, leakage-free evaluation of 7 classification algorithms after removing "
    "4,616 duplicate training rows and verifying zero overlap between train and test splits."
)

# ------------------------------------------------------------------
# 1. Dataset Audit KPIs
# ------------------------------------------------------------------
st.subheader("Dataset audit findings", anchor=False)

with st.container(horizontal=True):
    st.metric(
        "Raw training rows",
        f"{audit.get('raw_train_rows', 4920):,}",
        delta=f"-{audit.get('duplicate_train_rows', 4616):,} duplicates ({audit.get('duplication_rate_pct', 93.82)}%)",
        delta_color="inverse",
        border=True,
    )
    st.metric(
        "Unique symptom profiles",
        str(audit.get("unique_train_profiles", 304)),
        delta=f"{audit.get('min_unique_profiles_per_class', 5)}-{audit.get('max_unique_profiles_per_class', 10)} per disease",
        delta_color="off",
        border=True,
    )
    st.metric(
        "Original test overlap",
        f"{audit.get('test_rows_present_in_train', 41)} / {audit.get('raw_test_rows', 42)}",
        delta=f"{audit.get('test_leakage_rate_pct', 97.62)}% leaked",
        delta_color="inverse",
        border=True,
    )
    st.metric(
        "Active features",
        str(audit.get("active_feature_count", 131)),
        delta=f"Removed {', '.join(audit.get('zero_variance_features_removed', ['fluid_overload']))}",
        delta_color="off",
        border=True,
    )

with st.container(border=True):
    st.markdown(
        """
        **Why naive evaluation was misleading:**
        - The raw `training_data.csv` repeats 304 unique symptom profiles up to 24 times each to reach 4,920 rows (exactly 120 rows per class). Splitting before deduplication places near-identical copies in both train and validation, inflating single-tree accuracy to 100%.
        - Similarly, 41 of the 42 rows in `test_data.csv` are exact copies of rows in `training_data.csv`.
        - After deduplicating first and dropping the always-zero `fluid_overload` column (`132 -> 131` active features), we evaluate on a strict **80/20 Stratified Holdout Split (243 train / 61 unseen test profiles)** and **5-Fold Stratified Cross-Validation**, plus a **Partial-Symptom Benchmark (2–3 symptoms)** reflecting real user inputs.
        """
    )

# ------------------------------------------------------------------
# 2. Model Comparison Table & Charts
# ------------------------------------------------------------------
st.subheader("Leakage-free model comparison", anchor=False)

rows = []
for model_key, m in results.items():
    rows.append({
        "Model": m["display_name"],
        "Holdout Acc (%)": m["holdout_test_accuracy_pct"],
        "5-Fold CV Acc (%)": m["cv_accuracy_pct"],
        "CV Std (%)": m["cv_accuracy_std_pct"],
        "Overfit Gap (%)": m["overfitting_gap_pct"],
        "CV Macro F1": m["cv_macro_f1"],
        "Holdout Log Loss": m["holdout_log_loss"],
        "Partial(2-3) Top-1 (%)": m["cv_partial_top1_pct"],
        "Partial(2-3) Top-3 (%)": m["cv_partial_top3_pct"],
    })

bench_df = pd.DataFrame(rows).sort_values(
    by=["CV Macro F1", "Partial(2-3) Top-3 (%)"], ascending=[False, False]
)

st.dataframe(
    bench_df,
    column_config={
        "Holdout Acc (%)": st.column_config.NumberColumn(format="%.2f%%"),
        "5-Fold CV Acc (%)": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.2f%%"),
        "CV Std (%)": st.column_config.NumberColumn(format="±%.2f%%"),
        "Overfit Gap (%)": st.column_config.NumberColumn(format="%.2f%%"),
        "CV Macro F1": st.column_config.NumberColumn(format="%.4f"),
        "Holdout Log Loss": st.column_config.NumberColumn(format="%.4f"),
        "Partial(2-3) Top-1 (%)": st.column_config.NumberColumn(format="%.2f%%"),
        "Partial(2-3) Top-3 (%)": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.2f%%"),
    },
    hide_index=True,
)

chart_melted = bench_df.melt(
    id_vars=["Model"],
    value_vars=["5-Fold CV Acc (%)", "Partial(2-3) Top-1 (%)", "Partial(2-3) Top-3 (%)"],
    var_name="Benchmark",
    value_name="Score (%)",
)

comp_chart = (
    alt.Chart(chart_melted)
    .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
    .encode(
        x=alt.X("Model:N", sort=bench_df["Model"].tolist(), axis=alt.Axis(labelAngle=-20), title=None),
        y=alt.Y("Score (%):Q", scale=alt.Scale(domain=[0, 105])),
        xOffset="Benchmark:N",
        color=alt.Color("Benchmark:N", legend=alt.Legend(orient="top")),
        tooltip=["Model", "Benchmark", "Score (%)"],
    )
    .properties(height=340)
)
st.altair_chart(comp_chart)

# ------------------------------------------------------------------
# 3. Overfitting & Model Selection Rationale
# ------------------------------------------------------------------
col_a, col_b = st.columns(2)
with col_a:
    with st.container(border=True, height="stretch"):
        st.markdown("**Overfitting analysis**")
        st.markdown(
            """
            - **Decision Tree (`44.73%` CV, `44.26%` holdout overfit gap):** Memorizes exact training profiles (`100%` train) but collapses on unseen leave-one-symptom-out variants across 41 classes.
            - **Gradient Boosting (`81.25%` CV, `16.39%` holdout overfit gap):** Fits 41 one-vs-rest shallow trees per stage on small per-class counts (`5-10` profiles), causing noticeable variance.
            - **Soft Voting Ensemble (`100.00%` CV, `0.00%` gap):** Combines `MultinomialNB`, `RandomForest`, and `LogisticRegression` to maintain zero overfitting on full profiles while maximizing partial-symptom robustness.
            """
        )

with col_b:
    with st.container(border=True, height="stretch"):
        st.markdown("**Why Soft Voting Ensemble (`MNB + RF + LR`) is default**")
        st.markdown(
            """
            - **Handles partial user inputs naturally:** Standard discriminative models treat unselected symptoms (`0`) as negative evidence; `MultinomialNB` scores strictly on observed `1` features, raising Partial (2-3 symptoms) Top-3 accuracy from `66.7%` (original `RF n=10`) to **`97.03%`**.
            - **Calibrated Top-3 probabilities:** Blending `MultinomialNB (weight=2)`, `RandomForest (weight=1)`, and `LogisticRegression (weight=1)` avoids overconfident spikes on 1-2 vague symptoms while achieving `100.00%` accuracy and `1.0000` Macro F1 on full profiles.
            """
        )

# Optional detailed per-model misclassifications expander (guarded on open)
details_exp = st.expander("Inspect holdout misclassifications by model", icon=":material/troubleshoot:", on_change="rerun")
if details_exp.open:
    with details_exp:
        sel = st.selectbox(
            "Select model report",
            options=list(eval_report.keys()),
            format_func=lambda k: results[k]["display_name"],
            key="inspect_eval_model",
        )
        rep = eval_report[sel]
        st.write(f"Holdout misclassified samples: **{rep['holdout_misclassified_count']} / 61**")
        if rep["holdout_misclassified_examples"]:
            st.dataframe(pd.DataFrame(rep["holdout_misclassified_examples"]), hide_index=True)
        else:
            st.success("Zero misclassifications on the 61 unseen holdout profiles.", icon=":material/check_circle:")
