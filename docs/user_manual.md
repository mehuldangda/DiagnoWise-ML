# User Manual - DiagnoWise ML

## 1. Symptom Checker
1. Open the **Symptom checker** page (default landing view).
2. Optionally enter patient intake details (Name, Age, Biological sex) for the downloadable PDF summary, and select an ML classifier (defaults to **Soft Voting Ensemble (Recommended)**).
3. Select observed symptoms using:
   - **Quick sample cases** (one-click preset symptom profiles),
   - **Search all 131 symptoms** autocomplete multiselect, or
   - **Browse by clinical category** + multi-select symptom pills.
4. Click **Run risk assessment** to view:
   - Primary condition, probability score, clinical severity, and uncertainty alerts (if `< 3` symptoms or `< 40%` probability),
   - Top-3 differential probability Altair bar chart and comparison table,
   - Selected symptom profile alignment badges, precautions, and specialist recommendation,
   - **Download clinical PDF report** button.

## 2. Model Benchmark & Audit
Navigate to **Model benchmark & audit** in the sidebar to inspect the dataset audit (`4,920 -> 304` unique profiles, `41/42` original test overlap), 7-model benchmark table, Altair comparison chart, and overfitting analysis.

## 3. Architecture & Safety
Navigate to **Architecture & safety** for the end-to-end pipeline overview, technology stack, and dataset/clinical limitations.
