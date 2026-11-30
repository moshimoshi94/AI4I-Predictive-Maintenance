"""AI4I predictive maintenance classroom prototype, based on executed Phase 3/4 research artifacts."""
from pathlib import Path
import pandas as pd
import streamlit as st
import joblib

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "random_forest_threshold_bundle.joblib"
RESULTS = ROOT / "results"
ASSETS = ROOT / "assets"

st.set_page_config(page_title="AI4I | Equipment Failure Research", page_icon="⚙️", layout="wide")
st.markdown("""<style>
.block-container {padding-top: 1.75rem; max-width: 1150px;}
.hero {padding:1.2rem 1.4rem; border:1px solid #d9e3ef; border-radius:15px; background:#f5f9ff; color:#172a45;}
.hero h2 {margin:0 0 .4rem 0;}
.hero p {margin:.2rem 0;}
.smallnote {font-size:.88rem; color:#667085;}
</style>""", unsafe_allow_html=True)

@st.cache_resource
def load_bundle():
    # Only load the trusted model bundled from this project's executed Colab notebook.
    return joblib.load(MODEL_PATH)

@st.cache_data
def read_csv(name):
    return pd.read_csv(RESULTS / name)

bundle = load_bundle()
model = bundle["pipeline"]
selected_threshold = float(bundle["decision_threshold"])
expected_features = list(bundle["features"])
required_features = ["Type", "Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]
if expected_features != required_features:
    st.error("Unexpected feature schema. Check that the supplied model bundle matches Phase 4.")
    st.stop()

st.markdown("""<div class="hero"><h2>⚙️ Industrial Equipment Failure Classification</h2>
<p>AI4I 2020 • Machine Learning Research Demonstrator</p>
<p class="smallnote">SQU INFS6212 Data Analytics for Business | Random Forest • Training-optimized threshold</p></div>""", unsafe_allow_html=True)
st.caption("Academic demonstration using synthetic operating observations—not a validated industrial warning system or a prediction of failure timing.")

page_predict, page_results, page_methods = st.tabs(["🔎 Predict a case", "📊 Experimental results", "📘 Methodology & limitations"])
with page_predict:
    st.subheader("Enter one observation")
    st.write("Choose operating measurements, then run the **saved Phase 4 Random Forest** to obtain a classification score. These are example inputs, not a real machine's live measurements.")
    with st.form("prediction_form"):
        a,b,c = st.columns(3)
        with a:
            equipment_type = st.selectbox("Product type", ["L", "M", "H"], index=1, help="L = low, M = medium, H = high product category.")
            air = st.number_input("Air temperature (K)", min_value=250.0, max_value=400.0, value=300.0, step=0.1, format="%.1f")
        with b:
            process = st.number_input("Process temperature (K)", min_value=250.0, max_value=450.0, value=310.0, step=0.1, format="%.1f")
            rpm = st.number_input("Rotational speed (rpm)", min_value=1, max_value=10000, value=1500, step=10)
        with c:
            torque = st.number_input("Torque (Nm)", min_value=0.0, max_value=200.0, value=40.0, step=0.5, format="%.1f")
            wear = st.number_input("Tool wear (min)", min_value=0, max_value=1000, value=100, step=5)
        submitted = st.form_submit_button("Evaluate observation", type="primary", use_container_width=True)

    if submitted:
        observation = pd.DataFrame([{
            "Type":equipment_type, "Air temperature [K]":air,
            "Process temperature [K]":process, "Rotational speed [rpm]":rpm,
            "Torque [Nm]":torque, "Tool wear [min]":wear
        }], columns=expected_features)
        score = float(model.predict_proba(observation)[0, 1])
        predicted_failure = score >= selected_threshold
        st.divider()
        st.subheader("Classification output")
        left,mid,right = st.columns(3)
        left.metric("Model failure score", f"{score:.1%}")
        mid.metric("Selected threshold", f"{selected_threshold:.2f}")
        right.metric("Predicted class", "Failure (1)" if predicted_failure else "No failure (0)")
        st.progress(min(max(score,0.),1.), text=f"Model score: {score:.1%}")
        if predicted_failure:
            st.warning("The model classifies this synthetic operating observation as a **failure** at the research threshold.")
        else:
            st.success("The model classifies this synthetic operating observation as **no failure** at the research threshold.")
        st.info("This score is a model output, **not a verified or calibrated real-world failure probability**. It does not estimate when a future failure would occur. Do not use it to operate or maintain actual equipment.")
        with st.expander("Input observation and classification rule"):
            st.dataframe(observation, hide_index=True, use_container_width=True)
            st.write(f"Failure classification when model score ≥ {selected_threshold:.2f}. The score comes from the saved Random Forest pipeline; values are not retrained or manually generated.")
    else:
        st.info("Complete the input form and select **Evaluate observation** to see a prediction.")

with page_results:
    st.subheader("Measured results from executed notebooks")
    comparisons = read_csv("test_model_comparison.csv")
    thresholds = read_csv("test_threshold_comparison.csv")
    default = thresholds.loc[thresholds["Strategy"] == "Default (0.50)"].iloc[0]
    optimized = thresholds.loc[thresholds["Strategy"] == "Training-OOF-selected"].iloc[0]
    k1,k2,k3,k4 = st.columns(4)
    k1.metric("Random Forest AP", f"{float(optimized['Average precision']):.3f}")
    k2.metric("Default recall", f"{float(default['Recall']):.1%}")
    k3.metric("Optimized recall", f"{float(optimized['Recall']):.1%}", delta=f"{(float(optimized['Recall'])-float(default['Recall']))*100:.2f} pp")
    k4.metric("Optimized F2", f"{float(optimized['F2']):.3f}")
    st.markdown("#### Test-set model comparison (threshold 0.50)")
    st.dataframe(comparisons.style.format({c:"{:.3f}" for c in comparisons.columns if c != "Model"}),hide_index=True,use_container_width=True)
    st.caption("Test partition: n = 2,000; positive/failure observations = 68. AP is reported as ‘Average precision (PR-AUC)’ in Phase 3.")
    st.markdown("#### Decision threshold experiment")
    cols=["Strategy", "Threshold", "Accuracy", "Precision", "Recall", "F1", "F2", "MCC", "TN", "FP", "FN", "TP"]
    st.dataframe(thresholds[cols].style.format({"Threshold":"{:.2f}","Accuracy":"{:.3f}","Precision":"{:.3f}","Recall":"{:.3f}","F1":"{:.3f}","F2":"{:.3f}","MCC":"{:.3f}"}),hide_index=True,use_container_width=True)
    st.image(str(ASSETS / "test_confusion_matrices.png"),caption="Phase 4: confusion matrices for thresholds 0.50 and training-selected 0.24",use_container_width=True)
    st.image(str(ASSETS / "training_threshold_tradeoff.png"),caption="Phase 4: threshold sweep using out-of-fold training predictions",use_container_width=True)
    st.markdown("#### Model feature dependence")
    st.image(str(ASSETS / "permutation_importance.png"),caption="Phase 3: test-set permutation importance; exploratory, not causal",use_container_width=True)
    st.warning("The original test partition was examined in Phase 3 and reused for the Phase 4 threshold comparison. The apparent gain is exploratory, not independent confirmation.")
    with st.expander("Download reproducible result tables"):
        for name in ["test_model_comparison.csv","cross_validation_results.csv","test_threshold_comparison.csv","fold_threshold_stability.csv","permutation_importance.csv"]:
            st.download_button(name,(RESULTS/name).read_bytes(),file_name=name,mime="text/csv",key=f"download_{name}")

with page_methods:
    st.subheader("Research design and interpretation")
    st.markdown(f"""**Source:** AI4I 2020 Predictive Maintenance Dataset (UCI Machine Learning Repository), synthetic data, CC BY 4.0.

**Target:** `Machine failure` (0 = no failure; 1 = failure).

**Predictors:** `Type`, `Air temperature [K]`, `Process temperature [K]`, `Rotational speed [rpm]`, `Torque [Nm]`, `Tool wear [min]`.

**Excluded to prevent leakage:** `UDI`, `Product ID`, `TWF`, `HDF`, `PWF`, `OSF`, `RNF`.

**Model:** `RandomForestClassifier(n_estimators=150, min_samples_leaf=2, random_state=42)` inside a preprocessing pipeline using one-hot encoding of `Type`.

**Evaluation:** 80/20 stratified split (8,000 training; 2,000 testing), five-fold stratified training CV; model selected by average precision. Model scores converted to classes at the F2-optimized threshold **{selected_threshold:.2f}**, selected using training-only out-of-fold predictions.

**Version note:** Model originally trained using scikit-learn 1.6.1. Use the pinned requirements to load the saved model reliably.
""")
    st.markdown("#### Limitations")
    st.markdown("""- The dataset is **synthetic**, so results may not generalize to industrial equipment.
- There are only **339 labeled failures** among 10,000 observations.
- The classifier identifies a failure label for a snapshot; **it does not predict time to failure**.
- Model scores were not separately calibrated as real-world probabilities.
- The Phase 4 threshold result is **exploratory** because the test partition was previously reviewed.
- Permutation importance reflects fitted-model dependence, not physical causality.
- The recorded overall failure target and some failure-mode indicators are not perfectly consistent; the original `Machine failure` target is retained.
""")
    st.markdown("**Dataset:** [UCI AI4I 2020](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset)")
    st.caption("This research prototype is for classroom demonstration only. No real maintenance or safety decision should rely on these predictions.")
