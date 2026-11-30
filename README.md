# AI4I Streamlit Research Prototype

A working research dashboard based on the **original model exported from the executed Phase 4 notebook**. No training or network access is needed to use this prototype. The model is included in `models/`.

## Quick start in a Python environment

Recommended: Python **3.11 or 3.12** (scikit-learn 1.6.1 pinned to match the original model serialization).

1. Extract the ZIP, then open a terminal in the extracted `AI4I_Streamlit_Prototype` folder.
2. Create and activate a virtual environment (recommended):
   - Windows: `py -3.11 -m venv .venv` then `.venv\Scripts\activate`
   - macOS/Linux: `python3 -m venv .venv` then `source .venv/bin/activate`
3. Install packages: `python -m pip install -r requirements.txt`
4. Run: `python -m streamlit run app.py`
5. Open the localhost URL shown in the terminal, normally `http://localhost:8501`.

### Google Colab note
Streamlit isn't displayed natively as a regular notebook cell. For demonstration, the easiest method is running locally. If you want to deploy this online later, put the contents of this folder in a **private GitHub repository** and connect a Streamlit hosting service. Check your hosting environment and model compatibility first; do not expose files you don't intend to share.

## Pages

- **Predict a case**: enter one operating observation and obtain the real saved Random Forest classification with the training-selected threshold of 0.24.
- **Experimental results**: view actual Phase 3/4 comparison tables, confusion matrices, threshold experiment, feature importance; download outputs.
- **Methodology & limitations**: features, leakage prevention, training procedure and critical cautions.

## Files

- `app.py`: Streamlit UI
- `models/random_forest_threshold_bundle.joblib`: original serialized model and threshold from Phase 4
- `results/*.csv`: copied unchanged from executed Phase 3 and Phase 4 results ZIPs
- `assets/*.png`: copied unchanged from executed notebook exports

**Research limitations:** AI4I is synthetic, failure scores aren't independently calibrated, and the Phase 4 threshold gain was explored on a test partition already inspected in Phase 3. This is a classification demonstrator, *not* a time-to-failure forecasting or industrial safety system.

**Caution:** joblib/pickle models can execute code when loaded; load only the model supplied in this trusted project bundle, not untrusted uploads.

Dataset: https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset
