import streamlit as st
import numpy as np
import joblib

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(page_title="Dengue Predictor", page_icon="🦟", layout="centered")

st.title("🦟 Dengue Fever Risk Predictor")
st.markdown("Enter the patient's details below and click **Predict** to assess dengue risk.")
st.divider()

# ── Load model & scaler ────────────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    model  = joblib.load("dengue_model.pkl")
    scaler = joblib.load("scaler.pkl")
    return model, scaler

try:
    model, scaler = load_artifacts()
except FileNotFoundError as e:
    st.error(f"Could not find a required file: {e}\n\nMake sure `dengue_model.pkl` and `scaler.pkl` are in the same folder as `app.py`.")
    st.stop()

# ── Preprocessing constants (must match training) ──────────────────────────────

# IQR caps applied during training — update these if your training values differ
IQR_CAPS = {
    "platelet_count":              (50_000, 400_000),
    "platelet_distribution_width": (8.0,    20.0),
    "hemoglobin_g_dl":             (8.0,    18.0),
}

# Columns that received np.log1p transformation
LOG_COLS = ["platelet_count", "wbc_count", "platelet_distribution_width"]

# Columns passed to the scaler (order must match scaler fit order)
SCALE_COLS = ["age", "hemoglobin_g_dl", "wbc_count", "platelet_count", "platelet_distribution_width"]

# Final column order expected by the model
FEATURE_ORDER = [
    "age", "hemoglobin_g_dl", "wbc_count", "differential_count",
    "rbc_count", "platelet_count", "platelet_distribution_width",
    "gender_Female", "gender_Male",
]

def preprocess(age, gender, hemoglobin, wbc, differential, rbc, platelet, pdw):
    d = {
        "age":                         float(age),
        "hemoglobin_g_dl":             float(hemoglobin),
        "wbc_count":                   float(wbc),
        "differential_count":          float(differential),
        "rbc_count":                   float(rbc),
        "platelet_count":              float(platelet),
        "platelet_distribution_width": float(pdw),
        # One-hot encode gender with drop_first=True (Child → both 0)
        "gender_Female":               1.0 if gender == "Female" else 0.0,
        "gender_Male":                 1.0 if gender == "Male"   else 0.0,
    }

    # 1. Cap outliers using IQR bounds
    for col, (lo, hi) in IQR_CAPS.items():
        d[col] = float(np.clip(d[col], lo, hi))

    # 2. Log-transform
    for col in LOG_COLS:
        d[col] = float(np.log1p(d[col]))

    # 3. Standard scale
    scale_vals = np.array([[d[c] for c in SCALE_COLS]])
    scaled = scaler.transform(scale_vals)[0]
    for i, c in enumerate(SCALE_COLS):
        d[c] = float(scaled[i])

    # 4. Build final feature vector
    return np.array([[d[f] for f in FEATURE_ORDER]])

# ── Input form ─────────────────────────────────────────────────────────────────
with st.form("prediction_form"):
    st.subheader("Patient Information")
    col1, col2 = st.columns(2)
    with col1:
        age    = st.number_input("Age (years)",  min_value=0,   max_value=100,   value=25,      step=1)
    with col2:
        gender = st.selectbox("Gender", ["Male", "Female", "Child"])

    st.subheader("Blood Panel Results")
    col3, col4 = st.columns(2)
    with col3:
        hemoglobin   = st.number_input("Hemoglobin (g/dL)",               min_value=1.0,   max_value=25.0,    value=13.5,    step=0.1,  format="%.1f")
        wbc          = st.number_input("WBC Count (×10³/µL)",             min_value=0.1,   max_value=100.0,   value=6.0,     step=0.1,  format="%.1f")
        differential = st.number_input("Differential Count (%)",          min_value=0.0,   max_value=100.0,   value=60.0,    step=0.5,  format="%.1f")
    with col4:
        rbc          = st.number_input("RBC Count (×10⁶/µL)",            min_value=0.5,   max_value=10.0,    value=4.5,     step=0.01, format="%.2f")
        platelet     = st.number_input("Platelet Count (/µL)",            min_value=5_000, max_value=500_000, value=200_000, step=1_000)
        pdw          = st.number_input("Platelet Distribution Width (%)", min_value=1.0,   max_value=30.0,    value=12.0,    step=0.1,  format="%.1f")

    submitted = st.form_submit_button("🔍 Predict", use_container_width=True, type="primary")

# ── Prediction & result ────────────────────────────────────────────────────────
if submitted:
    try:
        X          = preprocess(age, gender, hemoglobin, wbc, differential, rbc, platelet, pdw)
        prediction = model.predict(X)[0]
        proba      = model.predict_proba(X)[0]
        confidence = proba[int(prediction)] * 100

        st.divider()
        if prediction == 1:
            st.error(f"### 🔴 Result: Dengue **Positive**\nModel confidence: **{confidence:.1f}%**")
            st.warning("⚠️ Please seek immediate clinical evaluation and confirmatory testing.")
        else:
            st.success(f"### 🟢 Result: Dengue **Negative**\nModel confidence: **{confidence:.1f}%**")
            st.info("Continue monitoring if clinical symptoms persist.")

    except Exception as e:
        st.error(f"Prediction failed: {e}")

st.divider()
st.caption("⚠️ For research and screening purposes only. Not a substitute for professional medical diagnosis.")
