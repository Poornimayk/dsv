from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
FEATURES = [
    "type_code", "air_temp_k", "process_temp_k", "rot_speed_rpm",
    "torque_nm", "tool_wear_min", "temp_diff_k", "power_w", "strain_min_nm",
]
FEATURE_NAMES = {
    "TWF": "Tool wear failure",
    "HDF": "Heat dissipation failure",
    "PWF": "Power failure",
    "OSF": "Overstrain failure",
}


@st.cache_resource
def load_models():
    defect = joblib.load(MODEL_DIR / "defect_model.joblib")
    rootcause = joblib.load(MODEL_DIR / "rootcause_model.joblib")
    with (MODEL_DIR / "metrics.json").open() as f:
        metrics = json.load(f)
    return defect, rootcause, metrics


st.set_page_config(page_title="Machine Health Monitor", page_icon="⚙️", layout="wide")
st.title("Machine Health Monitor")
st.caption("Predictive maintenance demo · AI4I 2020 machine data")

try:
    defect_bundle, rootcause_bundle, metrics = load_models()
except Exception as exc:
    st.error("The saved models could not be loaded. Install the dependencies listed in requirements.txt. If the error mentions a scikit-learn version mismatch, retrain the models with the installed version using `python -m src.train`.")
    st.exception(exc)
    st.stop()

best = metrics.get("best_model", defect_bundle.get("name", "Trained classifier"))
row_count = metrics.get("n_rows", 0)
root_metrics = metrics.get("root_cause", {})
c1, c2, c3 = st.columns(3)
c1.metric("Training records", f"{row_count:,}")
c2.metric("Selected defect model", best)
c3.metric("Root-cause model accuracy", f"{root_metrics.get('accuracy', 0):.1%}")

st.subheader("Check a machine reading")
st.write("Enter the current sensor readings. The result is a model estimate for demonstration purposes.")
left, right = st.columns(2)
with left:
    product_type = st.selectbox("Product quality", ["L", "M", "H"], index=1)
    air_temp = st.number_input("Air temperature (K)", min_value=280.0, max_value=320.0, value=300.0, step=0.1)
    process_temp = st.number_input("Process temperature (K)", min_value=280.0, max_value=330.0, value=310.0, step=0.1)
    speed = st.number_input("Rotational speed (rpm)", min_value=500, max_value=4000, value=1500, step=10)
with right:
    torque = st.number_input("Torque (Nm)", min_value=0.0, max_value=100.0, value=40.0, step=0.1)
    wear = st.number_input("Tool wear (minutes)", min_value=0, max_value=300, value=100, step=1)
    threshold = float(defect_bundle.get("threshold", 0.5))
    st.caption(f"Failure alert threshold: {threshold:.0%}")

if st.button("Check machine", type="primary"):
    values = {
        "type_code": {"L": 0, "M": 1, "H": 2}[product_type],
        "air_temp_k": air_temp,
        "process_temp_k": process_temp,
        "rot_speed_rpm": speed,
        "torque_nm": torque,
        "tool_wear_min": wear,
        "temp_diff_k": process_temp - air_temp,
        "power_w": torque * speed * 2 * 3.141592653589793 / 60,
        "strain_min_nm": wear * torque,
    }
    sample = pd.DataFrame([[values[name] for name in FEATURES]], columns=FEATURES)
    model = defect_bundle["model"]
    classes = list(model.classes_)
    failure_index = classes.index(1) if 1 in classes else -1
    probability = float(model.predict_proba(sample)[0][failure_index])
    if probability >= threshold:
        st.error(f"Elevated failure risk · {probability:.1%}")
    else:
        st.success(f"Lower failure risk · {probability:.1%}")

    rc_model = rootcause_bundle["model"]
    rc_probabilities = rc_model.predict_proba(sample)[0]
    ranked = sorted(zip(rc_model.classes_, rc_probabilities), key=lambda item: item[1], reverse=True)
    st.markdown("**Most likely failure mechanisms if a failure occurs**")
    for label, chance in ranked:
        st.write(f"{FEATURE_NAMES.get(label, label)} · {chance:.1%}")

st.divider()
st.caption("This is a demonstration using the supplied trained models and dataset. Predictions are estimates and should not be used as the sole basis for maintenance or safety decisions.")
