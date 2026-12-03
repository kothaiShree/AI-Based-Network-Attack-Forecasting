import streamlit as st
import numpy as np
import joblib
import tensorflow as tf
from pathlib import Path
import pandas as pd

st.set_page_config(
    page_title="AI Network Attack Forecasting",
    page_icon="🛡️",
    layout="wide"
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = PROJECT_ROOT / "models" / "future_lstm_forecaster.keras"
SCALER_PATH = PROJECT_ROOT / "models" / "future_scaler.pkl"
X_PATH = PROJECT_ROOT / "data" / "X_sequences.npy"
Y_PATH = PROJECT_ROOT / "data" / "y_sequences.npy"


@st.cache_resource
def load_model_and_scaler():
    model = tf.keras.models.load_model(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return model, scaler


@st.cache_data
def load_sequences():
    X = np.load(X_PATH).astype(np.float32)
    y = np.load(Y_PATH).astype(np.float32)
    return X, y


st.title("🛡️ AI-Based Network Attack Forecasting")
st.caption(
    "SIH26153 • NTRO • Future Network Attack Forecasting • LSTM"
)

st.write(
    "This prototype analyzes the previous 10 network-traffic records "
    "and forecasts the probability of infiltration occurring in the "
    "next 10 traffic records."
)

try:
    model, scaler = load_model_and_scaler()
    X, y = load_sequences()

except Exception as e:
    st.error("Could not load the trained model or data.")
    st.code(str(e))
    st.stop()


# ---------------- SIDEBAR ----------------

st.sidebar.header("Demo Controls")

sample_index = st.sidebar.number_input(
    "Select traffic sample",
    min_value=0,
    max_value=len(X) - 1,
    value=258496,
    step=1
)


# ---------------- PREDICTION ----------------

sample = X[int(sample_index)]

future_window = y[
    int(sample_index) + 1:
    int(sample_index) + 11
]

future_actual = int(np.any(future_window == 1))

sample_scaled = scaler.transform(sample)

sample_scaled = sample_scaled.reshape(
    1,
    X.shape[1],
    X.shape[2]
)

probability = float(
    model.predict(sample_scaled, verbose=0)[0][0]
)


# ---------------- RISK LEVEL ----------------

if probability >= 0.70:

    risk = "HIGH RISK"
    icon = "🔴"

elif probability >= 0.40:

    risk = "MEDIUM RISK"
    icon = "🟠"

else:

    risk = "LOW RISK"
    icon = "🟢"


actual_text = (
    "Future Infiltration"
    if future_actual == 1
    else "No Future Infiltration"
)


# ---------------- TOP METRICS ----------------

col1, col2, col3 = st.columns(3)

with col1:

    st.metric(
    "Future Infiltration Probability",
    f"{probability * 100:.2f}%"
)


with col2:

    st.metric(
        "Forecast Risk",
        f"{icon} {risk}"
    )


with col3:

    st.metric(
    "Future Window Actual",
    actual_text
)


st.divider()


# ---------------- FORECAST ----------------

left, right = st.columns(2)


with left:

    st.subheader("🔮 Forecast")

    if probability >= 0.70:

        st.error(
            "Possible upcoming infiltration activity."
        )

    elif probability >= 0.40:

        st.warning(
            "Suspicious temporal pattern detected. "
            "Further monitoring is recommended."
        )

    else:

        st.success(
            "No strong infiltration pattern detected."
        )


with right:

    st.subheader("🧠 Model Information")

    st.write("**Model:** LSTM")
    st.write("**Sequence length:** 10")
    st.write("**Input features:** 12")
    st.write("**Output:** Infiltration probability")
    st.write("**Forecast horizon:** Next 10 traffic records")
    st.write("**Purpose:** Early warning / decision support")


# ---------------- TRAFFIC SEQUENCE ----------------

st.subheader("📊 Current Traffic Sequence")

feature_names = [

    "Dst Port",
    "Protocol",
    "Flow Duration",
    "Tot Fwd Pkts",
    "Tot Bwd Pkts",
    "TotLen Fwd Pkts",
    "TotLen Bwd Pkts",
    "Flow Byts/s",
    "Flow Pkts/s",
    "SYN Flag Cnt",
    "RST Flag Cnt",
    "Pkt Len Mean"

]

sequence_df = pd.DataFrame(
    sample,
    columns=feature_names
)

sequence_df.index = [
    f"t-{9-i}" if i < 9 else "current"
    for i in range(10)
]

st.dataframe(
    sequence_df,
    use_container_width=True
)


# ---------------- NOTE ----------------

# ---------------- ATTACK STAGE & EXPLAINABILITY ----------------

st.divider()

st.subheader("🎯 Predicted Attack Stage")

if probability >= 0.70:
    attack_stage = "Initial Access / Infiltration"
    stage_description = (
        "The traffic sequence shows a strong pattern associated "
        "with possible infiltration activity."
    )

elif probability >= 0.40:
    attack_stage = "Reconnaissance / Probing"
    stage_description = (
        "The sequence shows suspicious activity that may indicate "
        "early-stage reconnaissance or probing."
    )

else:
    attack_stage = "No Significant Attack Stage"
    stage_description = (
        "The current sequence does not show a strong infiltration pattern."
    )

col1, col2 = st.columns(2)

with col1:
    st.metric("Predicted Stage", attack_stage)

with col2:
    st.write("**Interpretation:**")
    st.write(stage_description)


st.subheader("🔎 Key Traffic Indicators")

indicator_data = {
    "Feature": [
        "Destination Port",
        "Flow Packet Rate",
        "Forward Packet Count",
        "Backward Packet Count",
        "SYN Flag Count",
        "RST Flag Count"
    ],
    "Role in Interpretation": [
        "Indicates the network service being contacted",
        "Shows the rate of packets within the flow",
        "Represents packets sent in the forward direction",
        "Represents packets received in the reverse direction",
        "Can indicate connection-establishment activity",
        "Can indicate connection resets"
    ]
}

indicator_df = pd.DataFrame(indicator_data)

st.dataframe(
    indicator_df,
    use_container_width=True,
    hide_index=True
)

# ---------------- MODEL COMPARISON ----------------

st.divider()

st.subheader("📈 Baseline Model Comparison")

st.caption(
    "Comparison of the original LSTM classifier with the Logistic Regression baseline."
)

comparison_data = {
    "Metric": [
        "Accuracy",
        "Infiltration Precision",
        "Infiltration Recall",
        "Infiltration F1 Score",
        "Macro F1 Score"
    ],
    "LSTM": [
        "75.66%",
        "58%",
        "48%",
        "53%",
        "68%"
    ],
    "Logistic Regression": [
        "62.07%",
        "38%",
        "52%",
        "44%",
        "58%"
    ]
}

comparison_df = pd.DataFrame(comparison_data)

st.dataframe(
    comparison_df,
    use_container_width=True,
    hide_index=True
)

st.info(
    "Preliminary evaluation: the LSTM shows stronger overall performance "
    "and a higher infiltration F1 score than the Logistic Regression baseline. "
    "Infiltration recall remains an area for further improvement."
)

# ---------------- FUTURE FORECASTING RESULTS ----------------

st.subheader("🔮 Future LSTM Forecasting Performance")

st.caption(
    "The future forecasting model predicts whether infiltration will occur "
    "within the next 10 traffic records."
)

future_results = {
    "Metric": [
        "Accuracy",
        "Infiltration Precision",
        "Infiltration Recall",
        "Infiltration F1 Score"
    ],
    "Future LSTM": [
        "70.14%",
        "57.35%",
        "64.56%",
        "60.74%"
    ]
}

future_results_df = pd.DataFrame(future_results)

st.dataframe(
    future_results_df,
    use_container_width=True,
    hide_index=True
)

st.success(
    "The future LSTM achieved 64.56% infiltration recall and "
    "60.74% infiltration F1 in the preliminary prototype evaluation."
)

st.caption(
    "Note: These indicators provide prototype-level interpretation of "
    "the traffic sequence. They are not direct SHAP feature-attribution scores."
)

st.divider()

st.subheader("⚠️ Prototype Note")

st.info(
    "The probability shown is a model forecast for the selected "
    "traffic sequence, not a guarantee of an attack. "
    "The prototype will be further improved with temporal evaluation, "
    "threshold calibration, explainability and attack-stage forecasting."
)

st.caption(
    "SIH26153 • NTRO • Future Network Attack Forecasting • LSTM"
)