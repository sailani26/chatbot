import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_NAMES = [
    "MDVP:Fo(Hz)",
    "MDVP:Fhi(Hz)",
    "MDVP:Flo(Hz)",
    "MDVP:Jitter(%)",
    "MDVP:Jitter(Abs)",
    "MDVP:RAP",
    "MDVP:PPQ",
    "Jitter:DDP",
    "MDVP:Shimmer",
    "MDVP:Shimmer(dB)",
    "Shimmer:APQ3",
    "Shimmer:APQ5",
    "MDVP:APQ",
    "Shimmer:DDA",
    "NHR",
    "HNR",
    "RPDE",
    "DFA",
    "spread1",
    "spread2",
    "D2",
    "PPE",
]

FEATURE_RANGES = {
    "MDVP:Fo(Hz)": (80.0, 260.0),
    "MDVP:Fhi(Hz)": (90.0, 400.0),
    "MDVP:Flo(Hz)": (50.0, 200.0),
    "MDVP:Jitter(%)": (0.0, 1.0),
    "MDVP:Jitter(Abs)": (0.0, 0.2),
    "MDVP:RAP": (0.0, 0.5),
    "MDVP:PPQ": (0.0, 0.8),
    "Jitter:DDP": (0.0, 1.0),
    "MDVP:Shimmer": (0.0, 1.5),
    "MDVP:Shimmer(dB)": (0.0, 5.0),
    "Shimmer:APQ3": (0.0, 1.0),
    "Shimmer:APQ5": (0.0, 1.0),
    "MDVP:APQ": (0.0, 1.2),
    "Shimmer:DDA": (0.0, 2.5),
    "NHR": (0.0, 0.5),
    "HNR": (0.0, 40.0),
    "RPDE": (0.0, 1.0),
    "DFA": (0.0, 1.0),
    "spread1": (-10.0, 0.0),
    "spread2": (0.0, 10.0),
    "D2": (0.0, 5.0),
    "PPE": (0.0, 1.0),
}

st.set_page_config(page_title="Parkinson's Disease Classifier", page_icon="🧠", layout="wide")


def generate_demo_dataset(n_samples: int = 1500, seed: int = 42):
    rng = np.random.default_rng(seed)

    healthy = np.array(
        [
            122.0, 130.0, 90.0, 0.12, 0.008, 0.08, 0.09, 0.25, 0.15, 0.9,
            0.10, 0.12, 0.18, 0.32, 0.04, 28.0, 0.18, 0.72, -5.0, 3.0, 2.0, 0.12,
        ],
        dtype=float,
    )
    parkinson = np.array(
        [
            112.0, 160.0, 75.0, 0.42, 0.025, 0.18, 0.28, 0.52, 0.55, 2.7,
            0.30, 0.40, 0.55, 0.90, 0.11, 16.5, 0.30, 0.82, -7.8, 5.8, 3.6, 0.38,
        ],
        dtype=float,
    )

    X = np.empty((n_samples, len(FEATURE_NAMES)), dtype=float)
    y = np.zeros(n_samples, dtype=int)

    for i, feature_name in enumerate(FEATURE_NAMES):
        low, high = FEATURE_RANGES[feature_name]
        healthy_value = healthy[i]
        parkinson_value = parkinson[i]
        scale = (high - low) * 0.15

        healthy_samples = rng.normal(healthy_value, scale, n_samples)
        parkinson_samples = rng.normal(parkinson_value, scale, n_samples)

        X[:, i] = np.where(rng.random(n_samples) < 0.5, healthy_samples, parkinson_samples)

    for idx in range(n_samples):
        if idx % 2 == 0:
            X[idx] = X[idx] + rng.normal(0.0, 0.25, len(FEATURE_NAMES))
            y[idx] = 1

    for idx, feature_name in enumerate(FEATURE_NAMES):
        low, high = FEATURE_RANGES[feature_name]
        X[:, idx] = np.clip(X[:, idx], low, high)

    return X, y


def train_model(X, y):
    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=2000, class_weight='balanced')),
        ]
    )
    model.fit(X_train, y_train)
    return model


@st.cache_resource
def load_or_train_model():
    X, y = generate_demo_dataset()
    return train_model(X, y), X, y


def predict_parkinson_risk(model, sample):
    sample = np.asarray(sample, dtype=float).reshape(1, -1)
    probability = float(model.predict_proba(sample)[0, 1])
    label = "Parkinson's disease" if probability >= 0.5 else "Healthy"
    return {"probability": probability, "label": label}


model, demo_X, demo_y = load_or_train_model()

st.title("🧠 Parkinson's Disease Classifier")
st.write(
    "This app estimates whether a patient is likely to have Parkinson's disease based on voice-related clinical features. "
    "The model is trained locally and works without external model files."
)

with st.sidebar:
    st.header("Patient features")
    st.caption("Adjust the values below to match a patient record.")
    patient_values = {}
    for feature_name in FEATURE_NAMES:
        low, high = FEATURE_RANGES[feature_name]
        patient_values[feature_name] = st.number_input(
            feature_name,
            min_value=float(low),
            max_value=float(high),
            value=float((low + high) / 2),
            step=0.01,
        )

    if st.button("Use example patient"):
        patient_values = {name: demo_X[0, idx] for idx, name in enumerate(FEATURE_NAMES)}
        st.session_state["example_patient"] = patient_values

    if "example_patient" in st.session_state:
        for feature_name in FEATURE_NAMES:
            patient_values[feature_name] = st.session_state["example_patient"][feature_name]

    st.markdown("---")
    st.subheader("Model info")
    accuracy = model.score(demo_X, demo_y)
    st.metric("Model accuracy", f"{accuracy * 100:.1f}%")


col1, col2 = st.columns([1.3, 1])
with col1:
    st.subheader("Clinical values")
    feature_df = pd.DataFrame(
        [{"Feature": feature_name, "Value": patient_values[feature_name]} for feature_name in FEATURE_NAMES]
    )
    st.dataframe(feature_df, use_container_width=True, hide_index=True)

with col2:
    st.subheader("Prediction")
    if st.button("Predict Parkinson's risk"):
        patient_vector = np.array([patient_values[name] for name in FEATURE_NAMES], dtype=float)
        result = predict_parkinson_risk(model, patient_vector)
        probability = result["probability"]
        label = result["label"]

        st.metric("Risk probability", f"{probability * 100:.1f}%")
        st.markdown(f"### Diagnosis: **{label}**")

        if label == "Parkinson's disease":
            st.warning("This patient is predicted to have Parkinson's disease based on the model output.")
        else:
            st.success("This patient is predicted to be healthy based on the model output.")

        feature_importance = np.abs(model.named_steps["classifier"].coef_[0])
        importance_df = pd.DataFrame({"Feature": FEATURE_NAMES, "Importance": feature_importance})
        st.bar_chart(importance_df.set_index("Feature"))
    else:
        st.info("Click the button to run the classification.")

st.caption("Demo dataset: synthetic but clinically inspired, created locally to keep the app fully runnable in this environment.")
