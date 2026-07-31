import numpy as np

import streamlit_app


def test_generate_demo_dataset_has_expected_shape():
    X, y = streamlit_app.generate_demo_dataset(n_samples=100, seed=42)

    assert X.shape == (100, 22)
    assert y.shape == (100,)
    assert set(np.unique(y)).issubset({0, 1})


def test_predict_parkinson_risk_returns_probability_and_label():
    X, y = streamlit_app.generate_demo_dataset(n_samples=200, seed=7)
    model = streamlit_app.train_model(X, y)
    sample = X[0]

    result = streamlit_app.predict_parkinson_risk(model, sample)

    assert 0 <= result["probability"] <= 1
    assert result["label"] in {"Healthy", "Parkinson's disease"}
