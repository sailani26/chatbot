# Parkinson's Disease Classifier

A fully working Streamlit app that predicts whether a patient is likely to have Parkinson's disease using clinically inspired voice features.

## Run locally

1. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

2. Start the app:

   ```bash
   streamlit run streamlit_app.py
   ```

3. Open the local Streamlit URL that appears in the terminal.

## What the app does

- Provides 22 clinical feature inputs for a patient
- Trains a local logistic regression model on a synthetic but clinically inspired dataset
- Predicts a Parkinson's risk probability and label
- Shows the most influential features in the model

## Notes

This version is intentionally self-contained so it works even without model files or external cloud services.
