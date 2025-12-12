import os
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import streamlit as st

# ---------- Paths ----------
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / 'model_best_dt.joblib'
SCALER_PATH = BASE_DIR / 'scaler.joblib'
LE_PATH = BASE_DIR / 'label_encoder.joblib'
FEATURES_PATH = BASE_DIR / 'feature_columns.joblib'

# ---------- Load artifacts ----------
@st.cache_resource(show_spinner=False)
def load_artifacts():
    if not MODEL_PATH.exists() or not SCALER_PATH.exists() or not LE_PATH.exists() or not FEATURES_PATH.exists():
        raise FileNotFoundError(
            'One or more required files are missing. Expected: model_best_dt.joblib, scaler.joblib, label_encoder.joblib, feature_columns.joblib'
        )
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    label_encoder = joblib.load(LE_PATH)
    feature_columns = joblib.load(FEATURES_PATH)
    return model, scaler, label_encoder, feature_columns

model, scaler, label_encoder, feature_columns = load_artifacts()

# ---------- Helper: Drug descriptions ----------
DRUG_DESCRIPTIONS = {
    'drugA': 'Category A from the Drug Classification dataset. These are anonymized labels; not real drug names.',
    'drugB': 'Category B from the dataset; anonymized class label.',
    'drugC': 'Category C from the dataset; anonymized class label.',
    'drugX': 'Category X from the dataset; anonymized class label.',
    'drugY': 'Category Y from the dataset; anonymized class label.'
}

# ---------- UI ----------
st.set_page_config(page_title='Drug Recommendation (Decision Tree)', page_icon='💊', layout='centered')
st.title('💊 Drug Recommendation using Decision Tree')
st.write('This app predicts a drug category (drugA, drugB, drugC, drugX, drugY) based on patient features.\n'
         'Note: These labels are anonymized categories from the public Drug Classification dataset and do not represent real drug names.')

with st.sidebar:
    st.header('Input Features')
    age = st.slider('Age', min_value=15, max_value=80, value=40, step=1)
    sex = st.selectbox('Sex', options=['Male', 'Female'])
    bp = st.selectbox('Blood Pressure (BP)', options=['LOW', 'NORMAL', 'HIGH'])
    chol = st.selectbox('Cholesterol', options=['NORMAL', 'HIGH'])
    na_to_k = st.slider('Sodium-to-Potassium ratio (Na_to_K)', min_value=6.0, max_value=40.0, value=15.0, step=0.1)

# ---------- Preprocess input exactly like notebook ----------
# Mapped as in notebook: Sex -> {'M':1, 'F':0}; Cholesterol -> {'HIGH':1, 'NORMAL':0}; BP -> one-hot BP_HIGH,BP_LOW,BP_NORMAL
sex_val = 1 if sex == 'Male' else 0
chol_val = 1 if chol == 'HIGH' else 0

bp_high = 1 if bp == 'HIGH' else 0
bp_low = 1 if bp == 'LOW' else 0
bp_normal = 1 if bp == 'NORMAL' else 0

# Build raw input frame (before scaling) matching the columns used for training
input_df = pd.DataFrame([
    {
        'Age': float(age),
        'Sex': sex_val,
        'Cholesterol': chol_val,
        'Na_to_K': float(na_to_k),
        'BP_HIGH': bp_high,
        'BP_LOW': bp_low,
        'BP_NORMAL': bp_normal,
    }
])

# Scale Age and Na_to_K using the saved scaler (fitted on ['Age', 'Na_to_K'])
# Create a copy to avoid altering the original unexpectedly
X_infer = input_df.copy()
X_infer[['Age', 'Na_to_K']] = scaler.transform(X_infer[['Age', 'Na_to_K']])

# Align columns to feature_columns from training
for col in feature_columns:
    if col not in X_infer.columns:
        X_infer[col] = 0
X_infer = X_infer[feature_columns]

# ---------- Predict ----------
if st.button('Predict'):
    with st.spinner('Predicting...'):
        proba = None
        try:
            y_pred_num = model.predict(X_infer)[0]
            pred_label = label_encoder.inverse_transform([y_pred_num])[0]
            if hasattr(model, 'predict_proba'):
                proba = model.predict_proba(X_infer)[0]
        except Exception as e:
            st.error(f'Prediction failed: {e}')
            st.stop()

    st.subheader('Prediction')
    st.success(f'Predicted drug category: {pred_label}')

    desc = DRUG_DESCRIPTIONS.get(pred_label, 'Anonymized class label from the dataset.')
    with st.expander('What does this predicted class mean?'):
        st.write(desc)

    st.subheader('Class Explanations')
    for key, text in DRUG_DESCRIPTIONS.items():
        st.markdown(f'- **{key}**: {text}')

    if proba is not None:
        st.subheader('Prediction Probabilities')
        # Map class index -> label using label_encoder
        classes_idx = np.arange(len(proba))
        classes_lbl = label_encoder.inverse_transform(classes_idx)
        proba_df = pd.DataFrame({'Class': classes_lbl, 'Probability': proba})
        proba_df = proba_df.sort_values('Probability', ascending=False)
        st.dataframe(proba_df, use_container_width=True)
        st.bar_chart(proba_df.set_index('Class'))

# ---------- Footer ----------
st.caption('Model: DecisionTreeClassifier | Accuracy ~0.975 on holdout set as per training notebook.')
