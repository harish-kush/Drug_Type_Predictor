# Drug Recommendation (Decision Tree + Streamlit)

This project predicts a drug category (drugA, drugB, drugC, drugX, drugY) from the UCI Drug Classification dataset using a DecisionTreeClassifier (~0.975 accuracy on the holdout set).

Note: The labels drugA, drugB, drugC, drugX, drugY are anonymized dataset categories. They do not represent real drug names or medical prescriptions.

## Repository contents
- `drug_prediction_decision_tree.ipynb` – training notebook
- `drug.csv` – dataset used in the notebook
- `model_best_dt.joblib` – trained decision tree model
- `scaler.joblib` – StandardScaler fitted on `['Age', 'Na_to_K']`
- `label_encoder.joblib` – encodes target labels (Drug) to integers and back
- `feature_columns.joblib` – column order used for model training
- `app.py` – Streamlit app for interactive inference
- `requirements.txt` – dependencies needed to run the app

## Setup (Windows PowerShell)
1. Optional: create and activate a virtual environment
```
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Install dependencies
```
pip install -r requirements.txt
```

## Run the Streamlit app
```
streamlit run app.py
```
The terminal will show a local URL (e.g., http://localhost:8501). Open it in a browser.

## Inputs (UI)
- `Age` (integer)
- `Sex` (Male/Female)
- `BP` (LOW/NORMAL/HIGH)
- `Cholesterol` (NORMAL/HIGH)
- `Na_to_K` (Sodium-to-Potassium ratio, float)

## How preprocessing matches the notebook
- `Sex`: Male → 1, Female → 0
- `Cholesterol`: HIGH → 1, NORMAL → 0
- `BP` one-hot: `BP_HIGH`, `BP_LOW`, `BP_NORMAL`
- `Age` and `Na_to_K` scaled using the saved `scaler`
- Columns aligned to `feature_columns.joblib` before prediction

## Output
- Predicted class: one of `drugA`, `drugB`, `drugC`, `drugX`, `drugY`
- Probability table and bar chart for each class
- Explanations clarifying that the drug labels are anonymized categories from the dataset

## Re-training (optional)
Use the notebook `drug_prediction_decision_tree.ipynb`. It:
- Loads `drug.csv`
- Applies the preprocessing described above
- Splits the data (stratified)
- Trains a baseline DecisionTreeClassifier, then tunes with RandomizedSearchCV
- Saves artifacts using joblib (`model_best_dt.joblib`, `scaler.joblib`, `label_encoder.joblib`, `feature_columns.joblib`)

If you re-train, re-run the save cell to overwrite artifacts, then restart the Streamlit app.

## Troubleshooting
- File not found errors for joblib files: ensure `model_best_dt.joblib`, `scaler.joblib`, `label_encoder.joblib`, `feature_columns.joblib` exist in the same folder as `app.py`.
- Column mismatch: make sure `feature_columns.joblib` matches the model and scaler you are using (regenerate with the training notebook if needed).
- Different Python/Sklearn versions: use the provided `requirements.txt` for compatibility.

## Notes
- This project is for educational purposes and should not be used for medical decisions.
- The dataset’s class names are anonymized categories, not actual drug names.
