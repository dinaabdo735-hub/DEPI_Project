"""Feature engineering, preprocessing and models (from the team's final notebook: credit_risk_model_final).

Everything the model needs at prediction time lives in this file, so the saved model can be loaded anywhere
(the pickled pipeline refers to the functions below by name). The API sends the 11 raw columns; the pipeline
cleans them, builds the 4 engineered features and keeps only the features chosen by RFE for each model.
"""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OrdinalEncoder

# The 11 raw columns the API receives
FEATURE_COLS = [
    "person_age", "person_income", "person_home_ownership", "person_emp_length", "loan_intent", "loan_grade",
    "loan_amnt", "loan_int_rate", "loan_percent_income", "cb_person_default_on_file", "cb_person_cred_hist_length",
]
NUMERIC_RAW = [
    "person_age", "person_income", "person_emp_length", "loan_amnt", "loan_int_rate",
    "loan_percent_income", "cb_person_cred_hist_length",
]
ENGINEERED = ["income_after_loan", "annual_interest", "interest_to_income", "age_at_first_credit"]
ALL_FEATURES = FEATURE_COLS + ENGINEERED

CATEGORIES = {
    "person_home_ownership": ["OWN", "MORTGAGE", "RENT", "OTHER"],
    "loan_intent": ["DEBTCONSOLIDATION", "EDUCATION", "HOMEIMPROVEMENT", "MEDICAL", "PERSONAL", "VENTURE"],
    "loan_grade": list("ABCDEFG"),
    "cb_person_default_on_file": ["N", "Y"],
}

# Features kept by recursive feature elimination (RFE) in the notebook, for each model
SELECTED_FEATURES = {
    "Random Forest": [
        "person_age", "person_income", "person_home_ownership", "person_emp_length", "loan_intent", "loan_grade",
        "loan_int_rate", "loan_percent_income", "income_after_loan", "interest_to_income",
    ],
    "XGBoost": [
        "person_age", "person_income", "person_home_ownership", "person_emp_length", "loan_intent", "loan_grade",
        "loan_amnt", "loan_int_rate", "loan_percent_income", "cb_person_default_on_file", "income_after_loan",
        "annual_interest", "interest_to_income",
    ],
}

# CV PR-AUC of each model while features are removed one by one (RFE), copied from the notebook (shown in the web app)
RFE_CV_PR_AUC = {
    "n_features": list(range(1, 16)),
    "Random Forest": [0.2352, 0.5014, 0.6407, 0.7413, 0.7630, 0.7621, 0.8492, 0.8488, 0.8779, 0.8877, 0.8860, 0.8856, 0.8844, 0.8836, 0.8832],
    "XGBoost": [0.2349, 0.4808, 0.5459, 0.7762, 0.8492, 0.8922, 0.8959, 0.8954, 0.8950, 0.8977, 0.8995, 0.9031, 0.9034, 0.9027, 0.9032],
}


def prepare(data):
    """Clean the raw columns and add the 4 engineered features. Invalid values become NaN (filled later by the pipeline)."""
    data = data.copy()
    for col in NUMERIC_RAW:  # None / strings from the API become NaN
        data[col] = pd.to_numeric(data[col], errors="coerce")
    bad_emp = data["person_emp_length"] > data["person_age"]
    data.loc[data["person_age"] > 100, "person_age"] = np.nan
    data.loc[bad_emp, "person_emp_length"] = np.nan
    data["income_after_loan"] = data["person_income"] - data["loan_amnt"]
    data["annual_interest"] = data["loan_amnt"] * data["loan_int_rate"] / 100
    data["interest_to_income"] = data["annual_interest"] / data["person_income"]
    data["age_at_first_credit"] = data["person_age"] - data["cb_person_cred_hist_length"]
    return data


def mark_invalid_as_nan(data):
    """Kept only so that version 1 of the registered model (the old pipeline) can still be loaded."""
    data = data.copy()
    impossible_emp = data["person_emp_length"] > data["person_age"]
    data.loc[data["person_age"] > 100, "person_age"] = np.nan
    data.loc[impossible_emp, "person_emp_length"] = np.nan
    return data


def make_pipe(model, features):
    """prepare -> (median imputation for numbers, ordinal encoding for categories) -> model."""
    cat = [f for f in features if f in CATEGORIES]
    num = [f for f in features if f not in CATEGORIES]
    steps = []
    if num:
        steps.append(("num", SimpleImputer(strategy="median"), num))
    if cat:
        steps.append(("cat", OrdinalEncoder(categories=[CATEGORIES[c] for c in cat]), cat))
    return Pipeline([
        ("prepare", FunctionTransformer(prepare)),
        ("prep", ColumnTransformer(steps, verbose_feature_names_out=False)),
        ("model", model),
    ])


def get_models():
    """The three models of the notebook (tuned hyperparameters from its RandomizedSearchCV), as full pipelines."""
    from xgboost import XGBClassifier  # imported here so the other helpers work without xgboost installed

    rf = RandomForestClassifier(n_estimators=200, min_samples_leaf=1, max_features=0.5, max_depth=20,
                                class_weight=None, random_state=42, n_jobs=-1)
    xgb = XGBClassifier(subsample=1.0, scale_pos_weight=2, n_estimators=500, min_child_weight=3, max_depth=6,
                        learning_rate=0.1, colsample_bytree=0.7, random_state=42, n_jobs=-1, eval_metric="logloss")
    models = {
        "Random Forest": make_pipe(rf, SELECTED_FEATURES["Random Forest"]),
        "XGBoost": make_pipe(xgb, SELECTED_FEATURES["XGBoost"]),
    }
    models["Voting Classifier"] = VotingClassifier(
        [("rf", clone(models["Random Forest"])), ("xgb", clone(models["XGBoost"]))], voting="soft")
    return models
