"""دوال التنظيف والـ preprocessing والموديلات.
لازم تفضل في ملف لوحدها (مش جوه النوتبوك) عشان الموديل المحفوظ يتحمّل عند أي حد."""
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (FunctionTransformer, OneHotEncoder,
                                   OrdinalEncoder, StandardScaler)
from sklearn.tree import DecisionTreeClassifier

NUM_COLS = ["person_age", "loan_amnt", "person_emp_length", "loan_int_rate",
            "loan_percent_income", "cb_person_cred_hist_length"]
CAT_COLS = ["person_home_ownership", "loan_intent", "cb_person_default_on_file"]
FEATURE_COLS = ["person_age", "person_income", "person_home_ownership",
                "person_emp_length", "loan_intent", "loan_grade", "loan_amnt",
                "loan_int_rate", "loan_percent_income",
                "cb_person_default_on_file", "cb_person_cred_hist_length"]


def mark_invalid_as_nan(data):
    """القيم المستحيلة (عمر > 100، أو مدة شغل أكبر من العمر) بتبقى NaN."""
    data = data.copy()
    impossible_emp = data["person_emp_length"] > data["person_age"]
    data.loc[data["person_age"] > 100, "person_age"] = np.nan
    data.loc[impossible_emp, "person_emp_length"] = np.nan
    return data


def make_prep():
    ct = ColumnTransformer([
        ("income", Pipeline([("imp", SimpleImputer(strategy="median")),
                             ("log", FunctionTransformer(np.log1p)),
                             ("sc", StandardScaler())]), ["person_income"]),
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                          ("sc", StandardScaler())]), NUM_COLS),
        ("grade", OrdinalEncoder(categories=[list("ABCDEFG")]), ["loan_grade"]),
        ("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore",
                              sparse_output=False), CAT_COLS),
    ])
    # الخطوة الأولى بتنضّف البيانات، فبتتطبق تلقائي وقت الـ predict كمان
    return Pipeline([("clean", FunctionTransformer(mark_invalid_as_nan)), ("ct", ct)])


def get_models():
    return {
        "Baseline (majority class)": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, class_weight="balanced", random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                                n_jobs=-1, random_state=42),
        "Gradient Boosting": HistGradientBoostingClassifier(class_weight="balanced", random_state=42),
    }
