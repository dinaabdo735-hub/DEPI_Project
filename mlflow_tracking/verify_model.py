"""بيتأكد إن الموديل المسجّل في MLflow بيتحمّل وبيتوقع صح.
التشغيل:  python verify_model.py --data credit_risk_dataset.csv
"""
import argparse
import os

os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")

import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.tracking import MlflowClient

from features import FEATURE_COLS

NAME = "credit-risk-model"


def main(data_path):
    mlflow.set_tracking_uri("sqlite:///mlflow.db")

    # 1) نجيب الـ threshold من الـ Registry بدل ما يتكتب يدوي
    mv = MlflowClient().get_model_version_by_alias(NAME, "champion")
    threshold = float(mv.tags["threshold"])
    print(f"Model version: {mv.version} | threshold: {threshold}")

    # 2) نحمّل الموديل
    model = mlflow.sklearn.load_model(f"models:/{NAME}@champion")
    print("Model loaded OK")

    # 3) توقع على 5 صفوف حقيقية
    df = pd.read_csv(data_path).drop_duplicates()
    sample = df[FEATURE_COLS].head(5).copy()
    proba = model.predict_proba(sample)[:, 1]
    print(pd.DataFrame({"default_probability": proba.round(3),
                        "decision": (proba >= threshold).astype(int),
                        "actual": df["loan_status"].head(5).values}))

    # 4) اختبار صف "وحش": عمر مستحيل + قيمة ناقصة (الـ pipeline لازم يتعامل معاهم)
    bad = sample.head(1).copy()
    bad["person_age"] = 144
    bad["loan_int_rate"] = float("nan")
    p = model.predict_proba(bad)[:, 1][0]
    print(f"Dirty row (age=144, missing rate) -> probability {p:.3f}  OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="credit_risk_dataset.csv")
    main(ap.parse_args().data)
