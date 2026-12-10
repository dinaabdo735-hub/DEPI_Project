"""بيصدّر الموديل المسجّل (champion) لفولدر عادي تقدر تبعته لحد تاني.

التشغيل:   python export_model.py --data credit_risk_dataset.csv
الناتج:    فولدر exported_model/ فيه الموديل + threshold.txt + versions.txt
التحميل عند أي حد:
    model = mlflow.sklearn.load_model("exported_model")
"""
import argparse
import os
import shutil
import sys

os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")

import mlflow
import mlflow.artifacts
import mlflow.sklearn
import numpy as np
import pandas as pd
import sklearn
from mlflow.tracking import MlflowClient

from features import FEATURE_COLS

NAME = "credit-risk-model"
OUT_DIR = "exported_model"


def main(data_path):
    mlflow.set_tracking_uri("sqlite:///mlflow.db")

    # الـ threshold من الـ Registry
    mv = MlflowClient().get_model_version_by_alias(NAME, "champion")
    threshold = float(mv.tags["threshold"])

    # ننسخ ملفات الموديل زي ما هي (من غير ما نعيد تسلسلها)
    if os.path.exists(OUT_DIR):
        shutil.rmtree(OUT_DIR)
    os.makedirs(OUT_DIR)
    local = mlflow.artifacts.download_artifacts(
        artifact_uri=f"models:/{NAME}@champion", dst_path=OUT_DIR)
    print("Model files copied to:", local)

    with open(os.path.join(OUT_DIR, "threshold.txt"), "w") as f:
        f.write(str(threshold))
    extra = ""
    for pkg in ("xgboost", "cloudpickle", "scipy"):
        try:
            extra += f"{pkg}=={__import__(pkg).__version__}\n"
        except ImportError:
            pass
    with open(os.path.join(OUT_DIR, "versions.txt"), "w") as f:
        f.write(f"python=={sys.version.split()[0]}\n"
                f"scikit-learn=={sklearn.__version__}\n"
                f"pandas=={pd.__version__}\nnumpy=={np.__version__}\n"
                f"mlflow=={mlflow.__version__}\n" + extra)

    # اختبار: نحمّل الموديل من الفولدر المُصدَّر ونتوقع بيه
    model = mlflow.sklearn.load_model(OUT_DIR)
    sample = pd.read_csv(data_path).drop_duplicates()[FEATURE_COLS].head(3)
    proba = model.predict_proba(sample)[:, 1]
    print("Exported model works. Sample probabilities:", proba.round(3))
    print(f"threshold = {threshold}  -> saved in {OUT_DIR}/threshold.txt")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="credit_risk_dataset.csv")
    main(ap.parse_args().data)
