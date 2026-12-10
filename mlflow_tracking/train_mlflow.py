"""Track the notebook's final models in MLflow, pick the best one, tune the threshold and register it.

Run:
    python train_mlflow.py --data ../data/credit_risk_dataset.csv
Then:
    mlflow ui --backend-store-uri sqlite:///mlflow.db        (open http://localhost:5000)
"""
import argparse
import json
import os

os.environ.setdefault("GIT_PYTHON_REFRESH", "quiet")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.base import clone
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, confusion_matrix, average_precision_score, f1_score,
                             make_scorer, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split

from features import ALL_FEATURES, FEATURE_COLS, RFE_CV_PR_AUC, SELECTED_FEATURES, get_models

EXPERIMENT = "credit-risk"
REGISTERED_NAME = "credit-risk-model"
MIN_PRECISION = 0.80  # used for the threshold, like in the notebook


def model_params(name, model):
    """Parameters to log for one full pipeline."""
    if isinstance(model, VotingClassifier):
        return {"voting": model.voting, "estimators": ", ".join(n for n, _ in model.estimators)}
    params = {f"model__{k}": str(v) for k, v in model["model"].get_params().items()}
    params["n_features"] = str(len(SELECTED_FEATURES[name]))
    params["features"] = ", ".join(SELECTED_FEATURES[name])
    return params


def main(data_path):
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(EXPERIMENT)

    # ---------- 1) data: same cleaning and split as the notebook ----------
    df = pd.read_csv(data_path).drop_duplicates()
    X, y = df[FEATURE_COLS], df["loan_status"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
        "precision": make_scorer(precision_score, zero_division=0),
        "recall": make_scorer(recall_score, zero_division=0),
        "f1": make_scorer(f1_score, zero_division=0),
    }

    # ---------- 2) one run per model (5-fold CV on the training set) ----------
    models = get_models()
    cv_results = {}
    for name, model in models.items():
        with mlflow.start_run(run_name=f"cv - {name}"):
            mlflow.set_tag("stage", "cross-validation")
            mlflow.log_param("model", name)
            mlflow.log_params(model_params(name, model))
            res = cross_validate(model, X_train, y_train, cv=cv, scoring=scoring)
            metrics = {m: float(res[f"test_{m}"].mean()) for m in scoring}
            mlflow.log_metrics({f"cv_{m}": v for m, v in metrics.items()})
        cv_results[name] = metrics
        print(f"{name}: {metrics}")

    # ---------- 3) choose the best model: highest CV PR-AUC (the notebook's rule) ----------
    best_name = max(cv_results, key=lambda n: cv_results[n]["pr_auc"])
    print("Best model:", best_name)

    # ---------- 4) final run ----------
    with mlflow.start_run(run_name=f"final - {best_name}"):
        mlflow.set_tag("stage", "final")
        mlflow.log_param("model", best_name)
        mlflow.log_param("selection_rule", "highest CV PR-AUC")
        mlflow.log_param("min_precision_for_threshold", MIN_PRECISION)
        mlflow.log_params(model_params(best_name, models[best_name]))
        best_model = models[best_name]

        # threshold: highest recall with precision >= 0.80, on out-of-fold predictions (the test set is not used)
        oof = cross_val_predict(best_model, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
        rows = []
        for t in np.round(np.arange(0.05, 0.96, 0.01), 2):
            p = (oof >= t).astype(int)
            rows.append({"threshold": t,
                         "precision": precision_score(y_train, p, zero_division=0),
                         "recall": recall_score(y_train, p, zero_division=0)})
        thr = pd.DataFrame(rows).set_index("threshold")
        ok = thr[thr["precision"] >= MIN_PRECISION]
        best_threshold = float(ok["recall"].idxmax()) if not ok.empty else 0.5
        mlflow.log_param("threshold", best_threshold)

        # test set evaluation
        final = clone(best_model).fit(X_train, y_train)
        proba = final.predict_proba(X_test)[:, 1]
        mlflow.log_metric("test_roc_auc", roc_auc_score(y_test, proba))
        mlflow.log_metric("test_pr_auc", average_precision_score(y_test, proba))
        for label, t in [("default", 0.5), ("tuned", best_threshold)]:
            p = (proba >= t).astype(int)
            mlflow.log_metric(f"test_precision_{label}", precision_score(y_test, p))
            mlflow.log_metric(f"test_recall_{label}", recall_score(y_test, p))
            mlflow.log_metric(f"test_f1_{label}", f1_score(y_test, p))
            mlflow.log_metric(f"test_accuracy_{label}", accuracy_score(y_test, p))

        # figures
        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.plot(thr.index, thr["precision"], label="Precision")
        ax.plot(thr.index, thr["recall"], label="Recall")
        ax.axvline(best_threshold, ls="--", color="gray", label=f"threshold={best_threshold}")
        ax.set(xlabel="Threshold", title="Precision / Recall vs threshold")
        ax.legend()
        mlflow.log_figure(fig, "threshold_curve.png")
        plt.close(fig)

        pred = (proba >= best_threshold).astype(int)
        disp = ConfusionMatrixDisplay.from_predictions(y_test, pred, cmap="Blues", colorbar=False)
        mlflow.log_figure(disp.figure_, "confusion_matrix.png")
        plt.close(disp.figure_)

        # numbers for the web app's "Model performance" page (also kept as an MLflow artifact)
        tn, fp, fn, tp = (int(v) for v in confusion_matrix(y_test, pred).ravel())
        features = SELECTED_FEATURES.get(best_name) or [
            f for f in ALL_FEATURES if any(f in v for v in SELECTED_FEATURES.values())]
        metrics_out = {
            "source": "the latest MLflow training run",
            "model": best_name,
            "threshold": best_threshold,
            "features": features,
            "cv": {n: {k: round(v, 4) for k, v in r.items()} for n, r in cv_results.items()},
            "test": {
                "roc_auc": round(float(roc_auc_score(y_test, proba)), 4),
                "pr_auc": round(float(average_precision_score(y_test, proba)), 4),
                "precision": round(float(precision_score(y_test, pred)), 4),
                "recall": round(float(recall_score(y_test, pred)), 4),
                "f1": round(float(f1_score(y_test, pred)), 4),
                "accuracy": round(float(accuracy_score(y_test, pred)), 4),
            },
            "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
            "threshold_curve": {
                "threshold": [float(v) for v in thr.index],
                "precision": [round(float(v), 4) for v in thr["precision"]],
                "recall": [round(float(v), 4) for v in thr["recall"]],
            },
            "rfe": RFE_CV_PR_AUC,
        }
        with open("model_metrics.json", "w", encoding="utf-8") as fh:
            json.dump(metrics_out, fh, indent=2)
        mlflow.log_artifact("model_metrics.json")

        # save the model and register it. cloudpickle is used because XGBoost and our own functions
        # are not covered by the safer skops format.
        int_cols = X_test.select_dtypes("integer").columns
        sig_data = X_test.astype({c: "float64" for c in int_cols})
        signature = infer_signature(sig_data, final.predict_proba(X_test))
        mlflow.sklearn.log_model(
            final, name="model", signature=signature, input_example=sig_data.head(3),
            registered_model_name=REGISTERED_NAME, serialization_format="cloudpickle")

    # ---------- 5) alias + threshold tag on the new version ----------
    client = MlflowClient()
    versions = client.search_model_versions(f"name='{REGISTERED_NAME}'")
    latest = max(versions, key=lambda v: int(v.version)).version
    client.set_registered_model_alias(REGISTERED_NAME, "champion", latest)
    client.set_model_version_tag(REGISTERED_NAME, latest, "threshold", str(best_threshold))
    print(f"\nDone. Model: models:/{REGISTERED_NAME}@champion (version {latest}) | threshold = {best_threshold}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="credit_risk_dataset.csv")
    main(ap.parse_args().data)
