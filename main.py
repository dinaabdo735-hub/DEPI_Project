"""FastAPI service for the DEPI Credit Risk Prediction project."""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

import features  # noqa: F401 - required to resolve custom functions in the saved MLflow model

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = Path(os.getenv("MODEL_DIR", str(BASE_DIR / "exported_model")))


class ApplicantInput(BaseModel):
    """Raw applicant fields expected by the saved preprocessing pipeline."""

    model_config = ConfigDict(extra="forbid")

    person_age: int = Field(ge=18, le=100)
    person_income: float = Field(gt=0)
    person_home_ownership: Literal["RENT", "OWN", "MORTGAGE", "OTHER"]
    person_emp_length: float | None = Field(default=None, ge=0)
    loan_intent: Literal[
        "EDUCATION", "MEDICAL", "VENTURE", "PERSONAL",
        "DEBTCONSOLIDATION", "HOMEIMPROVEMENT",
    ]
    loan_grade: Literal["A", "B", "C", "D", "E", "F", "G"]
    loan_amnt: float = Field(gt=0)
    loan_int_rate: float | None = None
    loan_percent_income: float = Field(ge=0, le=1)
    cb_person_default_on_file: Literal["Y", "N"]
    cb_person_cred_hist_length: float = Field(ge=0)


class PredictionResponse(BaseModel):
    default_probability: float = Field(ge=0, le=1)
    threshold: float = Field(ge=0, le=1)
    decision: Literal[0, 1]
    risk_classification: Literal["LOW_RISK", "HIGH_RISK"]


@lru_cache(maxsize=1)
def load_artifacts():
    """Load the exported MLflow model and its project-defined threshold once."""
    if not MODEL_DIR.is_dir():
        raise FileNotFoundError(f"Model directory not found: {MODEL_DIR}")
    threshold_file = MODEL_DIR / "threshold.txt"
    if not threshold_file.is_file():
        raise FileNotFoundError(f"Threshold file not found: {threshold_file}")

    import mlflow.sklearn

    model = mlflow.sklearn.load_model(str(MODEL_DIR))
    threshold = float(threshold_file.read_text(encoding="utf-8").strip())
    if not 0 <= threshold <= 1:
        raise ValueError("Model threshold must be between 0 and 1")
    if not hasattr(model, "predict_proba"):
        raise TypeError("The registered model must support predict_proba")
    return model, threshold


app = FastAPI(
    title="Credit Risk Prediction API",
    description=(
        "Predicts credit default probability using the team's registered "
        "Gradient Boosting model and its saved preprocessing pipeline."
    ),
    version="1.0.0",
)


@app.get("/", tags=["Health"])
def root():
    return {"message": "Credit Risk Prediction API is running", "docs": "/docs"}


@app.get("/health", tags=["Health"])
def health():
    try:
        _, threshold = load_artifacts()
        return {"status": "healthy", "model_loaded": True, "threshold": threshold}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Model is not ready: {exc}") from exc


@app.post("/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict(applicant: ApplicantInput):
    """Return the model's default probability and threshold-based decision."""
    try:
        model, threshold = load_artifacts()
        # Send one raw row. Cleaning, imputation, scaling and encoding are inside the pipeline.
        input_df = pd.DataFrame([applicant.model_dump()])
        probability = float(model.predict_proba(input_df)[:, 1][0])
        decision = int(probability >= threshold)
        return PredictionResponse(
            default_probability=round(probability, 6),
            threshold=threshold,
            decision=decision,
            risk_classification="HIGH_RISK" if decision == 1 else "LOW_RISK",
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc
