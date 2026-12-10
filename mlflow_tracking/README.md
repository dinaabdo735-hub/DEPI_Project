# MLflow: experiment tracking & model registry

Tracks the final models of the team's notebook (`notebooks/credit_risk_model_final.ipynb`): Random Forest, XGBoost and a
Voting Classifier, each with its tuned hyperparameters and RFE-selected features. The best model by CV PR-AUC is
given a threshold (highest recall with precision >= 0.80), registered as `credit-risk-model` (alias `champion`,
tag `threshold`) and can be exported for the API.

Run from this folder (put `credit_risk_dataset.csv` in `../data/` first):

```bash
pip install -r requirements.txt
python train_mlflow.py  --data ../data/credit_risk_dataset.csv
mlflow ui --backend-store-uri sqlite:///mlflow.db        # http://localhost:5000
python verify_model.py  --data ../data/credit_risk_dataset.csv
python export_model.py  --data ../data/credit_risk_dataset.csv   # creates exported_model/
```

`train_mlflow.py` creates `mlflow.db` and `mlruns/` here (git-ignored). The model the API uses is the exported
folder committed in the repository root (`exported_model/`).

The hyperparameters and the RFE feature lists are copied from the notebook's results (the search itself is not
repeated here). If the notebook changes, update `features.py`.
