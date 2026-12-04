from fastapi.testclient import TestClient

import main


class FakeModel:
    def predict_proba(self, frame):
        assert len(frame) == 1
        assert "person_income" in frame.columns
        import numpy as np
        return np.array([[0.2, 0.8]])


def test_prediction_returns_probability_and_decision(monkeypatch):
    monkeypatch.setattr(main, "load_artifacts", lambda: (FakeModel(), 0.47))
    client = TestClient(main.app)
    response = client.post("/predict", json={
        "person_age": 25,
        "person_income": 50000,
        "person_home_ownership": "RENT",
        "person_emp_length": 3,
        "loan_intent": "PERSONAL",
        "loan_grade": "B",
        "loan_amnt": 10000,
        "loan_int_rate": 11.5,
        "loan_percent_income": 0.2,
        "cb_person_default_on_file": "N",
        "cb_person_cred_hist_length": 4,
    })
    assert response.status_code == 200
    assert response.json() == {
        "default_probability": 0.8,
        "threshold": 0.47,
        "decision": 1,
        "risk_classification": "HIGH_RISK",
    }


def test_invalid_grade_returns_422(monkeypatch):
    monkeypatch.setattr(main, "load_artifacts", lambda: (FakeModel(), 0.47))
    client = TestClient(main.app)
    payload = {
        "person_age": 25, "person_income": 50000,
        "person_home_ownership": "RENT", "person_emp_length": 3,
        "loan_intent": "PERSONAL", "loan_grade": "Z",
        "loan_amnt": 10000, "loan_int_rate": 11.5,
        "loan_percent_income": 0.2, "cb_person_default_on_file": "N",
        "cb_person_cred_hist_length": 4,
    }
    assert client.post("/predict", json=payload).status_code == 422


def test_extra_fields_return_422(monkeypatch):
    monkeypatch.setattr(main, "load_artifacts", lambda: (FakeModel(), 0.47))
    client = TestClient(main.app)
    payload = {
        "person_age": 25, "person_income": 50000,
        "person_home_ownership": "RENT", "person_emp_length": 3,
        "loan_intent": "PERSONAL", "loan_grade": "B",
        "loan_amnt": 10000, "loan_int_rate": 11.5,
        "loan_percent_income": 0.2, "cb_person_default_on_file": "N",
        "cb_person_cred_hist_length": 4, "unexpected": "value",
    }
    assert client.post("/predict", json=payload).status_code == 422
