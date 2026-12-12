import os
import sys
from datetime import datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pandas as pd

os.environ.setdefault("AWS_DEFAULT_REGION", "us-east-1")
os.environ.pop("SAGEMAKER_ENDPOINT_NAME", None)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi.testclient import TestClient  # noqa: E402

import app as inv_app  # noqa: E402


def history(days=120, spike_day=None):
    start = datetime.utcnow() - timedelta(days=days)
    demand = 20 + 5 * np.sin(np.arange(days) * 2 * np.pi / 7)
    if spike_day is not None:
        demand[spike_day] = 400
    return pd.DataFrame({"date": pd.date_range(start, periods=days, freq="D").normalize(),
                         "demand": demand, "price": 9.99, "promotions": 0.0})


def test_forecast_and_reorder(monkeypatch):
    monkeypatch.setattr(inv_app, "load_historical_data", lambda p, w, days=365: history())
    monkeypatch.setattr(inv_app, "publish_cloudwatch_metric", lambda *a, **k: None)
    monkeypatch.setattr(inv_app, "publish_event", lambda *a, **k: None)
    client = TestClient(inv_app.app)

    resp = client.post("/forecast", json={"product_id": "P1", "warehouse_id": "WH001", "forecast_horizon": 14})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert body["method"] == "exponential-smoothing" and len(body["forecast"]) == 14
    assert 10 < body["forecast"][0]["demand"] < 40

    calc = client.post("/reorder", json={"product_id": "P1", "warehouse_id": "WH001",
                                         "current_stock": 50, "lead_time_days": 7}).json()
    assert calc["reorder_point"] > 100 and calc["economic_order_quantity"] > 0


def test_anomaly_detection():
    found = inv_app.detect_anomalies(history(spike_day=100), "P1", "WH001")
    assert len(found) == 1 and found[0].actual_demand == 400


def test_insights_uses_claude(monkeypatch):
    calls = []

    def create(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text="Reorder now.")])

    monkeypatch.setattr(inv_app, "_claude_client", SimpleNamespace(messages=SimpleNamespace(create=create)))
    monkeypatch.setattr(inv_app, "load_historical_data", lambda p, w, days=365: history())
    resp = TestClient(inv_app.app).post("/insights", json={"product_id": "P1", "warehouse_id": "WH001",
                                                           "current_stock": 10})
    assert resp.status_code == 200, resp.text
    assert resp.json()["insights"] == "Reorder now."
    assert calls[0]["model"] == inv_app.BEDROCK_MODEL_ID
