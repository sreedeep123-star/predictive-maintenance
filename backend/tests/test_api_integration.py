"""End-to-end: train on a small synthetic subset, then exercise every API route."""

import io

import pytest
from fastapi.testclient import TestClient

from pm_engine.config import get_settings
from pm_engine.pipeline.train import run_training


@pytest.fixture(scope="module")
def client(synthetic_raw):
    meta = run_training("FD001", get_settings())
    assert meta["metrics"]["champion"] in ("lightgbm", "lstm")
    from app.main import app

    with TestClient(app) as c:
        yield c


def test_health_and_datasets(client):
    h = client.get("/api/health").json()
    assert h["status"] == "ok" and "FD001" in h["trained_subsets"]
    ds = {d["subset"]: d for d in client.get("/api/datasets").json()}
    assert ds["FD001"]["trained"] and ds["FD001"]["files_present"]
    assert not ds["FD002"]["files_present"]


def test_quality_and_eda(client):
    q = client.get("/api/datasets/FD001/quality").json()
    assert set(q) == {"train", "test", "rul"} and q["train"]["is_valid"]
    eda = client.get("/api/eda/FD001").json()
    assert eda["summary"]["train_units"] == 40
    assert len(eda["correlation"]["labels"]) == len(eda["correlation"]["matrix"])
    assert "lifecycle" in eda["explanations"]


def test_models_fleet_unit_explain(client):
    rep = client.get("/api/models/FD001").json()
    for model in ("lightgbm", "lstm"):
        for k in ("rmse", "mae", "r2", "nasa_score"):
            assert k in rep["metrics"]["test"][model]
    fleet = client.get("/api/fleet/FD001").json()
    assert len(fleet["engines"]) == 25
    unit = fleet["engines"][0]["unit"]
    d = client.get(f"/api/units/FD001/{unit}?model=lightgbm").json()
    assert d["explanations"]["lightgbm_shap"]["by_sensor"]
    assert d["explanations"]["lstm_integrated_gradients"]["heatmap"]["values"]
    assert client.get("/api/units/FD001/9999").status_code == 404
    assert client.get("/api/fleet/FD001?model=bogus").status_code == 400
    g = client.get("/api/explain/FD001/global").json()
    assert g["by_sensor"][0]["importance"] >= g["by_sensor"][-1]["importance"]


def test_schedule_and_history(client):
    r = client.post("/api/schedule/FD001", json={
        "cost": {"preventive_cost": 20000, "failure_cost": 100000},
        "constraints": {"max_maintenance_per_period": 2, "planning_horizon_cycles": 100},
    })
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["solver"]["status"] == "optimal"
    assert body["backtest"]["n_engines"] == 25
    assert max(p["count"] for p in body["period_load"]) <= 2
    hist = client.get("/api/schedules?subset=FD001").json()
    assert hist[0]["id"] == body["schedule_id"]

    bad = client.post("/api/schedule/FD001", json={"cost": {"preventive_cost": 50000, "failure_cost": 1000,
                                                            "downtime_cost_per_cycle": 0}})
    assert bad.status_code == 422


def test_predict_endpoint(client, synthetic_raw):
    rows = [[float(v) for v in line.split()]
            for line in (synthetic_raw / "test_FD001.txt").read_text().splitlines()[:40]]
    r = client.post("/api/predict/FD001", json={"rows": rows})
    assert r.status_code == 200, r.text
    assert r.json()["engines"][0]["predicted_rul"] >= 0
    assert client.post("/api/predict/FD001", json={"rows": [[1, 2, 3]]}).status_code == 422


def test_upload_rejects_invalid_files(client):
    files = {k: (f"{k}.txt", io.BytesIO(b"1 2 3\n"), "text/plain") for k in ("train", "test", "rul")}
    r = client.post("/api/datasets/FD002/upload", files=files)
    assert r.status_code == 422
    assert r.json()["accepted"] is False


def test_training_runs_recorded(client):
    runs = client.get("/api/training/runs?subset=FD001").json()
    assert runs and runs[0]["status"] == "succeeded"
