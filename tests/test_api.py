import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402


@pytest.fixture()
def client(trained_dir, monkeypatch):
    monkeypatch.setenv("MODEL_DIR", str(trained_dir))
    from ml_service.api import app

    with TestClient(app) as c:
        yield c


@pytest.fixture()
def client_without_model(tmp_path, monkeypatch):
    monkeypatch.setenv("MODEL_DIR", str(tmp_path))
    from ml_service.api import app

    with TestClient(app) as c:
        yield c


def test_health(client):
    assert client.get("/health/live").status_code == 200
    r = client.get("/health/ready")
    assert r.status_code == 200 and r.json()["model_version"]


def test_not_ready_without_model(client_without_model):
    assert client_without_model.get("/health/live").status_code == 200
    assert client_without_model.get("/health/ready").status_code == 503
    assert client_without_model.post("/v1/predict", json={"instances": [{}]}).status_code == 503


def test_predict(client, sample_instances):
    r = client.post("/v1/predict", json={"instances": sample_instances})
    assert r.status_code == 200
    body = r.json()
    assert [p["label"] for p in body["predictions"]] == ["malignant", "benign"]
    assert "x-request-id" in r.headers


def test_model_info(client):
    info = client.get("/v1/model").json()
    assert len(info["features"]) == 30 and info["metrics"]["test"]["roc_auc"] > 0.9


def test_validation_errors(client, sample_instances):
    bad = dict(sample_instances[0])
    bad.pop("mean_radius")
    r = client.post("/v1/predict", json={"instances": [bad]})
    assert r.status_code == 422 and "missing" in str(r.json())
    assert client.post("/v1/predict", json={"instances": []}).status_code == 422


def test_batch_limit(client, sample_instances, monkeypatch):
    import ml_service.api as api

    monkeypatch.setattr(api, "MAX_BATCH", 1)
    r = client.post("/v1/predict", json={"instances": sample_instances})
    assert r.status_code == 413
