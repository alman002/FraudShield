import json
from collections.abc import Iterator
from pathlib import Path

import joblib
import pytest
from fastapi.testclient import TestClient

from fraudshield.api import app
from fraudshield.schemas import MAX_BATCH, Transaction
from fraudshield.train import train

EXAMPLE = json.loads(Path("examples/transaction.json").read_text())


@pytest.fixture(scope="module")
def client(tmp_path_factory: pytest.TempPathFactory) -> Iterator[TestClient]:
    artifact = tmp_path_factory.mktemp("service") / "model.joblib"
    joblib.dump(train(5000), artifact)
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("FRAUDSHIELD_MODEL_PATH", str(artifact))
        with TestClient(app) as service:
            yield service


def test_metadata(client: TestClient) -> None:
    info = client.get("/model/info").json()
    report = client.get("/metrics").json()
    assert client.get("/health").json() == {"status": "ok", "model": info["model"]}
    assert report["champion"] == info["model"]
    assert report["models"][info["model"]]["threshold"] == info["threshold"]
    assert set(info["features"]) == EXAMPLE.keys()


def test_scoring_and_batch_order(client: TestClient) -> None:
    rows = [EXAMPLE, EXAMPLE | {"new_device": False, "amount": 9.99}]
    results = client.post("/predict/batch", json={"transactions": rows}).json()
    assert len(results) == len(rows)
    for row, result in zip(rows, results, strict=True):
        single = client.post("/predict", json=row).json()
        assert 0 <= result["risk_score"] <= 1
        assert result["risk_score"] == pytest.approx(single["risk_score"])
        assert result["flagged"] == (result["risk_score"] >= app.state.model.report["threshold"])
        assert len(result["factors"]) == 3


@pytest.mark.parametrize(
    "overrides",
    [
        {"amount": 0},
        {"avg_amount_30d": -1},
        {"amount": True},
        {"new_device": "yes"},
        {"distance_km": 20_101},
        {"transactions_1h": 2.5},
        {"timestamp": "2025-01-01T10:00:00"},
        {"timestamp": "invalid"},
        {"channel": "invalid"},
        {"is_fraud": 1},
    ],
)
def test_reject_invalid_transactions(client: TestClient, overrides: dict) -> None:
    response = client.post("/predict", json=EXAMPLE | overrides)
    assert response.status_code == 422
    assert "input" not in response.json()["detail"][0]


def test_utc_normalization() -> None:
    local = EXAMPLE | {"timestamp": "2025-04-25T07:15:00+05:00"}
    assert Transaction(**local).model_dump(mode="json")["timestamp"] == EXAMPLE["timestamp"]


def test_batch_limits_and_atomic_rejection(client: TestClient) -> None:
    for rows in ([], [EXAMPLE] * (MAX_BATCH + 1), [EXAMPLE, {}]):
        assert client.post("/predict/batch", json={"transactions": rows}).status_code == 422


def test_scoring_error_is_redacted(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(_: list) -> None:
        raise ValueError("sensitive value")

    monkeypatch.setattr(app.state.model, "predict", fail)
    response = client.post("/predict", json=EXAMPLE)
    assert response.status_code == 500
    assert response.json() == {"detail": "Scoring failed"}
