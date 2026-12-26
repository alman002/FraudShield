from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from fraudshield.data import generate
from fraudshield.model import FEATURES, engineer_features, load_model
from fraudshield.train import split_chronologically, train


def test_generate_and_split() -> None:
    data = generate(50_000)
    pd.testing.assert_frame_equal(data, generate(50_000))
    assert data["timestamp"].is_unique
    assert 0.005 < data["is_fraud"].mean() < 0.05
    assert (data[["amount", "avg_amount_30d"]] > 0).all().all()
    assert data["distance_km"].between(0, 20_000).all()
    training, validation, holdout = split_chronologically(data.sample(frac=1, random_state=1))
    assert [len(part) for part in (training, validation, holdout)] == [30_000, 10_000, 10_000]
    assert training["timestamp"].max() < validation["timestamp"].min()
    assert validation["timestamp"].max() < holdout["timestamp"].min()


def test_features_ignore_outcomes_and_later_rows() -> None:
    data = generate(20)
    first = engineer_features(data.iloc[:2])
    pd.testing.assert_frame_equal(first, engineer_features(data).iloc[:2])
    pd.testing.assert_frame_equal(first, engineer_features(data.iloc[:2].assign(is_fraud=1)))
    assert "is_fraud" not in first


def test_holdout_benchmarks_explanations_and_persistence(tmp_path: Path) -> None:
    model = train(5_000)
    report = model.report
    assert len(model.holdout) == 1_000
    assert set(report["models"]) == {"Dummy", "Logistic Regression", "Random Forest", "XGBoost"}
    assert report["champion"] == max(
        report["models"], key=lambda name: report["models"][name]["validation_pr_auc"]
    )
    for metrics in report["models"].values():
        assert sum(map(sum, metrics["confusion_matrix"])) == 1_000
        assert all(
            0 <= metrics[key] <= 1 for key in ("precision", "recall", "f1", "roc_auc", "pr_auc")
        )
        assert metrics["latency_ms"] > 0
        curve = metrics["curves"]["pr"]
        ap = -np.diff(curve["recall"]) @ curve["precision"][:-1]
        assert ap == pytest.approx(metrics["pr_auc"])
    path = tmp_path / "model.joblib"
    joblib.dump(model, path)
    raw = model.holdout.iloc[:3].loc[:, list(FEATURES)]
    predictions = load_model(path).predict(raw.to_dict(orient="records"))
    np.testing.assert_allclose(
        [row["risk_score"] for row in predictions], model.holdout["risk_score"].iloc[:3]
    )
    for prediction in predictions:
        assert prediction["flagged"] == (prediction["risk_score"] >= report["threshold"])
        assert len(prediction["factors"]) == 3
        assert all(-1 <= factor["impact"] <= 1 for factor in prediction["factors"])
    largest_factor = predictions[0]["factors"][0]
    reference_row = raw.iloc[[0]].assign(
        **{largest_factor["feature"]: model.reference[largest_factor["feature"]]}
    )
    baseline = model.pipeline.predict_proba(reference_row)[0, 1]
    assert largest_factor["impact"] == pytest.approx(predictions[0]["risk_score"] - baseline)
