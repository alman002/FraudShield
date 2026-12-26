"""Shared input transformation, scoring, explanations, and model loading."""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypedDict

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

DEFAULT_MODEL_PATH = Path("artifacts/model.joblib")
CATEGORICAL = ("channel", "merchant_category")
FEATURES = (
    "timestamp",
    "amount",
    "avg_amount_30d",
    "transactions_1h",
    "account_age_days",
    "distance_km",
    "new_device",
    "international",
    *CATEGORICAL,
)


def engineer_features(rows: pd.DataFrame) -> pd.DataFrame:
    """Derive features from individual inputs without using labels or future data."""
    timestamp = pd.to_datetime(rows["timestamp"], utc=True, format="mixed")
    hour = timestamp.dt.hour + timestamp.dt.minute / 60
    phase = 2 * np.pi * hour / 24
    return pd.DataFrame(
        {
            "amount_log": np.log1p(rows["amount"]),
            "amount_ratio_log": np.log(rows["amount"]) - np.log(rows["avg_amount_30d"]),
            "velocity_log": np.log1p(rows["transactions_1h"]),
            "account_age_log": np.log1p(rows["account_age_days"]),
            "distance_log": np.log1p(rows["distance_km"]),
            "new_device": rows["new_device"].astype(int),
            "international": rows["international"].astype(int),
            "hour_sin": np.sin(phase),
            "hour_cos": np.cos(phase),
            "weekend": (timestamp.dt.dayofweek >= 5).astype(int),
            "channel": rows["channel"],
            "merchant_category": rows["merchant_category"],
        }
    )


class Factor(TypedDict):
    feature: str
    impact: float


class Prediction(TypedDict):
    risk_score: float
    flagged: bool
    factors: list[Factor]


@dataclass
class FraudModel:
    """Fitted pipeline and the metadata used by both serving clients."""

    pipeline: Pipeline
    reference: dict[str, Any]
    report: dict[str, Any]
    holdout: pd.DataFrame

    def predict(self, rows: list[dict[str, Any]]) -> list[Prediction]:
        """Score records and return the three largest absolute input effects per record."""
        if not rows:
            return []
        raw = pd.DataFrame.from_records(rows, columns=list(FEATURES))
        scenarios = pd.concat(
            [raw, *(raw.assign(**{key: self.reference[key]}) for key in FEATURES)],
            ignore_index=True,
        )
        scores = self.pipeline.predict_proba(scenarios)[:, 1].reshape(-1, len(raw))
        impacts = (scores[0] - scores[1:]).T
        threshold = self.report["threshold"]
        return [
            {
                "risk_score": float(score),
                "flagged": bool(score >= threshold),
                "factors": [
                    {"feature": FEATURES[index], "impact": float(impact[index])}
                    for index in np.argsort(-np.abs(impact), kind="stable")[:3]
                ],
            }
            for score, impact in zip(scores[0], impacts, strict=True)
        ]


def load_model(path: Path | str | None = None) -> FraudModel:
    """Load a locally trained artifact from a trusted path."""
    resolved = Path(path or os.environ.get("FRAUDSHIELD_MODEL_PATH") or DEFAULT_MODEL_PATH)
    model = joblib.load(resolved)
    if not isinstance(model, FraudModel):
        raise TypeError("The artifact has an incompatible model type.")
    return model
