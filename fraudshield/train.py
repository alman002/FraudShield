"""Fit four classifiers and benchmark them on a chronological holdout."""

import argparse
import json
import platform
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter_ns
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from fraudshield.data import generate
from fraudshield.model import (
    CATEGORICAL,
    DEFAULT_MODEL_PATH,
    FEATURES,
    FraudModel,
    engineer_features,
)

TARGET = "is_fraud"


def split_chronologically(data: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split 60/20/20, leaving every equal timestamp in one partition."""
    ordered = data.sort_values("timestamp", kind="stable")
    timestamps = ordered["timestamp"]
    train_end = timestamps.searchsorted(timestamps.iloc[len(data) * 3 // 5])
    valid_end = timestamps.searchsorted(timestamps.iloc[len(data) * 4 // 5])
    splits = ordered.iloc[:train_end], ordered.iloc[train_end:valid_end], ordered.iloc[valid_end:]
    if any(part[TARGET].nunique() != 2 for part in splits):
        raise ValueError(
            "Every chronological split needs both classes. Generate more transactions."
        )
    return splits


def _select_threshold(labels: pd.Series, scores: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    total = precision[:-1] + recall[:-1]
    f1 = np.divide(
        2 * precision[:-1] * recall[:-1], total, out=np.zeros_like(total), where=total > 0
    )
    return float(thresholds[-1 - np.argmax(f1[::-1])])


def _evaluate(
    pipeline: Pipeline,
    test: pd.DataFrame,
    validation_ap: float,
    threshold: float,
) -> tuple[dict[str, Any], np.ndarray]:
    labels = test[TARGET]
    inputs = test.loc[:, list(FEATURES)]
    scores = pipeline.predict_proba(inputs)[:, 1]
    decisions = scores >= threshold
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, decisions, average="binary", zero_division=0
    )
    fpr, tpr, _ = roc_curve(labels, scores)
    curve_precision, curve_recall, _ = precision_recall_curve(
        labels, scores, drop_intermediate=True
    )
    sample = inputs.iloc[[0]]
    pipeline.predict_proba(sample)
    timings = []
    for _ in range(30):
        start = perf_counter_ns()
        pipeline.predict_proba(sample)
        timings.append((perf_counter_ns() - start) / 1_000_000)
    return (
        {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "roc_auc": float(roc_auc_score(labels, scores)),
            "pr_auc": float(average_precision_score(labels, scores)),
            "latency_ms": float(np.median(timings)),
            "validation_pr_auc": validation_ap,
            "threshold": threshold,
            "confusion_matrix": confusion_matrix(labels, decisions).tolist(),
            "curves": {
                "roc": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
                "pr": {"recall": curve_recall.tolist(), "precision": curve_precision.tolist()},
            },
        },
        scores,
    )


def train(n: int = 50_000, seed: int = 42) -> FraudModel:
    """Select the model and threshold on validation, then evaluate every model on test."""
    data = generate(n, seed)
    train_rows, validation, test = split_chronologically(data)
    train_inputs = train_rows.loc[:, list(FEATURES)]
    validation_inputs = validation.loc[:, list(FEATURES)]
    train_labels = train_rows[TARGET]
    validation_labels = validation[TARGET]
    imbalance = (len(train_labels) - train_labels.sum()) / train_labels.sum()

    classifiers = {
        "Dummy": DummyClassifier(strategy="prior"),
        "Logistic Regression": LogisticRegression(class_weight="balanced", max_iter=500),
        "Random Forest": RandomForestClassifier(
            n_estimators=120,
            max_depth=12,
            min_samples_leaf=8,
            class_weight="balanced_subsample",
            random_state=seed,
            n_jobs=1,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=180,
            max_depth=4,
            learning_rate=0.06,
            subsample=0.85,
            colsample_bytree=0.85,
            scale_pos_weight=imbalance,
            tree_method="hist",
            random_state=seed,
            n_jobs=1,
        ),
    }
    numeric = [name for name in engineer_features(train_inputs.iloc[:1]) if name not in CATEGORICAL]
    candidates = {}
    for name, classifier in classifiers.items():
        pipeline = make_pipeline(
            FunctionTransformer(engineer_features),
            ColumnTransformer(
                [
                    ("numeric", StandardScaler(), numeric),
                    ("categorical", OneHotEncoder(handle_unknown="ignore"), list(CATEGORICAL)),
                ]
            ),
            classifier,
        )
        pipeline.fit(train_inputs, train_labels)
        scores = pipeline.predict_proba(validation_inputs)[:, 1]
        candidates[name] = (
            pipeline,
            float(average_precision_score(validation_labels, scores)),
            _select_threshold(validation_labels, scores),
        )

    champion = max(candidates, key=lambda name: candidates[name][1])
    models = {}
    holdout = test.copy()
    for name, (pipeline, validation_ap, threshold) in candidates.items():
        models[name], scores = _evaluate(pipeline, test, validation_ap, threshold)
        if name == champion:
            holdout["risk_score"] = scores
            holdout["flagged"] = scores >= threshold
    pipeline, _, threshold = candidates[champion]
    modes = (*CATEGORICAL, "new_device", "international")
    reference = {key: train_inputs[key].mode().iloc[0] for key in modes}
    reference["timestamp"] = train_inputs["timestamp"].iloc[len(train_inputs) // 2]
    for key in FEATURES:
        if key not in reference:
            reference[key] = train_inputs[key].quantile(0.5, interpolation="nearest")
    report = {
        "champion": champion,
        "threshold": threshold,
        "seed": seed,
        "train_size": len(train_rows),
        "validation_size": len(validation),
        "test_size": len(test),
        "fraud_rate": float(data[TARGET].mean()),
        "fraud_counts": {
            "train": int(train_labels.sum()),
            "validation": int(validation_labels.sum()),
            "test": int(test[TARGET].sum()),
        },
        "periods": {
            key: {"start": part["timestamp"].iloc[0], "end": part["timestamp"].iloc[-1]}
            for key, part in zip(
                ("train", "validation", "test"), (train_rows, validation, test), strict=True
            )
        },
        "models": models,
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "benchmark_environment": {
            "system": platform.system(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "scikit_learn": sklearn.__version__,
            "xgboost": xgboost.__version__,
        },
    }
    return FraudModel(pipeline=pipeline, reference=reference, report=report, holdout=holdout)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=50_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--artifact", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--report", type=Path, default=Path("artifacts/benchmarks.json"))
    args = parser.parse_args()

    model = train(args.samples, args.seed)
    args.artifact.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.artifact.parent, delete=False) as handle:
        temporary = Path(handle.name)
    try:
        joblib.dump(model, temporary, compress=3)
        temporary.replace(args.artifact)
    finally:
        temporary.unlink(missing_ok=True)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(model.report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    champion = model.report["champion"]
    print(f"{champion} selected. Test PR-AUC {model.report['models'][champion]['pr_auc']:.4f}")


if __name__ == "__main__":
    main()
