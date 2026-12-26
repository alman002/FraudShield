# FraudShield

[![CI](https://github.com/alman002/FraudShield/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/alman002/FraudShield/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![License MIT](https://img.shields.io/badge/License-MIT-14866D)](LICENSE)

**Which transactions deserve a second look?** FraudShield trains four classifiers on a chronological benchmark of 50,000 synthetic card transactions, then serves the selected model through FastAPI and a Streamlit review dashboard.

On the latest 10,000 events, the selected policy sent **283 transactions** to review. It caught **32 of 105 frauds** and raised **251 false alarms**. The dashboard lets you inspect those trade-offs, score individual events and process CSV batches.

[Quick start](#quick-start) · [Benchmark](#benchmark) · [REST API](#rest-api) · [Model card](MODEL_CARD.md) · [Raw results](docs/benchmarks.json)

![FraudShield dashboard with daily review activity, score distribution and highest-risk transactions](docs/overview.png)

## Quick start

```bash
git clone https://github.com/alman002/FraudShield.git
cd FraudShield
docker compose up --build
```

Docker Compose builds one CPU image, trains the models during the build and runs both services with the same artifact. The image runs as a non-root user. Use `docker compose down` to stop and remove the containers.

| Open | What to try |
|---|---|
| [Dashboard](http://127.0.0.1:8501) | Filter the holdout by review decision. Open **Score transaction**, change the amount and compare the three strongest local effects. |
| [API explorer](http://127.0.0.1:8000/docs) | Try requests interactively with the [example transaction](examples/transaction.json). |
| [Benchmark JSON](http://127.0.0.1:8000/metrics) | Inspect split boundaries, thresholds, confusion matrices, ROC and precision-recall coordinates. |

**CSV workflow.** Open **CSV batch**, download the template and upload a UTF-8 file with the same headers. Use `true` or `false` for boolean fields. The app validates up to 500 rows and 1 MiB before scoring. The exported CSV preserves input order and adds `risk_score` and `flagged`.

### Native macOS or Linux

Use Bash and [uv](https://docs.astral.sh/uv/). On Apple Silicon, install the OpenMP runtime with `brew install libomp`. On Debian or Ubuntu, install `libgomp1`. Linux uses the CPU-only XGBoost wheel. The project targets Python 3.12 and pins resolved packages in `uv.lock`.

```bash
# From the cloned repository
./run.sh
```

This syncs the environment, trains on the default seed and starts both loopback services. Press Ctrl+C to stop them. To run the steps separately, use the following commands from the repository root.

```bash
uv sync --locked
uv run --locked python -m fraudshield.train
uv run --locked python -m uvicorn fraudshield.api:app --port 8000
# In a second terminal
uv run --locked python -m streamlit run dashboard.py --server.address=127.0.0.1
```

## Benchmark

The generator produces 431 fraud labels across 50,000 events (0.862%). It simulates skewed spending, hourly activity, device changes, cross-border purchases and a changing channel mix. Historical fields are sampled summaries. See the [data assumptions](MODEL_CARD.md#data-and-provenance).

| Model | Validation AP | Precision | Recall | F1 | ROC-AUC | PR-AUC¹ | Median ms² |
|---|---:|---:|---:|---:|---:|---:|---:|
| DummyClassifier | 0.0093 | 0.0105 | 1.0000 | 0.0208 | 0.5000 | 0.0105 | 1.033 |
| **Logistic Regression** | **0.1142** | 0.1131 | 0.3048 | 0.1649 | 0.8069 | 0.0734 | 1.052 |
| Random Forest | 0.0830 | 0.2091 | 0.2190 | 0.2140 | 0.8207 | 0.0974 | 3.019 |
| XGBoost | 0.0773 | 0.1503 | 0.2762 | 0.1946 | 0.8210 | 0.0977 | 1.048 |

¹ PR-AUC uses non-interpolated average precision (AP). All quality columns after validation AP use the final 10,000 events. The dummy assigns one constant score, so its F1-optimal threshold flags every row.

² Median of 30 warmed single-row pipeline calls, including feature engineering and inference. HTTP overhead and explanation passes are excluded. Measured on macOS arm64 with Python 3.12.16, scikit-learn 1.8.0 and XGBoost 3.5.0. Timing varies by host and load.

**Why serve Logistic Regression?** Its validation AP was highest. We locked that choice and the validation F1 threshold (0.860588) before opening the test period. XGBoost ranked first on test AP, while Random Forest had the highest test F1. Switching after seeing these results would bias the evaluation.

![Held-out classification results and interactive precision-recall and ROC charts](docs/comparison.png)

## Architecture

```mermaid
flowchart LR
    G["Seeded generator<br/>50,000 UTC events"] --> S{"Time split"}
    S -->|30,000| T["Fit preprocessing<br/>and four estimators"]
    S -->|10,000| V["Validation AP<br/>and F1 thresholds"]
    T --> V
    V --> F["Freeze model and thresholds"]
    F --> E["Evaluate all candidates"]
    S -->|Last 10,000| E
    E --> R["Benchmark JSON"]
    E --> A["Joblib artifact<br/>pipeline + report + holdout"]
```

```mermaid
flowchart LR
    J["JSON requests"] --> API["FastAPI"]
    C["Form or CSV"] --> UI["Streamlit + Plotly"]
    API --> P["Pydantic validation"]
    UI --> P
    P --> M["Shared scoring code"]
    A["Trusted local artifact"] --> M
    A --> H["Holdout and metrics"]
    H --> UI
    H --> API
    M --> D["Score, decision and local effects"]
```

Each process loads the same saved pipeline locally. The dashboard works without an HTTP round trip. Only training rows determine scaling, category vocabularies, class weights and explanation references. Feature extraction uses the current row and its supplied prior history. The label never enters the feature matrix.

## REST API

| Method | Route | Result |
|---|---|---|
| GET | `/health` | Readiness and loaded model name |
| POST | `/predict` | Score, review decision and three feature effects |
| POST | `/predict/batch` | Ordered predictions for 1–500 transactions |
| GET | `/metrics` | Offline benchmark for all four classifiers |
| GET | `/model/info` | Selected model, threshold, input fields and training size |

```bash
base=http://127.0.0.1:8000
curl -fsS "$base/health"
curl -fsS "$base/predict" -H 'Content-Type: application/json' \
  --data @examples/transaction.json
```

The [example](examples/transaction.json) is a $745.50 purchase on a new device. The reference run returned the following values, rounded here for readability.

```json
{
  "risk_score": 0.99567,
  "flagged": true,
  "factors": [
    {"feature": "new_device", "impact": 0.02561},
    {"feature": "international", "impact": 0.01484},
    {"feature": "amount", "impact": 0.01182}
  ]
}
```

Replacing the device indicator with the training mode lowered this score by about 2.56 percentage points. Each effect changes one input independently. Effects are non-additive and do not establish causality.

```bash
# Send a batch containing the example and a smaller purchase
python3 - <<'PY' | curl -fsS http://127.0.0.1:8000/predict/batch -H 'Content-Type: application/json' --data-binary @-
import json
from pathlib import Path
row = json.loads(Path("examples/transaction.json").read_text())
print(json.dumps({"transactions": [row, {**row, "amount": 18.0}]}))
PY
```

Use a timezone-aware ISO 8601 timestamp and positive USD amounts. The prior-hour count and 30-day average exclude the event being scored. The [schema](fraudshield/schemas.py) defines accepted channels, merchant categories and numeric bounds. Unknown fields, missing inputs and invalid batches return HTTP 422. Scoring logs record count and elapsed time without request bodies.

## Reproduce and verify

```bash
uv sync --locked
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pytest -q
uv run --locked python -m fraudshield.train --samples 50000 --seed 42
```

The trainer writes `artifacts/model.joblib` and `artifacts/benchmarks.json`. The [published snapshot](docs/benchmarks.json) includes the run environment and split counts. A new run leaves it untouched. Restart both services after replacing a model. CI runs lint, formatting, tests, the Docker build and HTTP smoke checks on Ubuntu.

| Path | Responsibility |
|---|---|
| [fraudshield/data.py](fraudshield/data.py) | Synthetic population and label generation |
| [fraudshield/train.py](fraudshield/train.py) | Temporal partitioning, training, selection and evaluation |
| [fraudshield/model.py](fraudshield/model.py) | Feature transforms, persistence loading and local explanations |
| [fraudshield/api.py](fraudshield/api.py) · [schemas.py](fraudshield/schemas.py) | REST service and shared input validation |
| [dashboard.py](dashboard.py) | Risk overview, scoring, CSV and model comparison |
| [tests/](tests/) | Pipeline, leakage, API and dashboard checks |
| [Dockerfile](Dockerfile) · [Compose](compose.yaml) · [CI](.github/workflows/ci.yml) | Reproducible training and serving |

## Limitations

This is a local demonstration on synthetic data. Scores are uncalibrated. The selected policy missed 73 frauds and cannot justify automatic payment declines. The services have no authentication, so keep them on loopback and use synthetic inputs. Load only trusted joblib files. Read the [model card](MODEL_CARD.md) for assumptions, evaluation limits and deployment considerations.

[MIT license](LICENSE)
