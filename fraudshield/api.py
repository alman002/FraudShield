"""REST service for the locally trained FraudShield artifact."""

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from time import perf_counter
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from fraudshield.model import load_model
from fraudshield.schemas import Batch, Prediction, Transaction

logger = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    app.state.model = load_model()
    logger.info("Loaded %s", app.state.model.report["champion"])
    yield


app = FastAPI(
    title="FraudShield",
    version="1.0.0",
    description="Review synthetic USD transactions with a time-validated fraud classifier.",
    lifespan=lifespan,
)


@app.exception_handler(RequestValidationError)
async def invalid_input(_: Request, exc: RequestValidationError) -> JSONResponse:
    # Do not echo the transaction or pass non-finite floats to the JSON encoder.
    details = [{k: e[k] for k in ("loc", "msg", "type")} for e in exc.errors()]
    return JSONResponse({"detail": details}, status_code=422)


@app.get("/health", tags=["Operations"])
def health() -> dict[str, str]:
    """Confirm the service started with a loaded model."""
    return {"status": "ok", "model": app.state.model.report["champion"]}


@app.get("/metrics", tags=["Evaluation"])
def metrics() -> dict[str, Any]:
    """Return offline benchmark results for all candidates, including PR and ROC curves."""
    return app.state.model.report


@app.get("/model/info", tags=["Evaluation"])
def model_info() -> dict[str, Any]:
    """Identify the active model, review policy and required features."""
    report = app.state.model.report
    return {
        "model": report["champion"],
        "threshold": report["threshold"],
        "features": list(Transaction.model_fields),
        "training_rows": report["train_size"],
        "data_source": "synthetic",
    }


def score(transactions: list[Transaction]) -> list[Prediction]:
    rows = [item.model_dump(mode="json") for item in transactions]
    start = perf_counter()
    try:
        results = app.state.model.predict(rows)
        if len(results) != len(rows):
            raise ValueError("Incomplete prediction batch")
        predictions = [Prediction.model_validate(result) for result in results]
    except Exception as exc:
        logger.error("Scoring failed: %s", type(exc).__name__)
        raise HTTPException(500, "Scoring failed") from exc
    logger.info("Scored rows=%d elapsed_ms=%.2f", len(rows), 1000 * (perf_counter() - start))
    return predictions


@app.post("/predict", tags=["Scoring"])
def predict(transaction: Transaction) -> Prediction:
    """Score one transaction and explain the strongest local changes in risk."""
    return score([transaction])[0]


@app.post("/predict/batch", tags=["Scoring"])
def predict_batch(batch: Batch) -> list[Prediction]:
    """Score up to 500 rows in input order. Invalid rows reject the whole batch."""
    return score(batch.transactions)
