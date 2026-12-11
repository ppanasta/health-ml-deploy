"""HTTP inference service.

Endpoints
  GET  /health/live    process is up (Kubernetes livenessProbe)
  GET  /health/ready   model loaded and usable (Kubernetes readinessProbe)
  GET  /v1/model       version, metrics and schema of the served model
  POST /v1/predict     1..MAX_BATCH instances -> probability + label

Run locally:  uvicorn ml_service.api:app --app-dir src --port 8000
"""

from __future__ import annotations

import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from ml_service import __version__
from ml_service.model import InvalidInputError, ModelBundle, ModelLoadError

MAX_BATCH = int(os.getenv("MAX_BATCH", "256"))

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format='{"ts":"%(asctime)s","level":"%(levelname)s","logger":"%(name)s","msg":%(message)s}',
)
log = logging.getLogger("api")


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = None
    model_dir = Path(os.getenv("MODEL_DIR", "models"))
    try:
        app.state.model = ModelBundle.load(model_dir)
        log.info('"loaded model %s"', app.state.model.version)
    except ModelLoadError as e:
        # Stay alive but not ready: Kubernetes keeps traffic away and the logs say why.
        log.error('"model load failed: %s"', e)
    yield


app = FastAPI(
    title="Breast cancer diagnostic-support model",
    version=__version__,
    lifespan=lifespan,
)


class PredictRequest(BaseModel):
    instances: list[dict[str, float]] = Field(..., min_length=1)


class PredictionOut(BaseModel):
    probability_malignant: float
    label: str
    out_of_distribution: bool
    ood_features: list[str]


class PredictResponse(BaseModel):
    model_version: str
    decision_threshold: float
    predictions: list[PredictionOut]


def _model(request: Request) -> ModelBundle:
    model = request.app.state.model
    if model is None:
        raise HTTPException(status_code=503, detail="model not loaded")
    return model


@app.middleware("http")
async def access_log(request: Request, call_next):
    request_id = request.headers.get("x-request-id", uuid.uuid4().hex)
    start = time.perf_counter()
    response = await call_next(request)
    ms = (time.perf_counter() - start) * 1000
    response.headers["x-request-id"] = request_id
    if not request.url.path.startswith("/health"):
        log.info(
            '{"request_id":"%s","method":"%s","path":"%s","status":%d,"latency_ms":%.1f}',
            request_id,
            request.method,
            request.url.path,
            response.status_code,
            ms,
        )
    return response


@app.get("/health/live")
def live():
    return {"status": "ok"}


@app.get("/health/ready")
def ready(request: Request):
    model = request.app.state.model
    if model is None:
        return JSONResponse(status_code=503, content={"status": "not ready"})
    return {"status": "ready", "model_version": model.version}


@app.get("/v1/model")
def model_info(request: Request):
    m = _model(request).metadata
    keys = [
        "model_name",
        "model_version",
        "model_type",
        "trained_at",
        "git_sha",
        "decision_threshold",
        "features",
        "metrics",
        "data_sha256",
    ]
    return {k: m.get(k) for k in keys}


@app.post("/v1/predict", response_model=PredictResponse)
def predict(body: PredictRequest, request: Request):
    model = _model(request)
    if len(body.instances) > MAX_BATCH:
        raise HTTPException(status_code=413, detail=f"max {MAX_BATCH} instances per request")
    try:
        preds = model.predict(body.instances)
    except InvalidInputError as e:
        raise HTTPException(status_code=422, detail=e.errors) from e
    return PredictResponse(
        model_version=model.version,
        decision_threshold=model.threshold,
        predictions=[PredictionOut(**p.__dict__) for p in preds],
    )
