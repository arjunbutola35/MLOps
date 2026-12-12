#comment
import json
import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from pydantic import BaseModel, Field

MODEL_PATH = os.getenv("MODEL_PATH", "model.joblib")
MODEL_VERSION = os.getenv("MODEL_VERSION", "unknown")
CONFIGMAP_VAR = os.getenv("CONFIGMAP_VAR", "local configmap")

logging.basicConfig(
    level=logging.INFO,
    format="%(message)s",
)
logger = logging.getLogger("iris_api")

SPECIES_MAP = {
    0: "setosa",
    1: "versicolor",
    2: "virginica",
}

PREDICT_REQUESTS = Counter(
    "iris_predict_requests_total",
    "Total number of /predict requests",
    ["status"],
)
PREDICT_SPECIES = Counter(
    "iris_predictions_species_total",
    "Count of predicted Iris species",
    ["species", "model_version"],
)
PREDICT_LATENCY = Histogram(
    "iris_predict_duration_seconds",
    "Inference latency for /predict in seconds",
)

model = None


class IrisFeatures(BaseModel):
    sepal_length: float = Field(..., gt=0)
    sepal_width: float = Field(..., gt=0)
    petal_length: float = Field(..., gt=0)
    petal_width: float = Field(..., gt=0)


def _extract_estimator(loaded):
    if isinstance(loaded, dict):
        for key in ("model", "pipeline", "estimator"):
            candidate = loaded.get(key)
            if candidate is not None and hasattr(candidate, "predict"):
                return candidate
        return None
    return loaded if hasattr(loaded, "predict") else None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model
    logger.info(f"CONFIGMAP_VAR={CONFIGMAP_VAR}")
    path = Path(MODEL_PATH)
    if path.exists():
        loaded = joblib.load(path)
        model = _extract_estimator(loaded)
    else:
        model = None
    yield


app = FastAPI(title="Iris Classifier API", lifespan=lifespan)


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "model_version": MODEL_VERSION,
    }


@app.get("/metrics")
def metrics():
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/predict")
def predict(features: IrisFeatures):
    if model is None:
        PREDICT_REQUESTS.labels(status="503").inc()
        raise HTTPException(status_code=503, detail="Model not loaded")

    start = time.perf_counter()
    try:
        arr = np.array(
            [[
                features.sepal_length,
                features.sepal_width,
                features.petal_length,
                features.petal_width,
            ]],
            dtype=float,
        )
        pred_raw = model.predict(arr)[0]
        class_id = int(pred_raw)
        species = SPECIES_MAP.get(class_id, str(class_id))
    except Exception as exc:
        PREDICT_REQUESTS.labels(status="500").inc()
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    finally:
        elapsed = time.perf_counter() - start
        PREDICT_LATENCY.observe(elapsed)

    PREDICT_REQUESTS.labels(status="200").inc()
    PREDICT_SPECIES.labels(species=species, model_version=MODEL_VERSION).inc()

    log_entry = {
        "event": "prediction",
        "model_version": MODEL_VERSION,
        "config_map": CONFIGMAP_VAR,
        "class_id": class_id,
        "species": species,
        "latency_ms": round(elapsed * 1000, 3),
        "features": {
            "sepal_length": features.sepal_length,
            "sepal_width": features.sepal_width,
            "petal_length": features.petal_length,
            "petal_width": features.petal_width,
        },
    }
    logger.info(json.dumps(log_entry))

    return {
        "class_id": class_id,
        "species": species,
        "model_version": MODEL_VERSION,
    }
