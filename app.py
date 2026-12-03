from pathlib import Path
from fastapi import FastAPI, HTTPException,Response
from prometheus_client import CONTENT_TYPE_LATEST,Counter,generate_latest
import joblib
import pandas as pd
from pydantic import BaseModel

SPECIES_MAP = {
    0: "setosa",
    1: "versicolor",
    2: "virginica",
}

MODEL_PATH = Path("model.joblib")

app = FastAPI(title="Iris Prediction Service", version="1.0.0")

PREDICT_COUNT = Counter(
    "iris_predict_requests_total",
    "Total number of /predict requests",
)

model = None
loaded_run_id = None


class IrisFeatures(BaseModel):
    sepal_length: float
    sepal_width: float
    petal_length: float
    petal_width: float


@app.on_event("startup")
def startup_event():
    global model, loaded_run_id
    if not MODEL_PATH.exists():
        raise RuntimeError("model.joblib not found. Run train.py first.")
    bundle = joblib.load(MODEL_PATH)
    model = bundle["model"]
    loaded_run_id = bundle["run_id"]


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "run_id": loaded_run_id,
    }

@app.get("/metrics")
def metrics():
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/predict")
def predict(features: IrisFeatures):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    df = pd.DataFrame(
        [
            {
                "sepal length (cm)": features.sepal_length,
                "sepal width (cm)": features.sepal_width,
                "petal length (cm)": features.petal_length,
                "petal width (cm)": features.petal_width,
            }
        ]
    )
    pred_class = int(model.predict(df)[0])
    PREDICT_COUNT.inc()
    return {
        "class_id": pred_class,
        "species": SPECIES_MAP.get(pred_class, "unknown"),
        "run_id": loaded_run_id,
    }
