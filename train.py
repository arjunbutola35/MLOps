import os
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

try:
    import mlflow
    import mlflow.sklearn
except ImportError:
    mlflow = None

df = pd.read_csv("data/iris.csv")
X = df.drop(columns=["target"]).values
y = df["target"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

n_estimators = 50
max_depth = 3

model = RandomForestClassifier(
    n_estimators=n_estimators,
    max_depth=max_depth,
    random_state=42,
)
model.fit(X_train, y_train)

preds = model.predict(X_test)
acc = accuracy_score(y_test, preds)

run_id = None
if mlflow is not None:
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "file:./mlruns")
    #tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("iris-demo")

    with mlflow.start_run() as run:
        run_id = run.info.run_id
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_depth", max_depth)
        mlflow.log_metric("accuracy", acc)
        mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            input_example=X_test[:5],
            registered_model_name="iris-classifier",
        )

joblib.dump({"model": model, "run_id": run_id}, "model.joblib")
print(f"Finished (run_id={run_id}). Accuracy: {acc:.4f}")
