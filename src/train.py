# src/train.py
import os
import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestRegressor
from joblib import load
from sklearn.metrics import mean_squared_error
import tempfile

ROOT = os.path.join(os.path.dirname(__file__), "..")
PROCESSED_DIR = os.path.join(ROOT, "data", "processed")
SCALER_PATH = os.path.join(PROCESSED_DIR, "scaler.joblib")
MLFLOW_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///../mlflow/mlflow.db")
MLFLOW_ARTIFACT_URI = os.path.abspath(os.path.join(ROOT, "mlflow", "artifacts"))

def run():
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment("diabetes-batch")
    train = pd.read_csv(os.path.join(PROCESSED_DIR, "train.csv"))
    test = pd.read_csv(os.path.join(PROCESSED_DIR, "test.csv"))

    X_train = train.drop(columns=["target"])
    y_train = train["target"]
    X_test = test.drop(columns=["target"])
    y_test = test["target"]

    with mlflow.start_run() as run:
        n_estimators = 100
        max_depth = 6
        model = RandomForestRegressor(n_estimators=n_estimators, max_depth=max_depth, random_state=42)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        rmse = mean_squared_error(y_test, preds)

        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_depth", max_depth)
        mlflow.log_metric("rmse", rmse)

        # log model artifact
        mlflow.sklearn.log_model(model, artifact_path="model", registered_model_name="diabetes_rf")
        # log scaler too (as artifact)
        mlflow.log_artifact(SCALER_PATH, artifact_path="preprocessing")
        print(f"Run {run.info.run_id} finished with rmse={rmse:.4f}")

if __name__ == "__main__":
    run()
