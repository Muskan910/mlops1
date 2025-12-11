# src/batch_predict.py
import os
import pandas as pd
import mlflow
from mlflow.tracking import MlflowClient
import joblib

ROOT = os.path.join(os.path.dirname(__file__), "..")
PRED_INPUT_DIR = os.path.join(ROOT, "data", "prediction_input")
PRED_OUTPUT_DIR = os.path.join(ROOT, "data", "predictions")
os.makedirs(PRED_INPUT_DIR, exist_ok=True)
os.makedirs(PRED_OUTPUT_DIR, exist_ok=True)

MLFLOW_TRACKING_URI = os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///../mlflow/mlflow.db")
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
client = MlflowClient(tracking_uri=MLFLOW_TRACKING_URI)

def get_latest_model_version(name="diabetes_rf"):
    # get latest production/staging; fallback to latest version
    try:
        for mv in client.get_latest_versions(name):
            # prefer production if exists
            if mv.current_stage.lower() == "production":
                return mv
        # else return most recent
        latest = sorted(client.get_latest_versions(name), key=lambda v: int(v.version))[-1]
        return latest
    except Exception:
        return None

def run():
    # simple approach: load latest model (from registry)
    mv = get_latest_model_version()
    if mv is None:
        # fallback: load last run artifact
        print("No registered model found. Trying last run model artifact.")
        # user can load directly with local path or change logic
        return

    model_uri = f"models:/{mv.name}/{mv.version}"
    model = mlflow.sklearn.load_model(model_uri)
    # load scaler artifact from model run's artifacts if needed: try local artifact path
    # For simplicity assume a scaler artifact was logged in the run that produced this version
    # We'll attempt to fetch artifact path for the run that produced this model version
    run_id = mv.run_id
    try:
        scaler_local_path = mlflow.artifacts.download_artifacts(run_id=run_id, artifact_path="preprocessing/scaler.joblib")
        scaler = joblib.load(scaler_local_path)
    except Exception as e:
        scaler = None
        print("Could not fetch scaler artifact:", e)

    # for demo: if there is no input file yet, create a synthetic input from processed test set
    input_files = [f for f in os.listdir(PRED_INPUT_DIR) if f.endswith(".csv")]
    if not input_files:
        print("No prediction input files. Create a file data/prediction_input/sample.csv to predict on.")
        return

    for fname in input_files:
        path = os.path.join(PRED_INPUT_DIR, fname)
        df = pd.read_csv(path)
        if scaler is not None:
            numeric_cols = df.select_dtypes(include="number").columns
            df[numeric_cols] = scaler.transform(df[numeric_cols])
        preds = model.predict(df)
        out = df.copy()
        out["prediction"] = preds
        out_path = os.path.join(PRED_OUTPUT_DIR, fname.replace(".csv", "_predictions.csv"))
        out.to_csv(out_path, index=False)
        print(f"Saved predictions to {out_path}")

if __name__ == "__main__":
    run()
