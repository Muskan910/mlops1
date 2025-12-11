# src/flow.py
from prefect import flow, task
import subprocess
import os

ROOT = os.path.join(os.path.dirname(__file__), "..")

@task
def ingest():
    subprocess.run(["python", os.path.join("src", "data_ingest.py")], check=True)
    return "ingested"

@task
def preprocess():
    subprocess.run(["python", os.path.join("src", "preprocess.py")], check=True)
    return "preprocessed"

@task
def train():
    subprocess.run(["python", os.path.join("src", "train.py")], check=True)
    return "trained"

@task
def predict():
    subprocess.run(["python", os.path.join("src", "batch_predict.py")], check=True)
    return "predicted"

@flow
def batch_pipeline():
    ingest()
    preprocess()
    train()
    predict()

if __name__ == "__main__":
    batch_pipeline()
