import os
import pandas as pd
from sklearn.datasets import load_diabetes

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
os.makedirs(DATA_DIR, exist_ok=True)

def run():
    diabetes = load_diabetes(as_frame=True)
    df = diabetes.frame
    # put target column named 'target' for clarity
    df = df.rename(columns={diabetes.target.name: "target"})
    output_path = os.path.join(DATA_DIR, "diabetes_raw.csv")
    df.to_csv(output_path, index=False)
    print(f"Saved raw data to {output_path}")

if __name__ == "__main__":
    run()