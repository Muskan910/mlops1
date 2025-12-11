import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

ROOT = os.path.join(os.path.dirname(__file__), "..")
RAW = os.path.join(ROOT, "data", "raw", "diabetes_raw.csv")
PROCESSED_DIR = os.path.join(ROOT, "data", "processed")
os.makedirs(PROCESSED_DIR, exist_ok=True)
SCALER_PATH = os.path.join(PROCESSED_DIR, "scaler.joblib")

def run(test_size=0.2, random_state=42):
    df = pd.read_csv(RAW)
    X = df.drop(columns=["target"])
    y = df["target"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    pd.DataFrame(X_train_scaled, columns=X.columns).assign(target=y_train.reset_index(drop=True)).to_csv(
        os.path.join(PROCESSED_DIR, "train.csv"), index=False
    )
    pd.DataFrame(X_test_scaled, columns=X.columns).assign(target=y_test.reset_index(drop=True)).to_csv(
        os.path.join(PROCESSED_DIR, "test.csv"), index=False
    )
    joblib.dump(scaler, SCALER_PATH)
    print(f"Preprocessed data saved to {PROCESSED_DIR} and scaler to {SCALER_PATH}")

if __name__ == "__main__":
    run()