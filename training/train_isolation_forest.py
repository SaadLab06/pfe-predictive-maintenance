"""
Train an Isolation Forest anomaly detector on synthetic vibration data.

Trains only on normal samples, evaluates on the full dataset,
and saves the model + scaler for deployment.
"""

import os
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
import joblib

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")

FEATURES = [
    "rms", "peak_x", "peak_y", "peak_z",
    "std_x", "std_y", "std_z",
    "kurtosis_x", "kurtosis_y", "kurtosis_z",
    "dominant_freq", "energy",
]


def main():
    # Load data
    data_path = os.path.join(DATA_DIR, "synthetic_features.csv")
    df = pd.read_csv(data_path)
    print(f"Loaded {len(df)} samples ({(df['label']==0).sum()} normal, {(df['label']==1).sum()} anomaly)")

    # Split: train on normal only
    normal = df[df["label"] == 0]
    X_train = normal[FEATURES].values

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    # Train Isolation Forest
    print("\nTraining Isolation Forest...")
    model = IsolationForest(
        n_estimators=200,
        contamination=0.05,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train_scaled)
    print("Training complete.")

    # Evaluate on full dataset
    X_all = df[FEATURES].values
    X_all_scaled = scaler.transform(X_all)

    # Isolation Forest: 1 = normal, -1 = anomaly
    raw_preds = model.predict(X_all_scaled)
    # Convert to our convention: 0 = normal, 1 = anomaly
    preds = (raw_preds == -1).astype(int)
    true_labels = df["label"].values

    print("\n--- Evaluation ---")
    print(classification_report(true_labels, preds, target_names=["Normal", "Anomaly"]))
    print("Confusion Matrix:")
    print(confusion_matrix(true_labels, preds))

    # Show anomaly scores
    scores = model.decision_function(X_all_scaled)
    print(f"\nAnomaly scores — Normal mean: {scores[true_labels==0].mean():.4f}, "
          f"Anomaly mean: {scores[true_labels==1].mean():.4f}")

    # Save model and scaler
    os.makedirs(MODEL_DIR, exist_ok=True)
    model_path = os.path.join(MODEL_DIR, "isolation_forest.joblib")
    scaler_path = os.path.join(MODEL_DIR, "scaler.joblib")
    joblib.dump(model, model_path)
    joblib.dump(scaler, scaler_path)
    print(f"\nModel saved to {model_path}")
    print(f"Scaler saved to {scaler_path}")


if __name__ == "__main__":
    main()
