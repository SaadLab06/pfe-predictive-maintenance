"""
Pi predictor — loads trained model, scores latest feature window,
saves prediction to SQLite.
"""

import os
import sqlite3
import numpy as np
import joblib
from datetime import datetime

DB_PATH = "/home/maintlab2/pfe/sensor_data.db"
MODEL_DIR = "/home/maintlab2/pfe/models"

FEATURES = [
    "rms", "peak_x", "peak_y", "peak_z",
    "std_x", "std_y", "std_z",
    "kurtosis_x", "kurtosis_y", "kurtosis_z",
    "dominant_freq", "energy",
]


def load_model():
    model_path = os.path.join(MODEL_DIR, "isolation_forest.joblib")
    scaler_path = os.path.join(MODEL_DIR, "scaler.joblib")

    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")
    if not os.path.exists(scaler_path):
        raise FileNotFoundError(f"Scaler not found: {scaler_path}")

    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    return model, scaler


def predict_latest():
    model, scaler = load_model()

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    c = conn.cursor()

    row = c.execute(
        "SELECT * FROM feature_windows ORDER BY id DESC LIMIT 1"
    ).fetchone()

    if not row:
        print("No feature windows to score.")
        conn.close()
        return

    values = [row[f] for f in FEATURES]
    X = np.array(values).reshape(1, -1)
    X_scaled = scaler.transform(X)

    raw_pred = model.predict(X_scaled)[0]
    score = model.decision_function(X_scaled)[0]
    health_score = max(0.0, min(100.0, (score + 0.5) * 100))

    anomaly_flag = 1 if raw_pred == -1 else 0
    now = datetime.now().isoformat()

    c.execute(
        "INSERT INTO predictions (timestamp, health_score, anomaly_flag, anomaly_score, model_version) VALUES (?, ?, ?, ?, ?)",
        (now, round(health_score, 1), anomaly_flag, round(float(score), 4), "isolation_forest_v1"),
    )
    conn.commit()
    conn.close()

    status = "ANOMALY" if anomaly_flag else "NORMAL"
    print(f"[{now}] Health: {health_score:.1f}% | {status} | Score: {score:.4f}")


if __name__ == "__main__":
    predict_latest()
