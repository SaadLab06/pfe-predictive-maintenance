"""
Continuous predictor service — scores the latest feature window every 30 seconds.
"""

import time
import os
import sqlite3
import numpy as np
import joblib
from datetime import datetime

DB_PATH = "/home/maintlab2/pfe/sensor_data.db"
MODEL_DIR = "/home/maintlab2/pfe/models"
INTERVAL = 30  # seconds between predictions

FEATURES = [
    "rms", "peak_x", "peak_y", "peak_z",
    "std_x", "std_y", "std_z",
    "kurtosis_x", "kurtosis_y", "kurtosis_z",
    "dominant_freq", "energy",
]


def load_model():
    model = joblib.load(os.path.join(MODEL_DIR, "isolation_forest.joblib"))
    scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.joblib"))
    return model, scaler


def run():
    print(f"Starting predictor service (every {INTERVAL}s)...")
    model, scaler = load_model()
    print("Model loaded.")

    last_scored_id = None

    while True:
        try:
            conn = sqlite3.connect(DB_PATH)
            conn.row_factory = sqlite3.Row
            c = conn.cursor()

            row = c.execute(
                "SELECT * FROM feature_windows ORDER BY id DESC LIMIT 1"
            ).fetchone()

            if row and row["id"] != last_scored_id:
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
                last_scored_id = row["id"]

                status = "ANOMALY" if anomaly_flag else "NORMAL"
                print(f"[{now}] Health: {health_score:.1f}% | {status} | Score: {score:.4f}")
            else:
                print(f"[{datetime.now().isoformat()}] No new data to score.")

            conn.close()
        except Exception as e:
            print(f"[{datetime.now().isoformat()}] Error: {e}")

        time.sleep(INTERVAL)


if __name__ == "__main__":
    run()
