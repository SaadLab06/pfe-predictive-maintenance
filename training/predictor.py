"""
ML inference module for vibration anomaly detection.

Loads the trained Isolation Forest model and scaler,
scores feature vectors, and returns health assessments.
"""

import os
import numpy as np
import joblib

MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")

FEATURES = [
    "rms", "peak_x", "peak_y", "peak_z",
    "std_x", "std_y", "std_z",
    "kurtosis_x", "kurtosis_y", "kurtosis_z",
    "dominant_freq", "energy",
]


class VibrationPredictor:
    def __init__(self, model_dir=MODEL_DIR):
        model_path = os.path.join(model_dir, "isolation_forest.joblib")
        scaler_path = os.path.join(model_dir, "scaler.joblib")

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model not found: {model_path}. Run train_isolation_forest.py first.")
        if not os.path.exists(scaler_path):
            raise FileNotFoundError(f"Scaler not found: {scaler_path}. Run train_isolation_forest.py first.")

        self.model = joblib.load(model_path)
        self.scaler = joblib.load(scaler_path)

    def predict(self, features: dict) -> dict:
        """
        Score a single feature vector.

        Args:
            features: dict with keys matching FEATURES list

        Returns:
            dict with health_score, anomaly_flag, anomaly_score, feature_values
        """
        values = [features[f] for f in FEATURES]
        X = np.array(values).reshape(1, -1)
        X_scaled = self.scaler.transform(X)

        # Isolation Forest: 1 = normal, -1 = anomaly
        raw_pred = self.model.predict(X_scaled)[0]
        score = self.model.decision_function(X_scaled)[0]

        # Convert score to health percentage (0-100)
        # score > 0 = normal, score < 0 = anomalous
        # Typical range: -0.5 to +0.5
        health_score = max(0.0, min(100.0, (score + 0.5) * 100))

        return {
            "health_score": round(health_score, 1),
            "anomaly_flag": 1 if raw_pred == -1 else 0,
            "anomaly_score": round(float(score), 4),
            "feature_values": {f: round(v, 4) for f, v in zip(FEATURES, values)},
        }


if __name__ == "__main__":
    # Quick test with sample data
    predictor = VibrationPredictor()

    # Normal sample
    normal = {
        "rms": 9.82, "peak_x": 1.1, "peak_y": 1.0, "peak_z": 10.1,
        "std_x": 0.12, "std_y": 0.10, "std_z": 0.08,
        "kurtosis_x": 3.1, "kurtosis_y": 2.9, "kurtosis_z": 3.0,
        "dominant_freq": 50.0, "energy": 9650.0,
    }
    result = predictor.predict(normal)
    print(f"Normal sample: health={result['health_score']}%, anomaly={result['anomaly_flag']}")

    # Anomalous sample
    anomalous = {
        "rms": 14.5, "peak_x": 7.0, "peak_y": 6.5, "peak_z": 15.0,
        "std_x": 1.5, "std_y": 1.2, "std_z": 0.9,
        "kurtosis_x": 8.0, "kurtosis_y": 7.0, "kurtosis_z": 5.5,
        "dominant_freq": 85.0, "energy": 20000.0,
    }
    result = predictor.predict(anomalous)
    print(f"Anomaly sample: health={result['health_score']}%, anomaly={result['anomaly_flag']}")
