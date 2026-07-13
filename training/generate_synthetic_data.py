"""
Generate synthetic vibration feature data mimicking ADXL345 sensor output.

Produces ~5000 normal samples and ~250 anomalous samples (5%) with
realistic distributions for all 12 features used by the ML pipeline.
"""

import numpy as np
import pandas as pd
import os

SEED = 42
NUM_NORMAL = 5000
NUM_ANOMALY = 250
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "data")


def generate_normal_samples(n, rng):
    """Generate feature vectors representing healthy machine vibration."""
    return pd.DataFrame({
        # RMS vibration (m/s²) — gravity-dominated, ~9.8 with small variation
        "rms": rng.normal(9.81, 0.15, n),
        # Peak acceleration per axis
        "peak_x": rng.normal(1.2, 0.3, n),
        "peak_y": rng.normal(1.1, 0.25, n),
        "peak_z": rng.normal(10.0, 0.4, n),  # Z axis has gravity component
        # Standard deviation per axis — low for stable machine
        "std_x": rng.exponential(0.15, n) + 0.05,
        "std_y": rng.exponential(0.12, n) + 0.04,
        "std_z": rng.exponential(0.10, n) + 0.03,
        # Kurtosis — near 3.0 (Gaussian) for normal vibration
        "kurtosis_x": rng.normal(3.0, 0.5, n),
        "kurtosis_y": rng.normal(3.0, 0.4, n),
        "kurtosis_z": rng.normal(3.0, 0.3, n),
        # Dominant frequency (Hz) — machine-specific, e.g. 50Hz motor
        "dominant_freq": rng.normal(50.0, 5.0, n),
        # Signal energy — proportional to RMS²
        "energy": rng.normal(9600.0, 300.0, n),
        "label": 0,
    })


def generate_anomaly_samples(n, rng):
    """Generate feature vectors representing degraded/faulty conditions."""
    # Mix of different anomaly types
    n_imbalance = n // 3
    n_bearing = n // 3
    n_looseness = n - n_imbalance - n_bearing

    samples = []

    # Type 1: Imbalance — higher RMS, shifted dominant frequency
    imbalance = pd.DataFrame({
        "rms": rng.normal(12.5, 1.0, n_imbalance),
        "peak_x": rng.normal(4.0, 1.0, n_imbalance),
        "peak_y": rng.normal(3.5, 0.8, n_imbalance),
        "peak_z": rng.normal(12.0, 1.5, n_imbalance),
        "std_x": rng.exponential(0.8, n_imbalance) + 0.5,
        "std_y": rng.exponential(0.7, n_imbalance) + 0.4,
        "std_z": rng.exponential(0.5, n_imbalance) + 0.3,
        "kurtosis_x": rng.normal(4.5, 1.0, n_imbalance),
        "kurtosis_y": rng.normal(4.0, 0.8, n_imbalance),
        "kurtosis_z": rng.normal(3.5, 0.6, n_imbalance),
        "dominant_freq": rng.normal(25.0, 3.0, n_imbalance),  # sub-harmonic
        "energy": rng.normal(15000.0, 2000.0, n_imbalance),
        "label": 1,
    })
    samples.append(imbalance)

    # Type 2: Bearing fault — spiky kurtosis, high-frequency content
    bearing = pd.DataFrame({
        "rms": rng.normal(11.0, 0.8, n_bearing),
        "peak_x": rng.normal(6.0, 2.0, n_bearing),
        "peak_y": rng.normal(5.5, 1.8, n_bearing),
        "peak_z": rng.normal(11.5, 1.0, n_bearing),
        "std_x": rng.exponential(0.6, n_bearing) + 0.4,
        "std_y": rng.exponential(0.5, n_bearing) + 0.3,
        "std_z": rng.exponential(0.4, n_bearing) + 0.2,
        "kurtosis_x": rng.normal(7.0, 2.0, n_bearing),  # impulsive → high kurtosis
        "kurtosis_y": rng.normal(6.5, 1.5, n_bearing),
        "kurtosis_z": rng.normal(5.0, 1.0, n_bearing),
        "dominant_freq": rng.normal(85.0, 10.0, n_bearing),  # high-freq harmonics
        "energy": rng.normal(13000.0, 1500.0, n_bearing),
        "label": 1,
    })
    samples.append(bearing)

    # Type 3: Mechanical looseness — broadband vibration, irregular
    looseness = pd.DataFrame({
        "rms": rng.normal(13.0, 1.5, n_looseness),
        "peak_x": rng.normal(5.0, 1.5, n_looseness),
        "peak_y": rng.normal(5.0, 1.5, n_looseness),
        "peak_z": rng.normal(13.0, 2.0, n_looseness),
        "std_x": rng.exponential(1.0, n_looseness) + 0.8,
        "std_y": rng.exponential(1.0, n_looseness) + 0.7,
        "std_z": rng.exponential(0.8, n_looseness) + 0.5,
        "kurtosis_x": rng.normal(5.0, 1.5, n_looseness),
        "kurtosis_y": rng.normal(5.0, 1.5, n_looseness),
        "kurtosis_z": rng.normal(4.5, 1.0, n_looseness),
        "dominant_freq": rng.uniform(10.0, 90.0, n_looseness),  # broadband
        "energy": rng.normal(16000.0, 3000.0, n_looseness),
        "label": 1,
    })
    samples.append(looseness)

    return pd.concat(samples, ignore_index=True)


def main():
    rng = np.random.default_rng(SEED)

    print("Generating synthetic vibration data...")
    normal = generate_normal_samples(NUM_NORMAL, rng)
    anomaly = generate_anomaly_samples(NUM_ANOMALY, rng)

    df = pd.concat([normal, anomaly], ignore_index=True)
    # Shuffle so anomalies aren't all at the end
    df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)

    # Clip negative values (physical quantities can't be negative)
    for col in ["rms", "peak_x", "peak_y", "peak_z", "std_x", "std_y", "std_z", "energy"]:
        df[col] = df[col].clip(lower=0.01)
    df["dominant_freq"] = df["dominant_freq"].clip(lower=0.1)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    output_path = os.path.join(OUTPUT_DIR, "synthetic_features.csv")
    df.to_csv(output_path, index=False)

    print(f"Saved {len(df)} samples to {output_path}")
    print(f"  Normal:  {(df['label'] == 0).sum()}")
    print(f"  Anomaly: {(df['label'] == 1).sum()}")
    print(f"\nFeature stats (normal only):")
    print(df[df["label"] == 0].describe().round(3).to_string())


if __name__ == "__main__":
    main()
