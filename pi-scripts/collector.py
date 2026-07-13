import time
import math
import sqlite3
import numpy as np
from scipy import stats
from scipy.fft import rfft, rfftfreq
from datetime import datetime, timezone
import board
import busio
import adafruit_adxl34x

# ── Config ──
DB_PATH = "/home/maintlab2/pfe/sensor_data.db"
SAMPLE_RATE = 200          # Hz (readings per second)
WINDOW_SECONDS = 5         # Compute features every 5 seconds
WINDOW_SIZE = SAMPLE_RATE * WINDOW_SECONDS  # 1000 samples per window
SAVE_RAW = False           # Set True if you want raw data (uses lots of storage)

# ── Init Sensor ──
i2c = busio.I2C(board.SCL, board.SDA)
accel = adafruit_adxl34x.ADXL345(i2c)
accel.data_rate = adafruit_adxl34x.DataRate.RATE_200_HZ
accel.range = adafruit_adxl34x.Range.RANGE_16_G

# ── Init Database ──
conn = sqlite3.connect(DB_PATH)
cursor = conn.cursor()


def compute_features(x_arr, y_arr, z_arr, window_start, window_end):
    """Compute statistical + frequency features from a window of readings."""
    x, y, z = np.array(x_arr), np.array(y_arr), np.array(z_arr)
    magnitude = np.sqrt(x**2 + y**2 + z**2)

    # RMS vibration
    rms = np.sqrt(np.mean(magnitude**2))

    # Peak values
    peak_x, peak_y, peak_z = np.max(np.abs(x)), np.max(np.abs(y)), np.max(np.abs(z))

    # Statistical features
    mean_x, mean_y, mean_z = np.mean(x), np.mean(y), np.mean(z)
    std_x, std_y, std_z = np.std(x), np.std(y), np.std(z)
    kurt_x = stats.kurtosis(x) if len(x) > 3 else 0
    kurt_y = stats.kurtosis(y) if len(y) > 3 else 0
    kurt_z = stats.kurtosis(z) if len(z) > 3 else 0

    # Frequency domain — dominant frequency from FFT
    fft_vals = np.abs(rfft(magnitude))
    freqs = rfftfreq(len(magnitude), 1.0 / SAMPLE_RATE)
    # Skip DC component (index 0), then map back to correct frequency bin
    dominant_freq = freqs[np.argmax(fft_vals[1:]) + 1] if len(fft_vals) > 1 else 0

    # Signal energy
    energy = np.sum(magnitude**2)

    return {
        "window_start": window_start,
        "window_end": window_end,
        "rms": rms,
        "peak_x": peak_x, "peak_y": peak_y, "peak_z": peak_z,
        "mean_x": mean_x, "mean_y": mean_y, "mean_z": mean_z,
        "std_x": std_x, "std_y": std_y, "std_z": std_z,
        "kurtosis_x": kurt_x, "kurtosis_y": kurt_y, "kurtosis_z": kurt_z,
        "dominant_freq": dominant_freq,
        "energy": energy,
        "sample_count": len(x)
    }


def save_features(features):
    """Insert computed features into SQLite."""
    cursor.execute('''
        INSERT INTO feature_windows
        (window_start, window_end, rms, peak_x, peak_y, peak_z,
         mean_x, mean_y, mean_z, std_x, std_y, std_z,
         kurtosis_x, kurtosis_y, kurtosis_z, dominant_freq, energy, sample_count)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ''', (
        features["window_start"], features["window_end"],
        features["rms"],
        features["peak_x"], features["peak_y"], features["peak_z"],
        features["mean_x"], features["mean_y"], features["mean_z"],
        features["std_x"], features["std_y"], features["std_z"],
        features["kurtosis_x"], features["kurtosis_y"], features["kurtosis_z"],
        features["dominant_freq"], features["energy"], features["sample_count"]
    ))
    conn.commit()


def save_raw(timestamp, x, y, z, magnitude):
    """Optionally save raw readings (high storage cost)."""
    cursor.execute(
        "INSERT INTO raw_readings (timestamp, x, y, z, magnitude) VALUES (?, ?, ?, ?, ?)",
        (timestamp, x, y, z, magnitude)
    )


def main():
    print(f"Starting data collection at {SAMPLE_RATE}Hz...")
    print(f"Computing features every {WINDOW_SECONDS}s ({WINDOW_SIZE} samples)")
    print("Press Ctrl+C to stop.\n")

    x_buf, y_buf, z_buf = [], [], []
    window_start = datetime.now(timezone.utc).isoformat()
    sample_interval = 1.0 / SAMPLE_RATE

    try:
        while True:
            loop_start = time.monotonic()

            x, y, z = accel.acceleration
            magnitude = math.sqrt(x**2 + y**2 + z**2)

            x_buf.append(x)
            y_buf.append(y)
            z_buf.append(z)

            if SAVE_RAW:
                ts = datetime.now(timezone.utc).isoformat()
                save_raw(ts, x, y, z, magnitude)

            # When window is full, compute and save features
            if len(x_buf) >= WINDOW_SIZE:
                window_end = datetime.now(timezone.utc).isoformat()
                features = compute_features(x_buf, y_buf, z_buf, window_start, window_end)
                save_features(features)

                print(f"[{window_end}] RMS={features['rms']:.4f} | "
                      f"DomFreq={features['dominant_freq']:.1f}Hz | "
                      f"Energy={features['energy']:.1f}")

                # Reset buffers
                x_buf, y_buf, z_buf = [], [], []
                window_start = datetime.now(timezone.utc).isoformat()

                # Commit raw data if saving
                if SAVE_RAW:
                    conn.commit()

            # Maintain consistent sample rate
            elapsed = time.monotonic() - loop_start
            sleep_time = sample_interval - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)

    except KeyboardInterrupt:
        print("\nStopping data collection...")
        conn.close()
        print("Database closed. Done.")


if __name__ == "__main__":
    main()
