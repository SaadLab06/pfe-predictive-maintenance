# ADXL345 Predictive Maintenance — Full Plan (A to Z)

## Quick Answer: Where to Train the Model?

| Task | Where | Why |
|---|---|---|
| **Data collection** | Raspberry Pi | It's connected to the sensor |
| **Model training** | **Your laptop (RTX 4060 8GB)** | Pi is too weak — your GPU will train models in minutes |
| **Inference (predictions)** | Raspberry Pi | Run the trained model locally for real-time alerts |

**Never train on the Pi.** A Raspberry Pi has 1-8GB RAM and a weak CPU. Your laptop with the **RTX 4060 (8GB VRAM)** is more than enough for every model in this project — Isolation Forest, XGBoost, and LSTM Autoencoders will all train in minutes.

---

## Shopping List

### Hardware

| Item | Estimated Price | Notes |
|---|---|---|
| Raspberry Pi 4 (4GB) or Pi 5 | ~$55-80 | 4GB minimum, 8GB preferred |
| USB drive 32GB+ (USB 3.0) | ~$8-15 | Your boot + storage drive (no microSD needed) |
| USB-C power supply (5V 3A) | ~$10 | Official Pi power supply recommended |
| ADXL345 sensor module | ~$3-8 | Get a breakout board (GY-291) |
| Jumper wires (female-to-female) | ~$3 | 4 wires needed |
| Ethernet cable (optional) | ~$5 | For initial headless setup |

### Software (all free)

- Raspberry Pi OS (Lite or Desktop)
- Python 3.9+
- InfluxDB Cloud account (free tier)
- Grafana Cloud account (free tier)
- CUDA + cuDNN (for GPU-accelerated training on your laptop)
- TensorFlow or PyTorch (with CUDA support)

---

## Phase 0: Raspberry Pi Setup (Day 1)

### Step 0.1 — Flash the OS to USB Drive

**Important:** Raspberry Pi 4 and Pi 5 support booting directly from USB. No microSD card needed.

#### For Pi 4: Enable USB Boot (one-time setup)

If your Pi 4 has never booted from USB before, you need to update the bootloader first. You have two options:

**Option A — If you can borrow a microSD card temporarily:**

1. Use Raspberry Pi Imager → choose **Misc utility images → Bootloader (USB Boot)**
2. Flash it to a microSD → insert into Pi → power on for 10 seconds → the green LED will blink steadily when done
3. Power off → remove the microSD → you never need it again

**Option B — If your Pi 4 already has updated firmware (2020+):**

USB boot may already be enabled. Try flashing directly to USB and booting — if it works, you're good.

#### For Pi 5: USB boot works out of the box. No extra steps needed.

#### Flash Raspberry Pi OS to USB Drive

1. Download **Raspberry Pi Imager** on your laptop
2. Plug in your USB drive → Open Imager
3. Choose: **Raspberry Pi OS Lite (64-bit)** — no desktop needed, saves resources
4. **Select your USB drive** as the target storage (NOT your laptop's drive!)
5. Click ⚙️ gear before writing:
   - ✅ Enable SSH
   - ✅ Set username: `saad` / password: (your choice)
   - ✅ Configure Wi-Fi (your home network)
   - ✅ Set timezone to Africa/Algiers
6. Write → Eject → Plug USB drive into a **blue USB 3.0 port** on the Pi

### Step 0.2 — First Boot & Connect

1. Make sure USB drive is in a **blue USB 3.0 port** on the Pi
2. Plug in Pi power supply
3. Wait 60-90 seconds (USB boot can be slightly slower on first boot)
4. From your laptop terminal:

```bash
ssh saad@raspberrypi.local
```

If that doesn't work, find the IP from your router admin page and use:

```bash
ssh saad@192.168.x.x
```

### Step 0.3 — System Update & Essential Packages

```bash
# Update everything
sudo apt update && sudo apt full-upgrade -y

# Install Python essentials
sudo apt install -y python3-pip python3-venv python3-smbus i2c-tools git

# Create project directory
mkdir -p ~/predictive-maintenance
cd ~/predictive-maintenance

# Create Python virtual environment
python3 -m venv venv
source venv/bin/activate

# Install Python packages
pip install adafruit-circuitpython-adxl34x influxdb-client numpy scipy sqlite-utils
```

### Step 0.4 — Enable I2C (for ADXL345 communication)

```bash
sudo raspi-config
```

Navigate: **Interface Options → I2C → Enable → Finish → Reboot**

```bash
sudo reboot
```

---

## Phase 1: Wire the Sensor & Verify (Day 1-2)

### Step 1.1 — Wire ADXL345 to Pi

```
ADXL345 Pin    →    Raspberry Pi Pin
─────────────────────────────────────
VCC            →    Pin 1  (3.3V)
GND            →    Pin 6  (GND)
SDA            →    Pin 3  (GPIO 2 / SDA)
SCL            →    Pin 5  (GPIO 3 / SCL)
```

**⚠️ Use 3.3V NOT 5V — 5V will damage the sensor.**

### Step 1.2 — Verify the Sensor is Detected

```bash
sudo i2cdetect -y 1
```

You should see `53` (the ADXL345 default address) in the grid. If you see it, the sensor is wired correctly.

### Step 1.3 — Quick Test Script

Create `~/predictive-maintenance/test_sensor.py`:

```python
import time
import board
import busio
import adafruit_adxl34x

i2c = busio.I2C(board.SCL, board.SDA)
accelerometer = adafruit_adxl34x.ADXL345(i2c)

# Set to max data rate for vibration monitoring
accelerometer.data_rate = adafruit_adxl34x.DataRate.RATE_400_HZ
accelerometer.range = adafruit_adxl34x.Range.RANGE_16_G

print("Reading ADXL345... (Ctrl+C to stop)")
while True:
    x, y, z = accelerometer.acceleration
    print(f"X: {x:.4f}  Y: {y:.4f}  Z: {z:.4f} m/s²")
    time.sleep(0.01)
```

Run it:

```bash
cd ~/predictive-maintenance
source venv/bin/activate
python test_sensor.py
```

You should see live X, Y, Z values changing when you tap/shake the sensor.

---

## Phase 2: Local Data Storage — SQLite (Day 2-3)

### Step 2.1 — Database Schema

Create `~/predictive-maintenance/database.py`:

```python
import sqlite3
from datetime import datetime

DB_PATH = "/home/saad/predictive-maintenance/sensor_data.db"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()

    # Raw high-frequency readings
    c.execute('''CREATE TABLE IF NOT EXISTS raw_readings (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TEXT NOT NULL,
        x REAL NOT NULL,
        y REAL NOT NULL,
        z REAL NOT NULL,
        magnitude REAL NOT NULL,
        synced INTEGER DEFAULT 0
    )''')

    # Aggregated feature windows (computed every N seconds)
    c.execute('''CREATE TABLE IF NOT EXISTS feature_windows (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        window_start TEXT NOT NULL,
        window_end TEXT NOT NULL,
        rms REAL,
        peak_x REAL,
        peak_y REAL,
        peak_z REAL,
        mean_x REAL,
        mean_y REAL,
        mean_z REAL,
        std_x REAL,
        std_y REAL,
        std_z REAL,
        kurtosis_x REAL,
        kurtosis_y REAL,
        kurtosis_z REAL,
        dominant_freq REAL,
        energy REAL,
        sample_count INTEGER,
        synced INTEGER DEFAULT 0
    )''')

    # Predictions / health scores
    c.execute('''CREATE TABLE IF NOT EXISTS predictions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TEXT NOT NULL,
        health_score REAL,
        anomaly_flag INTEGER,
        anomaly_score REAL,
        model_version TEXT
    )''')

    conn.commit()
    conn.close()
    print("Database initialized.")

if __name__ == "__main__":
    init_db()
```

### Step 2.2 — Why SQLite as Buffer?

- Acts as a **safety net** — if Wi-Fi drops or InfluxDB is down, data isn't lost
- The `synced` column tracks what's been uploaded to the cloud
- Periodically, a sync script pushes un-synced rows to InfluxDB and marks them `synced = 1`
- Old synced data can be pruned to save USB drive space

---

## Phase 3: Cloud Storage — InfluxDB Setup (Day 3-4)

### Step 3.1 — Create InfluxDB Cloud Account

1. Go to **https://cloud2.influxdata.com/signup**
2. Sign up (free tier)
3. Create an organization (e.g., `saad-iot`)
4. Create a **bucket** named `sensor_data` (set retention to 30 days for free tier)
5. Go to **API Tokens** → Generate an **All Access Token**
6. Save these 3 values:
   - `INFLUX_URL` (e.g., `https://eu-central-1-1.aws.cloud2.influxdata.com`)
   - `INFLUX_ORG` (e.g., `saad-iot`)
   - `INFLUX_TOKEN` (the long API token string)

### Step 3.2 — Config File on the Pi

Create `~/predictive-maintenance/.env`:

```env
INFLUX_URL=https://your-region.aws.cloud2.influxdata.com
INFLUX_ORG=saad-iot
INFLUX_BUCKET=sensor_data
INFLUX_TOKEN=your-token-here
```

**⚠️ Never commit this file to git.**

### Step 3.3 — InfluxDB Write Script

Create `~/predictive-maintenance/influx_sync.py`:

```python
import os
import sqlite3
from datetime import datetime
from influxdb_client import InfluxDBClient, Point, WritePrecision
from influxdb_client.client.write_api import SYNCHRONOUS
from dotenv import load_dotenv

load_dotenv()

DB_PATH = "/home/saad/predictive-maintenance/sensor_data.db"

client = InfluxDBClient(
    url=os.getenv("INFLUX_URL"),
    token=os.getenv("INFLUX_TOKEN"),
    org=os.getenv("INFLUX_ORG")
)
write_api = client.write_api(write_options=SYNCHRONOUS)
bucket = os.getenv("INFLUX_BUCKET")
org = os.getenv("INFLUX_ORG")

def sync_features():
    """Push un-synced feature windows to InfluxDB"""
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()

    c.execute("SELECT * FROM feature_windows WHERE synced = 0 LIMIT 500")
    rows = c.fetchall()

    if not rows:
        print("Nothing to sync.")
        return

    points = []
    ids_to_mark = []

    for row in rows:
        point = (
            Point("vibration_features")
            .tag("sensor_id", "adxl345_01")
            .field("rms", row[3])
            .field("peak_x", row[4])
            .field("peak_y", row[5])
            .field("peak_z", row[6])
            .field("mean_x", row[7])
            .field("mean_y", row[8])
            .field("mean_z", row[9])
            .field("std_x", row[10])
            .field("std_y", row[11])
            .field("std_z", row[12])
            .field("kurtosis_x", row[13])
            .field("kurtosis_y", row[14])
            .field("kurtosis_z", row[15])
            .field("dominant_freq", row[16])
            .field("energy", row[17])
            .field("sample_count", row[18])
            .time(row[1], WritePrecision.S)
        )
        points.append(point)
        ids_to_mark.append(row[0])

    write_api.write(bucket=bucket, org=org, record=points)

    # Mark as synced
    c.executemany(
        "UPDATE feature_windows SET synced = 1 WHERE id = ?",
        [(id,) for id in ids_to_mark]
    )
    conn.commit()
    conn.close()
    print(f"Synced {len(points)} feature windows to InfluxDB.")

if __name__ == "__main__":
    sync_features()
```

---

## Phase 4: Main Data Collection Script (Day 4-6)

This is the core script that runs 24/7 on the Pi.

Create `~/predictive-maintenance/collector.py`:

```python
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
DB_PATH = "/home/saad/predictive-maintenance/sensor_data.db"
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
    dominant_freq = freqs[np.argmax(fft_vals[1:])] if len(fft_vals) > 1 else 0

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
```

---

## Phase 5: Automate Everything with systemd (Day 6-7)

### Step 5.1 — Auto-start Data Collection on Boot

Create `/etc/systemd/system/sensor-collector.service`:

```ini
[Unit]
Description=ADXL345 Vibration Data Collector
After=network.target

[Service]
Type=simple
User=saad
WorkingDirectory=/home/saad/predictive-maintenance
ExecStart=/home/saad/predictive-maintenance/venv/bin/python collector.py
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
```

Enable it:

```bash
sudo systemctl enable sensor-collector.service
sudo systemctl start sensor-collector.service
sudo systemctl status sensor-collector.service
```

### Step 5.2 — Auto-sync to InfluxDB Every 5 Minutes

Add a cron job:

```bash
crontab -e
```

Add this line:

```
*/5 * * * * /home/saad/predictive-maintenance/venv/bin/python /home/saad/predictive-maintenance/influx_sync.py >> /home/saad/predictive-maintenance/sync.log 2>&1
```

### Step 5.3 — Auto-clean Old Synced Data (Weekly)

Create `~/predictive-maintenance/cleanup.py`:

```python
import sqlite3

DB_PATH = "/home/saad/predictive-maintenance/sensor_data.db"

conn = sqlite3.connect(DB_PATH)
c = conn.cursor()

# Delete raw readings older than 7 days that are already synced
c.execute("DELETE FROM raw_readings WHERE synced = 1 AND timestamp < datetime('now', '-7 days')")
c.execute("DELETE FROM feature_windows WHERE synced = 1 AND timestamp < datetime('now', '-30 days')")

deleted = c.rowcount
conn.commit()
conn.close()
print(f"Cleaned up {deleted} old rows.")
```

Add to cron (runs every Sunday at 3am):

```bash
0 3 * * 0 /home/saad/predictive-maintenance/venv/bin/python /home/saad/predictive-maintenance/cleanup.py
```

---

## Phase 6: Collect Baseline Data (Week 2-4)

**This is the most important phase.** You need data before you can train anything.

### What to Do

1. **Mount the sensor on the machine/equipment** you want to monitor
2. **Let it run 24/7 for 2-3 weeks** under normal operating conditions
3. This becomes your **"healthy" baseline**
4. Monitor the InfluxDB dashboard to make sure data is flowing

### How Much Data You Need

| Model Type | Minimum Data | Ideal Data |
|---|---|---|
| Isolation Forest (anomaly detection) | 3-5 days of normal | 2+ weeks |
| Autoencoder | 1-2 weeks of normal | 1+ month |
| LSTM (remaining useful life) | Multiple run-to-failure cycles | 3+ failure cycles |

### Optional: Simulate Failures

To get labeled "failure" data, carefully simulate degradation:

- Loosen the sensor mounting gradually
- Add weight/imbalance to rotating equipment
- Partially block ventilation (overheating)
- Misalign components slightly

**Label these time periods** in a separate CSV or table so your model knows what "degraded" looks like.

---

## Phase 7: Train the ML Model (Week 4-6)

### WHERE: Your Laptop (RTX 4060 8GB VRAM)

Your RTX 4060 will handle every model in this project easily. The sensor dataset is small (a few hundred MB), so training will take minutes.

#### Laptop Setup — Install CUDA + ML Libraries

```bash
# Create a project folder on your laptop
mkdir predictive-maintenance-training
cd predictive-maintenance-training

# Create virtual environment
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# Install ML libraries with CUDA support
pip install tensorflow[and-cuda]
# OR for PyTorch:
# pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

pip install scikit-learn pandas numpy scipy influxdb-client joblib matplotlib

# Verify GPU is detected
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
# Should output something like: [PhysicalDevice(name='/physical_device:GPU:0', device_type='GPU')]
```

### Step 7.1 — Export Training Data from InfluxDB

Run this on your laptop:

```python
from influxdb_client import InfluxDBClient
import pandas as pd

client = InfluxDBClient(url="YOUR_URL", token="YOUR_TOKEN", org="YOUR_ORG")
query_api = client.query_api()

query = '''
from(bucket: "sensor_data")
  |> range(start: -30d)
  |> filter(fn: (r) => r._measurement == "vibration_features")
  |> pivot(rowKey:["_time"], columnKey: ["_field"], valueColumn: "_value")
'''

df = query_api.query_data_frame(query)
df.to_csv("training_data.csv", index=False)
print(f"Exported {len(df)} rows")
```

### Step 7.2 — Model 1: Isolation Forest (Start Here)

**No failure labels needed.** Learns what "normal" looks like, flags outliers.

```python
import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
import joblib

# Load data
df = pd.read_csv("training_data.csv")
features = ["rms", "peak_x", "peak_y", "peak_z", "std_x", "std_y", "std_z",
            "kurtosis_x", "kurtosis_y", "kurtosis_z", "dominant_freq", "energy"]

X = df[features].dropna()

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train Isolation Forest
model = IsolationForest(
    n_estimators=200,
    contamination=0.05,  # expect ~5% anomalies
    random_state=42
)
model.fit(X_scaled)

# Predict: 1 = normal, -1 = anomaly
predictions = model.predict(X_scaled)
scores = model.decision_function(X_scaled)

print(f"Normal: {sum(predictions == 1)}, Anomalies: {sum(predictions == -1)}")

# Save model + scaler for deployment on Pi
joblib.dump(model, "isolation_forest_model.joblib")
joblib.dump(scaler, "scaler.joblib")
print("Model saved!")
```

### Step 7.3 — Model 2: LSTM Autoencoder (Advanced, Week 6+)

Train on normal data only. High reconstruction error = anomaly.

```python
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, RepeatVector, TimeDistributed, Dense

# Reshape data into sequences: (samples, timesteps, features)
SEQUENCE_LENGTH = 60  # 60 windows = 5 minutes of data

def create_sequences(data, seq_length):
    sequences = []
    for i in range(len(data) - seq_length):
        sequences.append(data[i:i + seq_length])
    return np.array(sequences)

X_seq = create_sequences(X_scaled, SEQUENCE_LENGTH)

# Build Autoencoder
input_layer = Input(shape=(SEQUENCE_LENGTH, len(features)))
# Encoder
encoded = LSTM(64, activation='relu', return_sequences=True)(input_layer)
encoded = LSTM(32, activation='relu', return_sequences=False)(encoded)
# Decoder
decoded = RepeatVector(SEQUENCE_LENGTH)(encoded)
decoded = LSTM(32, activation='relu', return_sequences=True)(decoded)
decoded = LSTM(64, activation='relu', return_sequences=True)(decoded)
decoded = TimeDistributed(Dense(len(features)))(decoded)

autoencoder = Model(input_layer, decoded)
autoencoder.compile(optimizer='adam', loss='mse')

# Train on NORMAL data only
autoencoder.fit(X_seq, X_seq, epochs=50, batch_size=32, validation_split=0.1)

# Threshold: mean + 2*std of reconstruction error on normal data
reconstructions = autoencoder.predict(X_seq)
mse = np.mean(np.power(X_seq - reconstructions, 2), axis=(1, 2))
threshold = np.mean(mse) + 2 * np.std(mse)
print(f"Anomaly threshold: {threshold:.6f}")

# Save
autoencoder.save("lstm_autoencoder.keras")

# Convert to TFLite for Pi deployment
converter = tf.lite.TFLiteConverter.from_keras_model(autoencoder)
tflite_model = converter.convert()
with open("autoencoder.tflite", "wb") as f:
    f.write(tflite_model)
print("TFLite model saved for Raspberry Pi!")
```

---

## Phase 8: Deploy Model on Raspberry Pi (Week 6-7)

### Step 8.1 — Transfer Model to Pi

From your laptop:

```bash
scp isolation_forest_model.joblib saad@raspberrypi.local:~/predictive-maintenance/
scp scaler.joblib saad@raspberrypi.local:~/predictive-maintenance/
```

### Step 8.2 — Real-time Prediction Script

Create `~/predictive-maintenance/predictor.py`:

```python
import sqlite3
import time
import joblib
import numpy as np
from datetime import datetime, timezone

DB_PATH = "/home/saad/predictive-maintenance/sensor_data.db"

# Load model
model = joblib.load("/home/saad/predictive-maintenance/isolation_forest_model.joblib")
scaler = joblib.load("/home/saad/predictive-maintenance/scaler.joblib")

FEATURES = ["rms", "peak_x", "peak_y", "peak_z", "std_x", "std_y", "std_z",
            "kurtosis_x", "kurtosis_y", "kurtosis_z", "dominant_freq", "energy"]

def predict_latest():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()

    # Get latest feature window
    c.execute("SELECT * FROM feature_windows ORDER BY id DESC LIMIT 1")
    row = c.fetchone()

    if not row:
        return

    # Extract features (match column order)
    values = [row[3], row[4], row[5], row[6],     # rms, peak_x/y/z
              row[10], row[11], row[12],            # std_x/y/z
              row[13], row[14], row[15],            # kurtosis_x/y/z
              row[16], row[17]]                     # dominant_freq, energy

    X = np.array(values).reshape(1, -1)
    X_scaled = scaler.transform(X)

    prediction = model.predict(X_scaled)[0]     # 1 = normal, -1 = anomaly
    score = model.decision_function(X_scaled)[0]  # lower = more anomalous

    # Health score: normalize to 0-100 (100 = perfectly healthy)
    health_score = max(0, min(100, (score + 0.5) * 100))

    anomaly_flag = 1 if prediction == -1 else 0

    # Save prediction
    c.execute('''
        INSERT INTO predictions (timestamp, health_score, anomaly_flag, anomaly_score, model_version)
        VALUES (?, ?, ?, ?, ?)
    ''', (datetime.now(timezone.utc).isoformat(), health_score, anomaly_flag, score, "isolation_forest_v1"))

    conn.commit()
    conn.close()

    status = "🔴 ANOMALY" if anomaly_flag else "🟢 NORMAL"
    print(f"[{datetime.now()}] {status} | Health: {health_score:.1f}% | Score: {score:.4f}")

    # Alert on anomaly
    if anomaly_flag:
        trigger_alert(health_score, score)

def trigger_alert(health_score, score):
    """Send alert — customize this (email, Telegram, webhook, etc.)"""
    print(f"⚠️  ALERT: Anomaly detected! Health={health_score:.1f}%, Score={score:.4f}")
    # TODO: Add your notification method here
    # - Telegram bot
    # - Email via SMTP
    # - n8n webhook
    # - Pushover notification

if __name__ == "__main__":
    print("Starting predictor (runs every 10 seconds)...")
    while True:
        predict_latest()
        time.sleep(10)
```

### Step 8.3 — Run as systemd Service

Create `/etc/systemd/system/sensor-predictor.service`:

```ini
[Unit]
Description=Predictive Maintenance Model
After=sensor-collector.service

[Service]
Type=simple
User=saad
WorkingDirectory=/home/saad/predictive-maintenance
ExecStart=/home/saad/predictive-maintenance/venv/bin/python predictor.py
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
```

---

## Phase 9: Dashboard & Monitoring (Week 7-8)

### Option A: Grafana Cloud (Recommended)

1. Sign up at **grafana.com** (free tier)
2. Add InfluxDB as a data source
3. Build dashboards showing:
   - Real-time RMS vibration
   - Health score over time
   - Anomaly alerts timeline
   - Frequency spectrum changes

### Option B: Simple Web Dashboard on Pi

Build a lightweight Flask/FastAPI app that reads from SQLite and shows health status.

---

## Full Architecture Summary

```
┌──────────────────────────────────────────────────────────┐
│                    RASPBERRY PI                          │
│                                                          │
│  ADXL345 ──(I2C)──→ collector.py ──→ SQLite             │
│                          │               │               │
│                     Feature Eng.    predictor.py          │
│                                    (runs model)          │
│                          │               │               │
│                     influx_sync.py  predictions           │
│                          │          + alerts              │
└──────────┬───────────────┴───────────────────────────────┘
           │ (every 5 min)
           ▼
┌──────────────────────┐     ┌──────────────────────┐
│   InfluxDB Cloud     │────→│   Grafana Dashboard  │
│  (long-term storage) │     │  (visualization)     │
└──────────┬───────────┘     └──────────────────────┘
           │
           ▼ (export CSV)
┌──────────────────────┐
│  Laptop (RTX 4060)   │
│  (model training)    │
│  - Isolation Forest  │
│  - LSTM Autoencoder  │
│  - XGBoost           │
└──────────┬───────────┘
           │ (SCP trained model)
           ▼
      Back to Pi
```

---

## Timeline Summary

| Week | Phase | What You Do |
|---|---|---|
| 1 | 0-2 | Setup Pi, wire sensor, verify, setup SQLite |
| 1-2 | 3-4 | Setup InfluxDB, write collector + sync scripts |
| 2 | 5 | Automate with systemd + cron |
| 2-4 | 6 | **Collect baseline data** (most important!) |
| 4-6 | 7 | Train ML models on your laptop (RTX 4060) |
| 6-7 | 8 | Deploy model to Pi, real-time predictions |
| 7-8 | 9 | Build Grafana dashboard, alerting |

---

## Key Reminders

1. **Don't skip Phase 6** — data collection is 80% of this project's success
2. **Start with Isolation Forest** — it works without failure labels
3. **Train on your laptop (RTX 4060), NEVER on the Pi**
4. **Use TFLite or joblib** to deploy lightweight models back to Pi
5. **The ADXL345 is a 10-bit accelerometer** — for industrial-grade monitoring, you may eventually want to upgrade to ADXL1002 or ICP vibration sensors
6. **USB drive tip** — use a quality USB 3.0 drive; cheap ones have slow random write speeds that can bottleneck SQLite
