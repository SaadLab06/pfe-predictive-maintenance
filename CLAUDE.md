# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

ADXL345 Predictive Maintenance system — an IoT pipeline that collects vibration data from an ADXL345 accelerometer on a Raspberry Pi 4, stores it locally in SQLite, syncs to InfluxDB Cloud, and combines ML-based anomaly detection with reliability engineering (Weibull analysis, MTBF/MTTR) for predictive maintenance. PFE (college final project) in Industrial/Mechanical Engineering.

## Architecture

```
ADXL345 → (I2C) → collector.py → SQLite → influx_sync.py → InfluxDB Cloud → Grafana
                                    ↓
                              predictor.py → anomaly detection (Isolation Forest)
                                    ↓
                         maintenance_decision.py → reliability metrics + maintenance advice
```

- **Raspberry Pi 4** (user: `master`, hostname: `pfe.local`, IP: `192.168.137.162` via Ethernet)
- **Sensor**: ADXL345 on I2C bus 1 (address `0x53`), wired to GPIO pins 1(3.3V), 3(SDA), 5(SCL), 6(GND)
- **Training**: done on laptop with RTX 4060 (never on Pi)
- **Inference**: lightweight models (joblib) deployed back to Pi

## Pi Connection

```bash
# Set static IP on laptop Ethernet
netsh interface ip set address "Ethernet" static 192.168.137.1 255.255.255.0

# SSH into Pi
ssh master@192.168.137.162
# or (if mDNS works):
ssh master@pfe.local
```

## Project Structure (on Pi: ~/predictive-maintenance/)

| File | Purpose |
|---|---|
| `test_sensor.py` | Verify ADXL345 reads X/Y/Z at 400Hz |
| `database.py` | Initialize SQLite schema (raw_readings, feature_windows, predictions) |
| `collector.py` | Main 24/7 loop: sample at 200Hz, compute features every 5s window |
| `influx_sync.py` | Push un-synced feature_windows to InfluxDB Cloud (cron every 5min) |
| `cleanup.py` | Prune old synced data (cron weekly) |
| `predictor.py` | Load trained model, score latest window, save predictions + alert |
| `.env` | InfluxDB credentials (INFLUX_URL, INFLUX_ORG, INFLUX_BUCKET, INFLUX_TOKEN) |

## Project Structure (on laptop: training/)

| File | Purpose |
|---|---|
| `generate_synthetic_data.py` | Generate 5000 normal + 250 anomaly vibration feature samples |
| `train_isolation_forest.py` | Train Isolation Forest on synthetic data, save model + scaler |
| `predictor.py` | `VibrationPredictor` class — loads model, returns health_score + anomaly_flag |
| `generate_failure_data.py` | Simulate Weibull-distributed failure records (4 scenarios, ~390 records) |
| `reliability_analysis.py` | Weibull fitting, MTBF/MTTR, 5 publication-quality figures |
| `maintenance_decision.py` | `MaintenanceAdvisor` — combines ML anomaly score + reliability metrics |
| `demo.py` | End-to-end demo: anomaly detection → reliability → maintenance decision |
| `requirements.txt` | Python dependencies for training venv |

### Generated Data & Models

| Path | Contents |
|---|---|
| `training/data/synthetic_features.csv` | 5250 vibration feature samples (normal + anomaly) |
| `training/data/simulated_failures.csv` | ~390 Weibull failure records across 4 scenarios |
| `training/models/isolation_forest.joblib` | Trained Isolation Forest model |
| `training/models/scaler.joblib` | StandardScaler fitted on training data |
| `training/figures/` | 5 report-ready PNGs at 300 DPI (French labels) |

## Key Commands (on Pi)

```bash
# Activate venv
cd ~/pfe && source venv/bin/activate

# Verify sensor is detected on I2C
sudo i2cdetect -y 1
# Expect: 0x53 in the grid

# Test sensor reads
python test_sensor.py

# Initialize database
python database.py

# Run data collector manually
python collector.py

# Sync to InfluxDB manually
python influx_sync.py

# Run predictor manually
python predictor.py

# systemd services
sudo systemctl start sensor-collector.service
sudo systemctl status sensor-collector.service
sudo systemctl start sensor-predictor.service
```

## Key Commands (on laptop — training)

```bash
cd training
python -m venv venv && venv\Scripts\activate
pip install -r requirements.txt

# Generate data
python generate_synthetic_data.py      # → data/synthetic_features.csv
python generate_failure_data.py        # → data/simulated_failures.csv

# Train anomaly detection model
python train_isolation_forest.py       # → models/isolation_forest.joblib + scaler.joblib

# Run reliability analysis (generates 5 figures)
python reliability_analysis.py         # → figures/*.png

# Run maintenance decision tests
python maintenance_decision.py

# Full end-to-end demo
python demo.py

# Deploy model to Pi
scp models/isolation_forest.joblib master@pfe.local:~/predictive-maintenance/
scp models/scaler.joblib master@pfe.local:~/predictive-maintenance/
```

## Data Pipeline Details

- **Sampling**: 200Hz from ADXL345 via adafruit-circuitpython-adxl34x
- **Feature windows**: every 5 seconds (1000 samples), computes: RMS, peak_{x,y,z}, mean_{x,y,z}, std_{x,y,z}, kurtosis_{x,y,z}, dominant_freq (FFT), energy
- **Feature vector** (12 features): `[rms, peak_x, peak_y, peak_z, std_x, std_y, std_z, kurtosis_x, kurtosis_y, kurtosis_z, dominant_freq, energy]`
- **SQLite buffer**: `synced` column (0/1) tracks cloud upload status; offline-resilient
- **Cloud sync**: cron job every 5 min pushes un-synced rows, marks synced=1
- **Cleanup**: weekly cron deletes synced raw readings >7 days, synced features >30 days

## ML & Reliability Models

### Anomaly Detection (Isolation Forest)

- Unsupervised — trained on normal vibration data only
- Outputs: anomaly_flag (bool), health_score (0-100%)
- Health score: `(decision_function_score + 0.5) * 100`, clamped to [0, 100]

### Reliability Analysis (Weibull)

- **`reliability` Python library** for Weibull fitting (`Fit_Weibull_2P`)
- 4 simulated failure scenarios: infant_mortality (β=0.7), random_failure (β=1.0), wear_out (β=3.5), fatigue (β=2.0)
- Key metrics: MTBF, MTTR, Availability = MTBF / (MTBF + MTTR)
- Verified results: β=3.55, η=12,410h, MTBF=11,167h, Availability=99.92%
- Note: `reliability` lib uses `alpha` for scale parameter; code maps it to `eta` for textbook consistency

### Maintenance Decision Engine

- Combines ML health_score + Weibull reliability metrics
- Thresholds: CRITICAL < 30%, WARNING < 60%, WATCH < 85%
- 4 action levels: `intervention_immediate`, `planifier_maintenance`, `surveillance_renforcee`, `continuer_surveillance`
- Considers operating hours vs MTBF ratio (AGE_RATIO_WARNING = 0.7)

### Report Figures (training/figures/)

| Figure | Description |
|---|---|
| `weibull_probability_plot.png` | Minitab-style probability plot |
| `reliability_function.png` | R(t) survival curve with confidence band |
| `hazard_rate.png` | h(t) with β interpretation annotation |
| `bathtub_curve.png` | Classic 3-phase bathtub curve |
| `reliability_summary.png` | 2x2 dashboard panel |

All figures: French labels, 300 DPI, DejaVu Sans font.

## Hardware Constraints

- ADXL345 is 10-bit, ±16g range — adequate for prototype, not industrial-grade
- Pi has limited RAM (4GB) — models must be lightweight (joblib for sklearn)
- Use **USB 3.0 blue port** for boot drive; avoid cheap USB drives (slow random writes bottleneck SQLite)
- Sensor VCC must be **3.3V not 5V** — 5V damages the ADXL345

## Python Dependencies (Pi venv)

```
adafruit-circuitpython-adxl34x
influxdb-client
numpy
scipy
sqlite-utils
python-dotenv
joblib
```

## Python Dependencies (Laptop training venv)

```
scikit-learn
numpy
scipy
pandas
joblib
matplotlib
reliability
python-dotenv
```

## Phase Timeline

0. Pi setup + SSH + I2C ✅
1. Wire ADXL345 + verify
2. SQLite schema
3. InfluxDB Cloud setup
4. collector.py (core 24/7 loop)
5. systemd + cron automation
6. Baseline data collection (2-3 weeks minimum)
7. ML training on laptop ✅ (Isolation Forest trained)
8. Reliability analysis module ✅ (Weibull + maintenance decisions)
9. Model deployment to Pi
10. Grafana dashboard
