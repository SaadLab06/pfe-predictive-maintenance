# Grafana Dashboard Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build a Grafana Cloud dashboard with InfluxDB Cloud backend that visualizes vibration monitoring, anomaly detection, and reliability metrics for PFE defense.

**Architecture:** A one-time loader script reads synthetic CSVs, runs the Isolation Forest predictor on each row, computes reliability metrics, and writes everything to InfluxDB Cloud as time-series. A pre-built Grafana dashboard JSON imports directly and queries both measurements.

**Tech Stack:** Python (influxdb-client), InfluxDB Cloud (free tier, Flux queries), Grafana Cloud (free tier)

---

### Task 1: Create `training/influx_loader.py`

**Files:**
- Create: `training/influx_loader.py`
- Read: `training/data/synthetic_features.csv` (5250 rows, 12 features + label)
- Read: `training/data/simulated_failures.csv` (390 rows, failure/repair times)
- Use: `training/predictor.py` (VibrationPredictor class)
- Use: `training/reliability_analysis.py` (fit_weibull, compute_reliability_metrics)

**Step 1: Write `influx_loader.py`**

```python
"""
One-time loader: push synthetic vibration data + reliability metrics to InfluxDB Cloud.

Reads CSV files, runs the Isolation Forest predictor on each vibration sample,
computes reliability metrics, and writes everything to InfluxDB as time-series.

Usage:
    1. Copy .env.example to .env and fill in your InfluxDB credentials
    2. python influx_loader.py
"""

import os
import sys
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from influxdb_client import InfluxDBClient, Point, WritePrecision
from influxdb_client.client.write_api import SYNCHRONOUS

sys.path.insert(0, os.path.dirname(__file__))
from predictor import VibrationPredictor, FEATURES
from reliability_analysis import load_failure_data, fit_weibull, compute_reliability_metrics

load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))

INFLUX_URL = os.environ["INFLUX_URL"]
INFLUX_TOKEN = os.environ["INFLUX_TOKEN"]
INFLUX_ORG = os.environ["INFLUX_ORG"]
INFLUX_BUCKET = os.environ["INFLUX_BUCKET"]

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
BATCH_SIZE = 500
WINDOW_INTERVAL = timedelta(seconds=5)  # 5s between feature windows


def load_vibration_data():
    """Load synthetic features CSV."""
    path = os.path.join(DATA_DIR, "synthetic_features.csv")
    return pd.read_csv(path)


def write_vibration_features(write_api, df, predictor):
    """
    Write vibration feature windows + ML predictions to InfluxDB.
    Simulates timestamps: 5250 points x 5s = ~7.3 hours of data.
    """
    # Start time: 7 hours ago from now (so data shows as "recent" in Grafana)
    start_time = datetime.now(timezone.utc) - timedelta(hours=8)
    total = len(df)
    points = []

    print(f"  Processing {total} vibration samples...")

    for i, row in df.iterrows():
        timestamp = start_time + (i * WINDOW_INTERVAL)

        # Run ML prediction
        features = {f: row[f] for f in FEATURES}
        prediction = predictor.predict(features)

        point = (
            Point("vibration_features")
            .tag("sensor_id", "adxl345_01")
            .time(timestamp, WritePrecision.S)
        )
        # Add all 12 vibration features
        for f in FEATURES:
            point = point.field(f, float(row[f]))

        # Add ML outputs
        point = point.field("health_score", float(prediction["health_score"]))
        point = point.field("anomaly_flag", int(prediction["anomaly_flag"]))
        point = point.field("anomaly_score", float(prediction["anomaly_score"]))
        point = point.field("label", int(row["label"]))

        points.append(point)

        # Batch write
        if len(points) >= BATCH_SIZE:
            write_api.write(bucket=INFLUX_BUCKET, record=points)
            points = []
            pct = (i + 1) / total * 100
            print(f"    {i + 1}/{total} ({pct:.0f}%)")

    # Write remaining
    if points:
        write_api.write(bucket=INFLUX_BUCKET, record=points)
    print(f"  Done: {total} vibration points written.")


def write_reliability_metrics(write_api):
    """
    Write reliability metrics (Weibull, MTBF, MTTR, Availability) to InfluxDB.
    Written as a single point with current timestamp.
    """
    df = load_failure_data(scenario="wear_out")
    weibull = fit_weibull(df["failure_time_hours"].values)
    metrics = compute_reliability_metrics(df)

    point = (
        Point("reliability_metrics")
        .tag("scenario", "wear_out")
        .field("weibull_beta", round(weibull["beta"], 3))
        .field("weibull_eta", round(weibull["eta"], 1))
        .field("mtbf", float(metrics["mtbf"]))
        .field("mttr", float(metrics["mttr"]))
        .field("availability", float(metrics["availability_pct"]))
        .field("failure_rate", float(metrics["failure_rate"]))
        .time(datetime.now(timezone.utc), WritePrecision.S)
    )
    write_api.write(bucket=INFLUX_BUCKET, record=[point])
    print(f"  Reliability metrics written: MTBF={metrics['mtbf']}h, "
          f"Availability={metrics['availability_pct']}%")


def main():
    print("=" * 60)
    print("  InfluxDB Loader — Predictive Maintenance PFE")
    print("=" * 60)

    # Verify connection
    print(f"\nConnecting to {INFLUX_URL}...")
    client = InfluxDBClient(url=INFLUX_URL, token=INFLUX_TOKEN, org=INFLUX_ORG)
    health = client.health()
    if health.status != "pass":
        print(f"  ERROR: InfluxDB health check failed: {health.message}")
        return
    print(f"  Connected! Status: {health.status}")

    write_api = client.write_api(write_options=SYNCHRONOUS)

    # Load predictor
    print("\nLoading ML model...")
    predictor = VibrationPredictor()
    print("  Isolation Forest loaded.")

    # Write vibration data
    print("\n[1/2] Writing vibration features + predictions...")
    df = load_vibration_data()
    write_vibration_features(write_api, df, predictor)

    # Write reliability metrics
    print("\n[2/2] Writing reliability metrics...")
    write_reliability_metrics(write_api)

    client.close()
    print("\n" + "=" * 60)
    print("  All data loaded successfully!")
    print(f"  Bucket: {INFLUX_BUCKET}")
    print(f"  Measurements: vibration_features, reliability_metrics")
    print("=" * 60)


if __name__ == "__main__":
    main()
```

**Step 2: Create `.env.example`**

Create `training/.env.example`:
```
INFLUX_URL=https://us-east-1-1.aws.cloud2.influxdata.com
INFLUX_ORG=your-org-name
INFLUX_BUCKET=sensor_data
INFLUX_TOKEN=your-token-here
```

**Step 3: Run loader (after user sets up InfluxDB)**

Run: `cd training && python influx_loader.py`
Expected: "All data loaded successfully!" with 5250 vibration points + 1 reliability metrics point.

---

### Task 2: Create `training/grafana_dashboard.json`

**Files:**
- Create: `training/grafana_dashboard.json`

**Step 1: Write the dashboard JSON**

This is a complete Grafana dashboard with 10 panels across 4 rows. Key details:
- Datasource uses variable `${DS_INFLUXDB}` so user just selects their InfluxDB connection
- All Flux queries reference bucket `v.bucket` (Grafana variable) with fallback
- Time range: last 12 hours (covers the simulated data window)
- Panels use French labels matching the rest of the project
- Color thresholds: health gauge green >85, yellow >60, red <30

The JSON is ~400 lines — it will be written as a complete file.

**Panels:**
1. **Health Score Gauge** — `last()` of health_score, gauge 0-100, green/yellow/red thresholds
2. **Anomalies Detected** — `count()` where anomaly_flag == 1, stat panel
3. **Maintenance Status** — text panel showing latest health interpretation
4. **RMS & Energy** — dual-axis time series (rms left, energy right)
5. **Peak Acceleration X/Y/Z** — 3-line time series
6. **Dominant Frequency** — time series with 50Hz reference line
7. **Kurtosis X/Y/Z** — 3-line time series with kurtosis=3 reference
8. **MTBF stat** — from reliability_metrics measurement
9. **MTTR stat** — from reliability_metrics measurement
10. **Availability stat** — percentage, green threshold

Each panel uses a Flux query like:
```flux
from(bucket: v.bucket)
  |> range(start: v.timeRangeStart, stop: v.timeRangeStop)
  |> filter(fn: (r) => r._measurement == "vibration_features")
  |> filter(fn: (r) => r._field == "health_score")
  |> aggregateWindow(every: v.windowPeriod, fn: mean, createEmpty: false)
```

---

### Task 3: Create `training/setup_guide.md`

**Files:**
- Create: `training/setup_guide.md`

**Step 1: Write the setup guide**

A step-by-step guide with screenshots descriptions covering:
1. Create InfluxDB Cloud account (free tier, pick region)
2. Create bucket "sensor_data"
3. Generate API token (all-access for simplicity)
4. Fill in `.env` from `.env.example`
5. Run `python influx_loader.py`
6. Create Grafana Cloud account (free tier)
7. Add InfluxDB datasource (Flux query language, paste URL + token)
8. Import dashboard: Dashboards → Import → upload JSON
9. Select datasource variable → done

---

### Task 4: Verify end-to-end

**Step 1: Install influxdb-client if missing**

Run: `cd training && pip install influxdb-client`

**Step 2: Dry-run test (no InfluxDB needed)**

Verify the loader script at least parses data and runs predictions correctly without crashing (it will fail at the InfluxDB connection step, which is expected).

---

## Execution Order

1. Task 1 → `influx_loader.py` (core data pipeline)
2. Task 2 → `grafana_dashboard.json` (dashboard definition)
3. Task 3 → `setup_guide.md` (user instructions)
4. Task 4 → verify everything parses correctly
