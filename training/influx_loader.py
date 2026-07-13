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

import pandas as pd
from dotenv import load_dotenv
from influxdb_client import InfluxDBClient, Point, WritePrecision
from influxdb_client.client.write_api import SYNCHRONOUS

sys.path.insert(0, os.path.dirname(__file__))
from predictor import VibrationPredictor, FEATURES
from reliability_analysis import load_failure_data, fit_weibull, compute_reliability_metrics

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
BATCH_SIZE = 500
WINDOW_INTERVAL = timedelta(seconds=5)  # 5s between feature windows


def load_vibration_data():
    """Load synthetic features CSV."""
    path = os.path.join(DATA_DIR, "synthetic_features.csv")
    return pd.read_csv(path)


def write_vibration_features(write_api, bucket, df, predictor):
    """
    Write vibration feature windows + ML predictions to InfluxDB.
    Simulates timestamps: 5250 points x 5s = ~7.3 hours of data.
    """
    start_time = datetime.now(timezone.utc) - timedelta(hours=8)
    total = len(df)
    points = []

    print(f"  Processing {total} vibration samples...")

    for i, row in df.iterrows():
        timestamp = start_time + (i * WINDOW_INTERVAL)

        features = {f: row[f] for f in FEATURES}
        prediction = predictor.predict(features)

        point = (
            Point("vibration_features")
            .tag("sensor_id", "adxl345_01")
            .time(timestamp, WritePrecision.S)
        )
        for f in FEATURES:
            point = point.field(f, float(row[f]))

        point = point.field("health_score", float(prediction["health_score"]))
        point = point.field("anomaly_flag", int(prediction["anomaly_flag"]))
        point = point.field("anomaly_score", float(prediction["anomaly_score"]))
        point = point.field("label", int(row["label"]))

        points.append(point)

        if len(points) >= BATCH_SIZE:
            write_api.write(bucket=bucket, record=points)
            points = []
            pct = (i + 1) / total * 100
            print(f"    {i + 1}/{total} ({pct:.0f}%)")

    if points:
        write_api.write(bucket=bucket, record=points)
    print(f"  Done: {total} vibration points written.")


def write_reliability_metrics(write_api, bucket):
    """Write Weibull reliability metrics as a single InfluxDB point."""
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
    write_api.write(bucket=bucket, record=[point])
    print(f"  Reliability metrics written: MTBF={metrics['mtbf']}h, "
          f"Availability={metrics['availability_pct']}%")


def get_influx_config():
    """Load InfluxDB credentials from .env file."""
    load_dotenv(os.path.join(os.path.dirname(__file__), ".env"))
    return {
        "url": os.environ["INFLUX_URL"],
        "token": os.environ["INFLUX_TOKEN"],
        "org": os.environ["INFLUX_ORG"],
        "bucket": os.environ["INFLUX_BUCKET"],
    }


def main():
    print("=" * 60)
    print("  InfluxDB Loader — Predictive Maintenance PFE")
    print("=" * 60)

    cfg = get_influx_config()

    print(f"\nConnecting to {cfg['url']}...")
    client = InfluxDBClient(url=cfg["url"], token=cfg["token"], org=cfg["org"])
    try:
        health = client.health()
        if health.status == "pass":
            print(f"  Connected! Status: {health.status}")
        elif "name" in str(health.message).lower() and "none" in str(health.message).lower():
            # Known influxdb-client bug: health check fails on missing 'name' field
            # but the server is actually reachable — safe to proceed
            print(f"  Connected (health check has known validation bug, ignoring)")
        else:
            print(f"  ERROR: InfluxDB health check failed: {health.message}")
            return
    except Exception as e:
        print(f"  Warning: health check raised {type(e).__name__}, proceeding...")

    write_api = client.write_api(write_options=SYNCHRONOUS)

    print("\nLoading ML model...")
    predictor = VibrationPredictor()
    print("  Isolation Forest loaded.")

    print("\n[1/2] Writing vibration features + predictions...")
    df = load_vibration_data()
    write_vibration_features(write_api, cfg["bucket"], df, predictor)

    print("\n[2/2] Writing reliability metrics...")
    write_reliability_metrics(write_api, cfg["bucket"])

    client.close()
    print("\n" + "=" * 60)
    print("  All data loaded successfully!")
    print(f"  Bucket: {cfg['bucket']}")
    print(f"  Measurements: vibration_features, reliability_metrics")
    print("=" * 60)


if __name__ == "__main__":
    main()
