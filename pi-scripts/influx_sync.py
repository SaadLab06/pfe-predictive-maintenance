import sqlite3
import os
from datetime import datetime
from influxdb_client import InfluxDBClient, Point, WritePrecision
from influxdb_client.client.write_api import SYNCHRONOUS
from dotenv import load_dotenv

load_dotenv()

DB_PATH = "/home/maintlab2/pfe/sensor_data.db"

INFLUX_URL = os.getenv("INFLUX_URL")
INFLUX_TOKEN = os.getenv("INFLUX_TOKEN")
INFLUX_ORG = os.getenv("INFLUX_ORG")
INFLUX_BUCKET = os.getenv("INFLUX_BUCKET")


def sync_features():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    c = conn.cursor()

    rows = c.execute(
        "SELECT * FROM feature_windows WHERE synced = 0 ORDER BY id"
    ).fetchall()

    if not rows:
        print("No unsynced feature windows.")
        conn.close()
        return

    print(f"Syncing {len(rows)} feature windows to InfluxDB...")

    client = InfluxDBClient(url=INFLUX_URL, token=INFLUX_TOKEN, org=INFLUX_ORG)
    write_api = client.write_api(write_options=SYNCHRONOUS)

    synced_ids = []
    for row in rows:
        ts = datetime.fromisoformat(row["window_start"])
        point = (
            Point("vibration_features")
            .time(ts, WritePrecision.S)
            .field("rms", row["rms"])
            .field("peak_x", row["peak_x"])
            .field("peak_y", row["peak_y"])
            .field("peak_z", row["peak_z"])
            .field("mean_x", row["mean_x"])
            .field("mean_y", row["mean_y"])
            .field("mean_z", row["mean_z"])
            .field("std_x", row["std_x"])
            .field("std_y", row["std_y"])
            .field("std_z", row["std_z"])
            .field("kurtosis_x", row["kurtosis_x"])
            .field("kurtosis_y", row["kurtosis_y"])
            .field("kurtosis_z", row["kurtosis_z"])
            .field("dominant_freq", row["dominant_freq"])
            .field("energy", row["energy"])
            .field("sample_count", row["sample_count"])
        )
        try:
            write_api.write(bucket=INFLUX_BUCKET, record=point)
            synced_ids.append(row["id"])
        except Exception as e:
            print(f"Error syncing row {row['id']}: {e}")
            break

    if synced_ids:
        placeholders = ",".join("?" * len(synced_ids))
        c.execute(
            f"UPDATE feature_windows SET synced = 1 WHERE id IN ({placeholders})",
            synced_ids,
        )
        conn.commit()
        print(f"Synced {len(synced_ids)} rows. Marked as synced.")

    client.close()
    conn.close()


if __name__ == "__main__":
    sync_features()
