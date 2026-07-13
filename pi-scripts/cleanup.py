import sqlite3
from datetime import datetime, timedelta

DB_PATH = "/home/maintlab2/pfe/sensor_data.db"


def cleanup():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()

    # Delete synced raw readings older than 7 days
    cutoff_raw = (datetime.now() - timedelta(days=7)).isoformat()
    c.execute("DELETE FROM raw_readings WHERE synced = 1 AND timestamp < ?", (cutoff_raw,))
    raw_deleted = c.rowcount

    # Delete synced feature windows older than 30 days
    cutoff_features = (datetime.now() - timedelta(days=30)).isoformat()
    c.execute("DELETE FROM feature_windows WHERE synced = 1 AND window_start < ?", (cutoff_features,))
    features_deleted = c.rowcount

    conn.commit()
    conn.close()

    print(f"[{datetime.now().isoformat()}] Cleanup: {raw_deleted} raw readings, {features_deleted} feature windows deleted.")


if __name__ == "__main__":
    cleanup()
