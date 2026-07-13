import sqlite3

DB_PATH = "/home/maintlab2/pfe/sensor_data.db"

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
