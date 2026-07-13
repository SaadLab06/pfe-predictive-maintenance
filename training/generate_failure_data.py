"""
Generate simulated failure time data for reliability analysis.

Produces failure and repair times following Weibull distributions
with realistic parameters for rotating machinery components.
Four scenarios cover the three phases of the bathtub curve.
"""

import numpy as np
import pandas as pd
import os

SEED = 42
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "data")

# Weibull scenarios with realistic industrial parameters
SCENARIOS = {
    "infant_mortality": {
        "beta": 0.7,           # shape < 1: decreasing failure rate
        "eta": 5000,           # scale (characteristic life in hours)
        "n_failures": 60,
        "failure_mode": "defaut_fabrication",
        "repair_mean_hours": 4.0,
    },
    "random_failure": {
        "beta": 1.0,           # shape = 1: constant failure rate (exponential)
        "eta": 8000,
        "n_failures": 80,
        "failure_mode": "defaillance_aleatoire",
        "repair_mean_hours": 6.0,
    },
    "wear_out": {
        "beta": 3.5,           # shape > 1: increasing failure rate (wear-out)
        "eta": 12000,          # typical bearing life ~12000 hours
        "n_failures": 150,
        "failure_mode": "usure_roulement",
        "repair_mean_hours": 8.0,
    },
    "fatigue": {
        "beta": 2.0,           # moderate increasing failure rate
        "eta": 15000,
        "n_failures": 100,
        "failure_mode": "fatigue_mecanique",
        "repair_mean_hours": 10.0,
    },
}


def generate_scenario(name, params, rng):
    """Generate failure data for a single Weibull scenario."""
    n = params["n_failures"]

    # Weibull-distributed failure times: rng.weibull(beta) * eta
    failure_times = rng.weibull(params["beta"], n) * params["eta"]

    # Repair times: lognormal (always positive, right-skewed — realistic)
    repair_times = rng.lognormal(
        mean=np.log(params["repair_mean_hours"]),
        sigma=0.4,
        size=n,
    )
    repair_times = np.clip(repair_times, 0.5, None)  # minimum 30 minutes

    return pd.DataFrame({
        "equipment_id": [f"EQ_{name[:3].upper()}_{i+1:03d}" for i in range(n)],
        "failure_time_hours": np.round(failure_times, 2),
        "repair_time_hours": np.round(repair_times, 2),
        "failure_mode": params["failure_mode"],
        "scenario": name,
        "weibull_beta": params["beta"],
        "weibull_eta": params["eta"],
    })


def main():
    rng = np.random.default_rng(SEED)

    print("Generating simulated failure data...")
    frames = []
    for name, params in SCENARIOS.items():
        df = generate_scenario(name, params, rng)
        frames.append(df)
        print(f"  {name}: {len(df)} failures (beta={params['beta']}, eta={params['eta']}h)")

    result = pd.concat(frames, ignore_index=True)
    result = result.sample(frac=1, random_state=SEED).reset_index(drop=True)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    output_path = os.path.join(OUTPUT_DIR, "simulated_failures.csv")
    result.to_csv(output_path, index=False)

    print(f"\nSaved {len(result)} failure records to {output_path}")
    print(f"\nSummary by scenario:")
    summary = result.groupby("scenario")["failure_time_hours"].agg(["count", "mean", "std", "min", "max"])
    print(summary.round(1).to_string())


if __name__ == "__main__":
    main()
