"""
End-to-end demo: Vibration Analysis + Anomaly Detection + Reliability + Maintenance Decision

Demonstrates the complete predictive maintenance pipeline:
1. Load ML model (Isolation Forest)
2. Load reliability metrics (Weibull/MTBF)
3. Run 4 scenarios from normal to critical
4. Output ML prediction + maintenance decision for each
"""

import os
import sys
import random

sys.path.insert(0, os.path.dirname(__file__))

from predictor import VibrationPredictor
from reliability_analysis import load_failure_data, compute_reliability_metrics
from maintenance_decision import MaintenanceAdvisor, format_decision


def generate_sample(scenario="normal"):
    """Generate a sample feature vector for testing."""
    rng = random.Random(42)

    scenarios = {
        "normal": {
            "rms": rng.uniform(9.5, 10.2),
            "peak_x": rng.uniform(0.5, 1.8),
            "peak_y": rng.uniform(0.4, 1.6),
            "peak_z": rng.uniform(9.2, 10.8),
            "std_x": rng.uniform(0.05, 0.3),
            "std_y": rng.uniform(0.04, 0.25),
            "std_z": rng.uniform(0.03, 0.2),
            "kurtosis_x": rng.uniform(2.5, 3.5),
            "kurtosis_y": rng.uniform(2.5, 3.5),
            "kurtosis_z": rng.uniform(2.5, 3.5),
            "dominant_freq": rng.uniform(45, 55),
            "energy": rng.uniform(9200, 10000),
        },
        "bearing_fault": {
            "rms": rng.uniform(10.5, 12.0),
            "peak_x": rng.uniform(5.0, 8.0),
            "peak_y": rng.uniform(4.5, 7.0),
            "peak_z": rng.uniform(11.0, 13.0),
            "std_x": rng.uniform(0.5, 1.0),
            "std_y": rng.uniform(0.4, 0.8),
            "std_z": rng.uniform(0.3, 0.6),
            "kurtosis_x": rng.uniform(7.0, 10.0),
            "kurtosis_y": rng.uniform(6.0, 9.0),
            "kurtosis_z": rng.uniform(4.5, 6.0),
            "dominant_freq": rng.uniform(80, 95),
            "energy": rng.uniform(13000, 16000),
        },
        "imbalance": {
            "rms": rng.uniform(12.0, 14.5),
            "peak_x": rng.uniform(3.5, 5.5),
            "peak_y": rng.uniform(3.0, 5.0),
            "peak_z": rng.uniform(12.0, 14.5),
            "std_x": rng.uniform(0.7, 1.3),
            "std_y": rng.uniform(0.6, 1.1),
            "std_z": rng.uniform(0.4, 0.8),
            "kurtosis_x": rng.uniform(4.0, 5.0),
            "kurtosis_y": rng.uniform(3.5, 4.5),
            "kurtosis_z": rng.uniform(3.2, 4.0),
            "dominant_freq": rng.uniform(22, 28),
            "energy": rng.uniform(14500, 18000),
        },
        "critical": {
            "rms": rng.uniform(15.0, 18.0),
            "peak_x": rng.uniform(8.0, 12.0),
            "peak_y": rng.uniform(7.0, 10.0),
            "peak_z": rng.uniform(15.0, 18.0),
            "std_x": rng.uniform(1.5, 2.5),
            "std_y": rng.uniform(1.2, 2.0),
            "std_z": rng.uniform(0.9, 1.5),
            "kurtosis_x": rng.uniform(8.0, 12.0),
            "kurtosis_y": rng.uniform(7.0, 10.0),
            "kurtosis_z": rng.uniform(5.5, 8.0),
            "dominant_freq": rng.uniform(15, 90),
            "energy": rng.uniform(20000, 30000),
        },
    }

    sample = scenarios[scenario]
    return {k: round(v, 4) for k, v in sample.items()}


def main():
    print("=" * 70)
    print("  Systeme de Maintenance Predictive — Demo Complete")
    print("  Isolation Forest + Analyse de Fiabilite Weibull")
    print("=" * 70)

    # Step 1: Load ML model
    print("\n[1/3] Chargement du modele de detection d'anomalies...")
    try:
        predictor = VibrationPredictor()
        print("      Isolation Forest charge.")
    except FileNotFoundError as e:
        print(f"      ERREUR: {e}")
        print("      Executez: python generate_synthetic_data.py && python train_isolation_forest.py")
        return

    # Step 2: Load reliability advisor
    print("[2/3] Chargement des metriques de fiabilite...")
    try:
        advisor = MaintenanceAdvisor(reliability_scenario="wear_out")
        print(f"      MTBF = {advisor.mtbf:.0f} heures | Weibull beta = {advisor.weibull_beta:.2f}")
    except FileNotFoundError:
        print("      ERREUR: Donnees de defaillance non trouvees.")
        print("      Executez: python generate_failure_data.py")
        return

    # Step 3: Show reliability metrics
    print("[3/3] Metriques de fiabilite:")
    df_failures = load_failure_data(scenario="wear_out")
    metrics = compute_reliability_metrics(df_failures)
    print(f"      MTBF = {metrics['mtbf']:.1f} heures")
    print(f"      MTTR = {metrics['mttr']:.1f} heures")
    print(f"      Disponibilite = {metrics['availability_pct']:.2f}%")

    # Run scenarios with increasing equipment age
    scenarios = [
        ("normal",        2000,  1500),
        ("bearing_fault", 8000,  7500),
        ("imbalance",     12000, 11000),
        ("critical",      15000, 14500),
    ]

    print(f"\n{'=' * 70}")
    print(f"  Simulation de 4 scenarios de degradation")
    print(f"{'=' * 70}")

    for scenario_name, op_hours, maint_hours in scenarios:
        print(f"\n{'-' * 70}")
        print(f"  Scenario: {scenario_name.upper().replace('_', ' ')}")
        print(f"  Heures de fonctionnement: {op_hours}h | Depuis derniere maintenance: {maint_hours}h")
        print(f"{'-' * 70}")

        sample = generate_sample(scenario_name)

        # ML prediction
        prediction = predictor.predict(sample)
        status = "ANOMALIE" if prediction["anomaly_flag"] else "NORMAL"
        print(f"\n  Detection ML: {status}")
        print(f"  Score de sante: {prediction['health_score']}%")
        print(f"  Score d'anomalie: {prediction['anomaly_score']}")

        # Maintenance decision
        decision = advisor.decide(
            health_score=prediction["health_score"],
            anomaly_flag=prediction["anomaly_flag"],
            operating_hours=op_hours,
            hours_since_last_maintenance=maint_hours,
        )
        print(f"\n{format_decision(decision)}")

    print(f"\n{'=' * 70}")
    print("  Demo terminee.")
    print("  Pour generer les graphiques: python reliability_analysis.py")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
