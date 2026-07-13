"""
Maintenance decision module combining ML anomaly detection
with reliability-based maintenance scheduling.

Translates health scores and reliability metrics into
actionable maintenance recommendations.
"""

import os
import sys

# Ensure imports work when running from training/ directory
sys.path.insert(0, os.path.dirname(__file__))

from reliability_analysis import load_failure_data, fit_weibull, compute_reliability_metrics

# Decision thresholds
HEALTH_CRITICAL = 30.0
HEALTH_WARNING = 60.0
HEALTH_WATCH = 85.0
AGE_RATIO_WARNING = 0.7


class MaintenanceAdvisor:
    """
    Combines real-time anomaly detection with reliability metrics
    to produce maintenance recommendations.
    """

    def __init__(self, reliability_scenario="wear_out"):
        df = load_failure_data(scenario=reliability_scenario)
        self.metrics = compute_reliability_metrics(df)
        weibull_result = fit_weibull(df["failure_time_hours"].values)
        self.weibull_beta = weibull_result["beta"]
        self.weibull_eta = weibull_result["eta"]
        self.mtbf = self.metrics["mtbf"]

    def decide(self, health_score, anomaly_flag, operating_hours=0.0,
               hours_since_last_maintenance=0.0):
        """
        Produce a maintenance recommendation.

        Args:
            health_score: 0-100 from VibrationPredictor
            anomaly_flag: 0 or 1
            operating_hours: total operating hours
            hours_since_last_maintenance: hours since last preventive maintenance

        Returns:
            dict with action, urgency, reasoning, etc.
        """
        reasons = []
        urgency = "normal"

        # Rule 1: Health score thresholds
        if health_score < HEALTH_CRITICAL:
            action = "intervention_immediate"
            urgency = "critique"
            reasons.append(f"Score de sante critique: {health_score:.1f}% (seuil: {HEALTH_CRITICAL}%)")
        elif health_score < HEALTH_WARNING:
            action = "planifier_maintenance"
            urgency = "urgent"
            reasons.append(f"Score de sante bas: {health_score:.1f}% (seuil: {HEALTH_WARNING}%)")
        elif health_score < HEALTH_WATCH:
            action = "surveillance_renforcee"
            urgency = "attention"
            reasons.append(f"Score de sante en baisse: {health_score:.1f}% (seuil: {HEALTH_WATCH}%)")
        else:
            action = "continuer_surveillance"
            reasons.append(f"Score de sante normal: {health_score:.1f}%")

        # Rule 2: Anomaly flag
        if anomaly_flag == 1:
            if urgency == "normal":
                urgency = "attention"
                action = "surveillance_renforcee"
            reasons.append("Anomalie detectee par Isolation Forest")

        # Rule 3: Age vs MTBF
        if hours_since_last_maintenance > 0 and self.mtbf > 0:
            age_ratio = hours_since_last_maintenance / self.mtbf
            if age_ratio > 1.0:
                if urgency in ("normal", "attention"):
                    urgency = "urgent"
                    action = "planifier_maintenance"
                reasons.append(
                    f"Duree depuis derniere maintenance ({hours_since_last_maintenance:.0f}h) "
                    f"depasse le MTBF ({self.mtbf:.0f}h) — ratio: {age_ratio:.2f}"
                )
            elif age_ratio > AGE_RATIO_WARNING:
                if urgency == "normal":
                    urgency = "attention"
                reasons.append(
                    f"Approche du MTBF: {hours_since_last_maintenance:.0f}h / {self.mtbf:.0f}h "
                    f"= {age_ratio:.1%}"
                )

        # Rule 4: Weibull shape interpretation
        if self.weibull_beta > 1:
            reasons.append(
                f"Mode d'usure confirme (beta={self.weibull_beta:.2f} > 1): "
                f"maintenance preventive recommandee"
            )

        action_labels = {
            "intervention_immediate": "INTERVENTION IMMEDIATE",
            "planifier_maintenance": "Planifier une maintenance preventive",
            "surveillance_renforcee": "Renforcer la surveillance",
            "continuer_surveillance": "Continuer la surveillance normale",
        }

        return {
            "action": action,
            "action_label": action_labels.get(action, action),
            "urgency": urgency,
            "health_score": health_score,
            "anomaly_flag": anomaly_flag,
            "mtbf": self.mtbf,
            "operating_hours": operating_hours,
            "hours_since_last_maintenance": hours_since_last_maintenance,
            "reasoning": reasons,
        }


def format_decision(decision):
    """Format a decision dict into a readable text block."""
    lines = [
        f"{'=' * 50}",
        f"  DECISION DE MAINTENANCE",
        f"{'=' * 50}",
        f"  Action: {decision['action_label']}",
        f"  Urgence: {decision['urgency'].upper()}",
        f"  Score de sante: {decision['health_score']:.1f}%",
        f"  Anomalie: {'OUI' if decision['anomaly_flag'] else 'NON'}",
        f"  MTBF reference: {decision['mtbf']:.0f} heures",
        f"",
        f"  Justification:",
    ]
    for r in decision["reasoning"]:
        lines.append(f"    - {r}")
    lines.append(f"{'=' * 50}")
    return "\n".join(lines)


if __name__ == "__main__":
    print("Testing maintenance decision module...\n")

    advisor = MaintenanceAdvisor(reliability_scenario="wear_out")

    test_cases = [
        {"health_score": 92.0, "anomaly_flag": 0, "operating_hours": 1000,
         "hours_since_last_maintenance": 2000},
        {"health_score": 68.0, "anomaly_flag": 0, "operating_hours": 5000,
         "hours_since_last_maintenance": 8000},
        {"health_score": 45.0, "anomaly_flag": 1, "operating_hours": 10000,
         "hours_since_last_maintenance": 11000},
        {"health_score": 18.0, "anomaly_flag": 1, "operating_hours": 15000,
         "hours_since_last_maintenance": 14000},
    ]

    for i, tc in enumerate(test_cases, 1):
        print(f"\n--- Test {i} ---")
        decision = advisor.decide(**tc)
        print(format_decision(decision))
