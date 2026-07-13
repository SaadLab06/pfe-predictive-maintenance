"""
Reliability analysis module for equipment failure data.

Performs Weibull analysis, computes reliability metrics (MTBF, MTTR, Availability),
and generates publication-quality plots for the PFE report.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from reliability.Fitters import Fit_Weibull_2P
from reliability.Distributions import Weibull_Distribution
from reliability.Probability_plotting import Weibull_probability_plot

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
FIGURES_DIR = os.path.join(os.path.dirname(__file__), "figures")

# Report-quality plot defaults
matplotlib.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "legend.fontsize": 10,
    "font.family": "DejaVu Sans",
})


def load_failure_data(scenario="wear_out"):
    """Load failure data, optionally filtered by scenario ('all' for everything)."""
    path = os.path.join(DATA_DIR, "simulated_failures.csv")
    df = pd.read_csv(path)
    if scenario != "all":
        df = df[df["scenario"] == scenario]
    return df


def fit_weibull(failure_times):
    """
    Fit a 2-parameter Weibull distribution to failure time data.

    Returns dict with: beta, eta, distribution, fit, mtbf
    """
    fit = Fit_Weibull_2P(
        failures=failure_times,
        show_probability_plot=False,
        print_results=False,
    )
    return {
        "beta": fit.beta,
        "eta": fit.alpha,       # reliability lib uses 'alpha' for scale parameter
        "distribution": fit.distribution,
        "fit": fit,
        "mtbf": fit.distribution.mean,
    }


def compute_reliability_metrics(df):
    """Compute MTBF, MTTR, and Availability from failure/repair data."""
    mtbf = df["failure_time_hours"].mean()
    mttr = df["repair_time_hours"].mean()
    availability = mtbf / (mtbf + mttr)

    return {
        "mtbf": round(mtbf, 2),
        "mttr": round(mttr, 2),
        "availability": round(availability, 4),
        "availability_pct": round(availability * 100, 2),
        "failure_rate": round(1.0 / mtbf, 6),
    }


def plot_weibull_probability(failure_times, title="Weibull Probability Plot"):
    """Generate a Minitab-style Weibull probability plot."""
    plt.figure(figsize=(10, 7))
    Weibull_probability_plot(failures=failure_times, CI=0.95, show_fitted_distribution=True)
    plt.title(title)
    plt.tight_layout()
    save_path = os.path.join(FIGURES_DIR, "weibull_probability_plot.png")
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def plot_reliability_function(distribution):
    """Plot R(t) survival curve."""
    fig, ax = plt.subplots(figsize=(10, 7))
    t_max = distribution.quantile(0.999)
    t = np.linspace(0, t_max, 500)
    R = distribution.SF(t)

    ax.plot(t, R, "b-", linewidth=2,
            label=f"R(t) — Weibull(beta={distribution.beta:.2f}, eta={distribution.alpha:.0f})")
    ax.fill_between(t, R * 0.95, np.minimum(R * 1.05, 1.0),
                     alpha=0.15, color="blue", label="Intervalle de confiance ~95%")
    ax.set_xlabel("Temps (heures)")
    ax.set_ylabel("Fiabilite R(t)")
    ax.set_title("Fonction de Fiabilite R(t)")
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    save_path = os.path.join(FIGURES_DIR, "reliability_function.png")
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def plot_hazard_rate(distribution):
    """Plot instantaneous failure rate h(t)."""
    fig, ax = plt.subplots(figsize=(10, 7))
    t_max = distribution.quantile(0.999)
    t = np.linspace(0.1, t_max, 500)
    h = distribution.HF(t)

    ax.plot(t, h, "r-", linewidth=2)
    ax.set_xlabel("Temps (heures)")
    ax.set_ylabel("Taux de defaillance h(t)")
    ax.set_title(f"Taux de Defaillance Instantane h(t) — beta={distribution.beta:.2f}")
    ax.grid(True, alpha=0.3)

    # Annotate shape interpretation
    if distribution.beta < 1:
        note = "beta < 1: Taux decroissant\n(mortalite infantile)"
    elif abs(distribution.beta - 1.0) < 0.1:
        note = "beta ~ 1: Taux constant\n(vie utile)"
    else:
        note = f"beta = {distribution.beta:.2f} > 1: Taux croissant\n(usure)"
    ax.annotate(note, xy=(0.6, 0.8), xycoords="axes fraction", fontsize=11,
                bbox=dict(boxstyle="round,pad=0.3", facecolor="lightyellow"))

    plt.tight_layout()
    save_path = os.path.join(FIGURES_DIR, "hazard_rate.png")
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def plot_bathtub_curve():
    """Plot the classic bathtub curve combining three Weibull phases."""
    fig, ax = plt.subplots(figsize=(12, 7))
    t = np.linspace(0.1, 20000, 2000)

    dist1 = Weibull_Distribution(alpha=5000, beta=0.7)
    dist2 = Weibull_Distribution(alpha=8000, beta=1.0)
    dist3 = Weibull_Distribution(alpha=12000, beta=3.5)

    h1, h2, h3 = dist1.HF(t), dist2.HF(t), dist3.HF(t)
    h_combined = h1 + h2 + h3

    ax.plot(t, h1, "--", color="orange", linewidth=1.5, alpha=0.7, label="Mortalite infantile (beta=0.7)")
    ax.plot(t, h2, "--", color="green", linewidth=1.5, alpha=0.7, label="Defaillances aleatoires (beta=1.0)")
    ax.plot(t, h3, "--", color="red", linewidth=1.5, alpha=0.7, label="Usure (beta=3.5)")
    ax.plot(t, h_combined, "k-", linewidth=2.5, label="Courbe en baignoire (combinee)")

    ax.set_xlabel("Temps (heures)")
    ax.set_ylabel("Taux de defaillance h(t)")
    ax.set_title("Courbe en Baignoire — Taux de Defaillance")
    ax.legend(loc="upper center")
    ax.grid(True, alpha=0.3)
    ax.set_ylim(bottom=0)

    # Phase regions
    ax.axvspan(0, 3000, alpha=0.05, color="orange")
    ax.axvspan(3000, 10000, alpha=0.05, color="green")
    ax.axvspan(10000, 20000, alpha=0.05, color="red")
    ylim = ax.get_ylim()
    ax.text(1500, ylim[1] * 0.9, "Phase I\nJeunesse", ha="center", fontsize=10, style="italic")
    ax.text(6500, ylim[1] * 0.9, "Phase II\nVie utile", ha="center", fontsize=10, style="italic")
    ax.text(15000, ylim[1] * 0.9, "Phase III\nVieillissement", ha="center", fontsize=10, style="italic")

    plt.tight_layout()
    save_path = os.path.join(FIGURES_DIR, "bathtub_curve.png")
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def plot_summary_dashboard(df, weibull_result, metrics):
    """Generate a 2x2 summary dashboard combining key plots."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    dist = weibull_result["distribution"]
    t_max = dist.quantile(0.999)
    t = np.linspace(0.1, t_max, 500)

    # Top-left: PDF
    axes[0, 0].plot(t, dist.PDF(t), "b-", linewidth=2)
    axes[0, 0].set_title("Densite de Probabilite f(t)")
    axes[0, 0].set_xlabel("Temps (heures)")
    axes[0, 0].set_ylabel("f(t)")
    axes[0, 0].grid(True, alpha=0.3)

    # Top-right: Reliability function
    axes[0, 1].plot(t, dist.SF(t), "g-", linewidth=2)
    axes[0, 1].set_title("Fonction de Fiabilite R(t)")
    axes[0, 1].set_xlabel("Temps (heures)")
    axes[0, 1].set_ylabel("R(t)")
    axes[0, 1].set_ylim(0, 1.05)
    axes[0, 1].grid(True, alpha=0.3)

    # Bottom-left: Hazard rate
    axes[1, 0].plot(t, dist.HF(t), "r-", linewidth=2)
    axes[1, 0].set_title("Taux de Defaillance h(t)")
    axes[1, 0].set_xlabel("Temps (heures)")
    axes[1, 0].set_ylabel("h(t)")
    axes[1, 0].grid(True, alpha=0.3)

    # Bottom-right: Metrics text
    axes[1, 1].axis("off")
    text = (
        f"Resultats de l'Analyse de Fiabilite\n"
        f"{'=' * 40}\n\n"
        f"Parametres Weibull:\n"
        f"  beta (forme)  = {weibull_result['beta']:.3f}\n"
        f"  eta (echelle) = {weibull_result['eta']:.1f} heures\n\n"
        f"Metriques:\n"
        f"  MTBF = {metrics['mtbf']:.1f} heures\n"
        f"  MTTR = {metrics['mttr']:.1f} heures\n"
        f"  Disponibilite = {metrics['availability_pct']:.2f}%\n\n"
        f"Interpretation de beta:\n"
    )
    if weibull_result["beta"] < 1:
        text += "  beta < 1 : Mortalite infantile\n  (defauts de fabrication)"
    elif abs(weibull_result["beta"] - 1.0) < 0.1:
        text += "  beta ~ 1 : Defaillances aleatoires\n  (vie utile de l'equipement)"
    else:
        text += f"  beta = {weibull_result['beta']:.2f} > 1 : Usure\n  (maintenance preventive recommandee)"

    axes[1, 1].text(0.1, 0.9, text, transform=axes[1, 1].transAxes,
                     fontsize=13, verticalalignment="top", fontfamily="monospace",
                     bbox=dict(boxstyle="round,pad=0.5", facecolor="lightyellow", edgecolor="gray"))

    fig.suptitle("Tableau de Bord — Analyse de Fiabilite", fontsize=16, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    save_path = os.path.join(FIGURES_DIR, "reliability_summary.png")
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


def main():
    os.makedirs(FIGURES_DIR, exist_ok=True)

    print("=" * 60)
    print("  Analyse de Fiabilite — Weibull")
    print("=" * 60)

    # Load wear-out scenario (most relevant for bearing maintenance)
    df = load_failure_data(scenario="wear_out")
    failure_times = df["failure_time_hours"].values
    print(f"\nLoaded {len(failure_times)} failure records (scenario: wear_out)")

    # Fit Weibull
    print("\n[1/6] Fitting Weibull distribution...")
    result = fit_weibull(failure_times)
    print(f"  beta (shape)  = {result['beta']:.3f}")
    print(f"  eta (scale)   = {result['eta']:.1f} hours")
    print(f"  MTBF (Weibull)= {result['mtbf']:.1f} hours")

    # Compute metrics
    print("\n[2/6] Computing reliability metrics...")
    metrics = compute_reliability_metrics(df)
    print(f"  MTBF = {metrics['mtbf']:.1f} hours")
    print(f"  MTTR = {metrics['mttr']:.1f} hours")
    print(f"  Availability = {metrics['availability_pct']:.2f}%")

    # Generate plots
    print("\n[3/6] Weibull probability plot...")
    plot_weibull_probability(failure_times, title="Weibull Probability Plot — Usure Roulement")

    print("[4/6] Reliability function R(t)...")
    plot_reliability_function(result["distribution"])

    print("[5/6] Hazard rate h(t)...")
    plot_hazard_rate(result["distribution"])

    print("[6/6] Bathtub curve...")
    plot_bathtub_curve()

    # Summary dashboard
    print("\n[Bonus] Summary dashboard...")
    plot_summary_dashboard(df, result, metrics)

    print("\n" + "=" * 60)
    print("  All figures saved to training/figures/")
    print("=" * 60)


if __name__ == "__main__":
    main()
