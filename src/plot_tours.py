"""Render the best hybrid tour on a geographic scatter plot for qualitative analysis."""
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from loader import load_instance
from algorithms import hybrid_solve, pso_solve
from ectsp_core import greedy_stopover_insert

PROJECT = Path(__file__).parent.parent
RESULT = PROJECT / "results"

def plot_tour(inst, tour, title, ax, color="#1f77b4"):
    lats = inst.nodes["lat"].to_numpy()
    lons = inst.nodes["lon"].to_numpy()
    # customer scatter
    ax.scatter(lons[1:], lats[1:], c="#555", s=35, zorder=3, label="customer")
    ax.scatter([lons[0]], [lats[0]], c="#d62728", marker="s", s=140, zorder=4, label="depot")
    # tour edges
    for a, b in zip(tour[:-1], tour[1:]):
        ax.plot([lons[a], lons[b]], [lats[a], lats[b]],
                color=color, alpha=0.8, linewidth=1.4, zorder=2)
    # mark stopovers distinctly
    for k, node in enumerate(tour[1:-1], start=1):
        if node == 0:
            ax.scatter([lons[0]], [lats[0]], facecolors="none", edgecolors="orange",
                       s=240, linewidth=2, zorder=5)
    ax.set_xlabel("longitude"); ax.set_ylabel("latitude")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8, loc="best")
    ax.grid(True, alpha=0.25)

def main():
    inst_files = [
        "ectsp_Athens_40_large.xlsx",
        "ectsp_Thessaloniki_40_large.xlsx",
        "ectsp_Patra_20_medium.xlsx",
        "ectsp_Larisa_30_large.xlsx",
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13, 11))
    axes = axes.ravel()
    for ax, fname in zip(axes, inst_files):
        inst = load_instance(PROJECT / "data" / fname)
        # best of 5 seeds
        best_cost = np.inf; best_tour = None
        for s in range(5):
            r = hybrid_solve(inst, swarm_size=40, n_iter=120, seed=s, ls_every=8, ls_maxiter=15)
            if r["best_cost"] < best_cost:
                best_cost = r["best_cost"]; best_tour = r["best_tour"]; best_metrics = r["metrics"]
        title = (f"{inst.name.replace('ectsp_','')}  (N={inst.n_customers}) | "
                 f"time={best_cost:.0f}min | dist={best_metrics['total_distance_km']:.1f}km | "
                 f"stopovers={best_metrics['n_stopovers']}")
        plot_tour(inst, best_tour, title, ax)
    fig.suptitle("Best Hybrid solutions — tours rendered in geographic space "
                 "(orange ring = depot stopover for recharge/reload)", fontsize=12)
    fig.tight_layout()
    fig.savefig(RESULT / "best_tours.png", dpi=140, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {RESULT/'best_tours.png'}")

if __name__ == "__main__":
    main()
