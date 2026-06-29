"""
Run both algorithms on all 9 EC-TSP instances with multiple seeds,
save comparison tables and convergence plots to /results.
"""
from __future__ import annotations
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

from loader import load_all
from algorithms import pso_solve, hybrid_solve

PROJECT = Path(__file__).parent.parent
DATA   = PROJECT / "data"
RESULT = PROJECT / "results"
RESULT.mkdir(exist_ok=True)

SEEDS       = [0, 1, 2, 3, 4]          # 5 independent runs
SWARM_SIZE  = 40
N_ITER      = 120
LS_EVERY    = 8
LS_MAXITER  = 15

def run_all():
    instances = load_all(DATA)
    all_rows = []         # every seed run, every algorithm
    histories = {}        # (inst_name, alg) -> list of per-seed history arrays

    for inst in instances:
        print(f"\n=== {inst.name}  (N={inst.N}, customers={inst.n_customers}) ===")

        for alg_name, alg_fn, kwargs in [
            ("PSO",    pso_solve,    dict(swarm_size=SWARM_SIZE, n_iter=N_ITER)),
            ("Hybrid", hybrid_solve, dict(swarm_size=SWARM_SIZE, n_iter=N_ITER,
                                          ls_every=LS_EVERY, ls_maxiter=LS_MAXITER)),
        ]:
            hist_list = []
            for s in SEEDS:
                r = alg_fn(inst, seed=s, **kwargs)
                all_rows.append({
                    "instance": inst.name,
                    "city": inst.city,
                    "n_customers": inst.n_customers,
                    "algorithm": alg_name,
                    "seed": s,
                    "best_cost_min": r["best_cost"],
                    "total_distance_km": r["metrics"]["total_distance_km"],
                    "n_stopovers": r["metrics"]["n_stopovers"],
                    "w_violations": r["metrics"]["w_violations"],
                    "v_violations": r["metrics"]["v_violations"],
                    "r_violations": r["metrics"]["r_violations"],
                    "wall_sec": r["wall_sec"],
                    "n_local_searches": r["n_local_searches"],
                })
                hist_list.append(r["history"])
            costs = np.array([row["best_cost_min"] for row in all_rows
                              if row["instance"] == inst.name and row["algorithm"] == alg_name])
            times = np.array([row["wall_sec"] for row in all_rows
                              if row["instance"] == inst.name and row["algorithm"] == alg_name])
            nls   = np.array([row["n_local_searches"] for row in all_rows
                              if row["instance"] == inst.name and row["algorithm"] == alg_name])
            print(f"  {alg_name:7s}: cost mean={costs.mean():.2f} ± {costs.std():.2f} "
                  f"| best={costs.min():.2f} | wall={times.mean():.2f}s | ls/run={nls.mean():.1f}")
            histories[(inst.name, alg_name)] = hist_list

    detailed_df = pd.DataFrame(all_rows)
    detailed_df.to_csv(RESULT / "detailed_all_seeds.csv", index=False)

    # ------------------------------------------------------------------ #
    # Aggregated summary across seeds (using REAL post-2-opt best_cost)  #
    # ------------------------------------------------------------------ #
    agg = detailed_df.groupby(["instance", "algorithm"]).agg(
        mean_cost=("best_cost_min", "mean"),
        std_cost =("best_cost_min", "std"),
        best_cost=("best_cost_min", "min"),
        worst_cost=("best_cost_min", "max"),
        mean_wall=("wall_sec", "mean"),
        mean_nls =("n_local_searches", "mean"),
    ).reset_index()

    pivot_mean = agg.pivot(index="instance", columns="algorithm", values="mean_cost")
    pivot_best = agg.pivot(index="instance", columns="algorithm", values="best_cost")
    pivot_std  = agg.pivot(index="instance", columns="algorithm", values="std_cost")
    pivot_wall = agg.pivot(index="instance", columns="algorithm", values="mean_wall")
    improvement = ((pivot_mean["PSO"] - pivot_mean["Hybrid"]) / pivot_mean["PSO"] * 100.0).round(2)

    comparison = pd.DataFrame({
        "PSO_mean":    pivot_mean["PSO"].round(2),
        "PSO_std":     pivot_std["PSO"].round(2),
        "PSO_best":    pivot_best["PSO"].round(2),
        "Hybrid_mean": pivot_mean["Hybrid"].round(2),
        "Hybrid_std":  pivot_std["Hybrid"].round(2),
        "Hybrid_best": pivot_best["Hybrid"].round(2),
        "improvement_%": improvement,
        "PSO_wall_s":  pivot_wall["PSO"].round(2),
        "Hyb_wall_s":  pivot_wall["Hybrid"].round(2),
    })
    comparison.to_csv(RESULT / "comparison_summary.csv")

    print("\n================= COMPARISON (mean over seeds) =================")
    print(comparison.to_string())
    print(f"\nMean improvement across instances: {improvement.mean():.2f}%")
    print(f"Median improvement:                 {improvement.median():.2f}%")

    # ------------------------------------------------------------------ #
    # Convergence plots — one per instance (mean ± std across seeds)     #
    # ------------------------------------------------------------------ #
    n_inst = len(instances)
    ncol = 3
    nrow = int(np.ceil(n_inst / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(15, 4 * nrow))
    axes = axes.ravel() if n_inst > 1 else [axes]
    for ax, inst in zip(axes, instances):
        for alg_name, color in [("PSO", "#d62728"), ("Hybrid", "#1f77b4")]:
            hists = np.array(histories[(inst.name, alg_name)])
            mean = hists.mean(axis=0)
            std = hists.std(axis=0)
            it = np.arange(len(mean))
            ax.plot(it, mean, label=alg_name, color=color, linewidth=1.8)
            ax.fill_between(it, mean - std, mean + std, color=color, alpha=0.18)
        ax.set_title(inst.name.replace("ectsp_", ""), fontsize=10)
        ax.set_xlabel("Iteration")
        ax.set_ylabel("Best cost (min)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    for k in range(n_inst, len(axes)):
        axes[k].axis("off")
    fig.suptitle("PSO vs Hybrid PSO + L-BFGS-B: convergence on EC-TSP instances "
                 "(mean ± std over 5 seeds)", fontsize=12)
    fig.tight_layout()
    fig.savefig(RESULT / "convergence_all.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    # Single bar chart — mean cost per instance
    fig, ax = plt.subplots(figsize=(11, 5))
    x = np.arange(n_inst)
    width = 0.38
    pso_means = [pivot_mean["PSO"].loc[i.name] for i in instances]
    hyb_means = [pivot_mean["Hybrid"].loc[i.name] for i in instances]
    pso_std   = [pivot_std["PSO"].loc[i.name] for i in instances]
    hyb_std   = [pivot_std["Hybrid"].loc[i.name] for i in instances]
    ax.bar(x - width/2, pso_means, width, yerr=pso_std, label="PSO",
           color="#d62728", capsize=3, alpha=0.85)
    ax.bar(x + width/2, hyb_means, width, yerr=hyb_std, label="Hybrid",
           color="#1f77b4", capsize=3, alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels([i.name.replace("ectsp_", "") for i in instances],
                       rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Best tour completion time (min)")
    ax.set_title("EC-TSP: PSO vs Hybrid PSO + L-BFGS-B (lower is better)")
    ax.grid(True, alpha=0.3, axis="y")
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULT / "bars_cost.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    # Timing / overhead chart
    tdf = detailed_df[["instance", "algorithm", "wall_sec"]]
    tpivot = tdf.groupby(["instance", "algorithm"])["wall_sec"].mean().unstack()
    fig, ax = plt.subplots(figsize=(11, 4))
    tpivot.plot(kind="bar", ax=ax, color=["#1f77b4", "#d62728"], alpha=0.85)
    ax.set_ylabel("Wall time per run (s)")
    ax.set_title("Compute cost: PSO vs Hybrid (CPU time overhead of L-BFGS-B local search)")
    ax.grid(True, alpha=0.3, axis="y")
    ax.set_xticklabels([t.replace("ectsp_", "") for t in tpivot.index], rotation=30, ha="right")
    fig.tight_layout()
    fig.savefig(RESULT / "bars_time.png", dpi=140, bbox_inches="tight")
    plt.close(fig)

    # Save histories for replay
    hist_serialisable = {
        f"{inst}__{alg}": [list(map(float, h)) for h in hs]
        for (inst, alg), hs in histories.items()
    }
    with open(RESULT / "histories.json", "w") as f:
        json.dump(hist_serialisable, f)

    return comparison, detailed_df, histories


if __name__ == "__main__":
    run_all()
