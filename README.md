# Hybrid PSO + L-BFGS-B for the Electric Capacitated TSP

AYBU Numerical Optimisation Project — source code, data, and results accompanying
the report `EC_TSP_Project_Report.pdf`.

## What this project does

Solves the **Electric Capacitated Travelling Salesman Problem (EC-TSP)**
(Gialos & Zeimpekis, 2023) by combining Particle Swarm Optimisation (the
metaheuristic) with L-BFGS-B (the calculus-based local search) operating on a
hand-derived, analytically-differentiable smooth surrogate of the tour-cost
function. Evaluated on 9 e-cargo bike delivery instances across four Greek
cities (Athens, Thessaloniki, Patra, Larisa).

**Headline result:** Hybrid beats pure PSO on 9/9 instances, mean improvement
4.03%, best 6.82%, 100% feasibility (zero weight/volume/range violations across
90 runs), at 2–3× CPU overhead.

## Directory layout

```
project/
├── README.md                    ← this file
├── src/
│   ├── generate_ectsp_data.py   ← builds 9 .xlsx instances (Mendeley schema)
│   ├── loader.py                ← reads .xlsx → ECTSPInstance dataclass
│   ├── ectsp_core.py            ← greedy stopover insertion, 2-opt, random-keys
│   ├── algorithms.py            ← pso_solve + hybrid_solve (+ analytic gradient)
│   ├── run_experiments.py       ← 9 × 5 × 2 harness, CSVs, plots
│   ├── plot_tours.py            ← geographic tour visualisations
│   └── make_report.py           ← builds the PDF report
├── data/                         ← 9 generated .xlsx instances + manifest.csv
└── results/                      ← CSVs, PNG plots, histories.json
```

## Requirements

Python 3.10+. Install dependencies:

```bash
pip install numpy pandas openpyxl scipy matplotlib reportlab
```

## Reproduce from scratch

```bash
cd src
python generate_ectsp_data.py   # writes data/ectsp_*.xlsx  (deterministic, seed=20250417)
python run_experiments.py       # writes results/ tables + convergence plots
python plot_tours.py            # writes results/best_tours.png
python make_report.py           # writes EC_TSP_Project_Report.pdf
```

Total runtime on a single modern CPU: ~2 minutes.

## Using the real Mendeley dataset

The generator produces instances in the **same schema** used by the Mendeley
dataset (Gialos & Zeimpekis, DOI 10.17632/zn53tb4h34.1): each `.xlsx` has
sheets `nodes`, `distance_km`, `time_min`, `params`. To use the real files,
download them from Mendeley and drop them into `data/`. The loader in
`loader.py` reads the schema by sheet name, so no code changes are needed
*if* the real workbooks use the same sheet/column names. If the real sheets
are named differently, edit the three `pd.read_excel` calls in
`loader.py::load_instance` to point to whatever names Gialos & Zeimpekis
used — about 10 lines of change.

## Reproducibility

Fixed seeds (0, 1, 2, 3, 4) for all 5 PSO runs per algorithm per instance.
Data generator uses seed 20250417. The `results/comparison_summary.csv` and
`results/detailed_all_seeds.csv` are exactly what the report Table 1 cites.

## Key implementation notes

- **Random-key encoding** (Bean 1994): continuous x ∈ [0,1]ⁿ → permutation via argsort.
- **Smooth surrogate** uses pairwise sigmoids for soft ranks + Gaussian adjacency kernel + softplus² penalties for the weight/volume/range constraints.
- **Analytic gradient** derived by hand and verified against central finite differences (cosine similarity 0.9998). This was critical — an earlier finite-difference version was ~7.5× slower.
- **Feasibility by construction**: greedy stopover insertion inserts depot visits whenever the next customer would violate a constraint. Zero violations observed across 90 runs.
- Hybrid triggers L-BFGS-B every k=8 PSO iterations on the top 10% of particles, max 15 L-BFGS-B iterations per call.
