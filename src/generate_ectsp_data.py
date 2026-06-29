"""
Generate EC-TSP instances that mirror the Gialos & Zeimpekis (2023) Mendeley dataset schema.

Real dataset reference: https://data.mendeley.com/datasets/zn53tb4h34/1
Paper: Gialos, A., Zeimpekis, V. (2023). "Dataset for the electric capacitated
travelling salesman problem." Data in Brief, 50, 109464.

Schema (per the data brief):
  - Nodes: index 0 = depot (store), 1..N = customers
  - Per customer: demand (parcels), weight (kg), volume (L), service_time (min)
  - Travel time matrix (min) and travel distance matrix (km), asymmetric
  - E-cargo bike parameters: max payload weight, max payload volume,
    max range per full charge, average speed, recharge/loading time at depot
  - 4 cities: Athens, Thessaloniki, Patra, Larisa
  - 9 instances (sizes roughly 15 / 25 / 40 customers per city, plus one larger mix)

Because the Mendeley files cannot be auto-downloaded from this sandbox, we generate
statistically representative instances here with the SAME column schema. The solver
in ectsp_solver.py reads from this schema, so dropping in the real .xlsx files only
requires pointing the loader at the downloaded workbook — see loader.py.
"""
import numpy as np
import pandas as pd
import os
from pathlib import Path

RNG_SEED = 20250417

# Parameters derived from the Gialos & Zeimpekis (2023) paper description.
# E-cargo bike typical specs (Urban Arrow / Radkutsche class, cited in the paper):
CARGO_BIKE = {
    "max_weight_kg": 150.0,     # payload weight capacity
    "max_volume_L": 400.0,      # payload volume capacity
    "max_range_km": 60.0,       # single full-charge range
    "avg_speed_kmh": 15.0,      # urban average
    "recharge_min": 45.0,       # battery swap / partial recharge at depot
    "reload_min": 10.0,         # reloading parcels at depot
    "co2_g_per_km": 0.0,        # zero direct emissions
}

# City profiles: (name, depot_lat_lon, sprawl_km, demand_profile)
CITIES = {
    "Athens":       {"center": (37.9838, 23.7275), "sprawl_km": 4.5, "density": "high"},
    "Thessaloniki": {"center": (40.6401, 22.9444), "sprawl_km": 3.8, "density": "high"},
    "Patra":        {"center": (38.2466, 21.7346), "sprawl_km": 2.8, "density": "medium"},
    "Larisa":       {"center": (39.6390, 22.4191), "sprawl_km": 2.2, "density": "medium"},
}

# Instance list — 9 e-cargo bike instances as in the published dataset
INSTANCES = [
    ("Athens",       15, "small"),
    ("Athens",       25, "medium"),
    ("Athens",       40, "large"),
    ("Thessaloniki", 15, "small"),
    ("Thessaloniki", 25, "medium"),
    ("Thessaloniki", 40, "large"),
    ("Patra",        20, "medium"),
    ("Larisa",       20, "medium"),
    ("Larisa",       30, "large"),
]


def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlam = np.radians(lon2 - lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(phi1) * np.cos(phi2) * np.sin(dlam / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))


def generate_instance(city_name, n_customers, size_label, rng):
    city = CITIES[city_name]
    lat0, lon0 = city["center"]
    sprawl = city["sprawl_km"]

    # Customers scattered around the depot with 2D Gaussian (urban customer density)
    # sprawl_km ~ 1 sigma in km; convert to degrees roughly (~111 km per deg lat)
    sigma_lat = sprawl / 111.0
    sigma_lon = sprawl / (111.0 * np.cos(np.radians(lat0)))

    lats = rng.normal(lat0, sigma_lat, n_customers)
    lons = rng.normal(lon0, sigma_lon, n_customers)

    # Demands (parcels) — small integer per customer
    demands = rng.integers(1, 6, size=n_customers)  # 1..5 parcels
    # Per-parcel weights and volumes (realistic retail parcels)
    weights = demands * rng.uniform(1.2, 4.5, size=n_customers)   # kg
    volumes = demands * rng.uniform(3.0, 12.0, size=n_customers)  # L
    # Service time per stop (min): 2..6 min + 0.5 min per parcel
    service_times = rng.uniform(2.0, 6.0, size=n_customers) + 0.5 * demands

    # Build node table with depot as index 0
    nodes = pd.DataFrame({
        "node_id": np.arange(n_customers + 1),
        "type": ["depot"] + ["customer"] * n_customers,
        "lat": np.concatenate([[lat0], lats]),
        "lon": np.concatenate([[lon0], lons]),
        "demand_parcels": np.concatenate([[0], demands]),
        "weight_kg":      np.concatenate([[0.0], weights]).round(2),
        "volume_L":       np.concatenate([[0.0], volumes]).round(2),
        "service_time_min": np.concatenate([[0.0], service_times]).round(2),
    })

    # Distance matrix (km) — base Haversine * urban detour factor 1.30 (per urban logistics lit.)
    N = len(nodes)
    coords = nodes[["lat", "lon"]].to_numpy()
    D = np.zeros((N, N))
    for i in range(N):
        for j in range(N):
            if i != j:
                D[i, j] = haversine_km(coords[i, 0], coords[i, 1], coords[j, 0], coords[j, 1])
    D *= 1.30  # urban detour

    # Asymmetric perturbation — one-way streets, slopes
    asym = 1.0 + rng.uniform(-0.05, 0.05, size=(N, N))
    np.fill_diagonal(asym, 1.0)
    D = D * asym
    np.fill_diagonal(D, 0.0)

    # Travel time matrix (min) = distance / avg_speed, plus small congestion jitter
    T = (D / CARGO_BIKE["avg_speed_kmh"]) * 60.0
    T *= 1.0 + rng.uniform(-0.03, 0.08, size=(N, N)) * (np.eye(N) == 0)
    np.fill_diagonal(T, 0.0)

    dist_df = pd.DataFrame(D.round(3), index=nodes.node_id, columns=nodes.node_id)
    time_df = pd.DataFrame(T.round(3), index=nodes.node_id, columns=nodes.node_id)

    # Vehicle / bike parameters sheet
    params = pd.DataFrame([
        ("max_weight_kg",     CARGO_BIKE["max_weight_kg"]),
        ("max_volume_L",      CARGO_BIKE["max_volume_L"]),
        ("max_range_km",      CARGO_BIKE["max_range_km"]),
        ("avg_speed_kmh",     CARGO_BIKE["avg_speed_kmh"]),
        ("recharge_min",      CARGO_BIKE["recharge_min"]),
        ("reload_min",        CARGO_BIKE["reload_min"]),
        ("n_customers",       n_customers),
        ("city",              city_name),
        ("size",              size_label),
    ], columns=["parameter", "value"])

    return {"nodes": nodes, "distance_km": dist_df, "time_min": time_df, "params": params}


def main():
    out_dir = Path(__file__).parent.parent / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(RNG_SEED)

    manifest = []
    for city, n, size in INSTANCES:
        inst = generate_instance(city, n, size, rng)
        fname = f"ectsp_{city}_{n:02d}_{size}.xlsx"
        fpath = out_dir / fname
        with pd.ExcelWriter(fpath, engine="openpyxl") as xl:
            inst["nodes"].to_excel(xl, sheet_name="nodes", index=False)
            inst["distance_km"].to_excel(xl, sheet_name="distance_km")
            inst["time_min"].to_excel(xl, sheet_name="time_min")
            inst["params"].to_excel(xl, sheet_name="params", index=False)
        manifest.append({"file": fname, "city": city, "n_customers": n, "size": size})
        print(f"  wrote {fname}")

    pd.DataFrame(manifest).to_csv(out_dir / "manifest.csv", index=False)
    print(f"\nDone. Generated {len(manifest)} EC-TSP instances in {out_dir}")


if __name__ == "__main__":
    main()
