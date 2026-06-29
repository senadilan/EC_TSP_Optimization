"""Load EC-TSP instances from xlsx files (our schema, compatible with Mendeley dataset)."""
from __future__ import annotations
import numpy as np
import pandas as pd
from dataclasses import dataclass
from pathlib import Path


@dataclass
class ECTSPInstance:
    name: str
    city: str
    n_customers: int              # excludes depot
    nodes: pd.DataFrame           # columns: node_id, type, lat, lon, demand_parcels, weight_kg, volume_L, service_time_min
    D: np.ndarray                 # (N+1, N+1) distance matrix in km
    T: np.ndarray                 # (N+1, N+1) travel time matrix in minutes
    max_weight: float             # kg
    max_volume: float             # L
    max_range: float              # km per full charge
    avg_speed: float              # km/h
    recharge_min: float           # minutes for battery + loading at depot
    reload_min: float             # minutes for parcel reload at depot only
    params: dict

    @property
    def N(self) -> int:
        """Total nodes including depot."""
        return self.n_customers + 1

    @property
    def demands_weight(self) -> np.ndarray:
        return self.nodes["weight_kg"].to_numpy()

    @property
    def demands_volume(self) -> np.ndarray:
        return self.nodes["volume_L"].to_numpy()

    @property
    def service_times(self) -> np.ndarray:
        return self.nodes["service_time_min"].to_numpy()


def load_instance(xlsx_path: str | Path) -> ECTSPInstance:
    p = Path(xlsx_path)
    nodes = pd.read_excel(p, sheet_name="nodes")
    D = pd.read_excel(p, sheet_name="distance_km", index_col=0).to_numpy()
    T = pd.read_excel(p, sheet_name="time_min", index_col=0).to_numpy()
    params_df = pd.read_excel(p, sheet_name="params")
    params = dict(zip(params_df["parameter"], params_df["value"]))

    return ECTSPInstance(
        name=p.stem,
        city=str(params["city"]),
        n_customers=int(params["n_customers"]),
        nodes=nodes,
        D=D,
        T=T,
        max_weight=float(params["max_weight_kg"]),
        max_volume=float(params["max_volume_L"]),
        max_range=float(params["max_range_km"]),
        avg_speed=float(params["avg_speed_kmh"]),
        recharge_min=float(params["recharge_min"]),
        reload_min=float(params["reload_min"]),
        params=params,
    )


def load_all(data_dir: str | Path) -> list[ECTSPInstance]:
    data_dir = Path(data_dir)
    files = sorted(data_dir.glob("ectsp_*.xlsx"))
    return [load_instance(f) for f in files]
