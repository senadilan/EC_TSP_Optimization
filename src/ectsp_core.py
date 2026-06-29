"""
Core EC-TSP evaluation: decode a permutation into a feasible tour with depot stopovers,
compute total completion time, and provide 2-opt local improvement on sequences.
"""
from __future__ import annotations
import numpy as np
from loader import ECTSPInstance


def greedy_stopover_insert(perm: np.ndarray, inst: ECTSPInstance) -> tuple[list[int], dict]:
    """
    Given a customer permutation (1-indexed node IDs, length n_customers),
    walk it in order and insert a depot (0) whenever the next customer would
    violate weight, volume, or range constraints. Start and end at depot.
    Returns the full tour (list of node IDs) and a dict of computed metrics.
    """
    D, T = inst.D, inst.T
    W, V = inst.demands_weight, inst.demands_volume
    S = inst.service_times
    depot = 0

    tour = [depot]
    cur_w = cur_v = cur_km = 0.0    # loaded weight / volume / km since last depot visit
    total_time = 0.0
    total_km = 0.0

    for nxt in perm:
        nxt = int(nxt)
        last = tour[-1]
        trial_w = cur_w + W[nxt]
        trial_v = cur_v + V[nxt]
        # distance if we go: last -> nxt
        trial_km_direct = cur_km + D[last, nxt]
        # distance from nxt back to depot must also be feasible on the same charge:
        range_check = trial_km_direct + D[nxt, depot] <= inst.max_range + 1e-9

        capacity_ok = (trial_w <= inst.max_weight + 1e-9) and (trial_v <= inst.max_volume + 1e-9)

        if capacity_ok and range_check:
            # go directly to nxt
            total_time += T[last, nxt] + S[nxt]
            total_km  += D[last, nxt]
            cur_w, cur_v = trial_w, trial_v
            cur_km = trial_km_direct
            tour.append(nxt)
        else:
            # return to depot, reload/recharge, then go to nxt
            total_time += T[last, depot]          # ride to depot
            total_km  += D[last, depot]
            # stopover time: reloading + partial recharge (take the max since they can overlap,
            # but we use sum for a conservative model as in the data brief)
            total_time += inst.reload_min + (inst.recharge_min if cur_km > 0.6 * inst.max_range else 0.0)
            tour.append(depot)
            # now from depot to nxt
            total_time += T[depot, nxt] + S[nxt]
            total_km  += D[depot, nxt]
            cur_w = W[nxt]
            cur_v = V[nxt]
            cur_km = D[depot, nxt]
            tour.append(nxt)

    # return to depot at end
    last = tour[-1]
    total_time += T[last, depot]
    total_km  += D[last, depot]
    tour.append(depot)

    # count violations (should be zero by construction, but sanity check)
    w_viol = v_viol = r_viol = 0
    cw = cv = ck = 0.0
    for a, b in zip(tour[:-1], tour[1:]):
        if a == depot:
            cw = cv = ck = 0.0
        cw += W[b]
        cv += V[b]
        ck += D[a, b]
        if cw > inst.max_weight + 1e-6: w_viol += 1
        if cv > inst.max_volume + 1e-6: v_viol += 1
        if ck > inst.max_range  + 1e-6: r_viol += 1

    metrics = {
        "total_time_min": total_time,
        "total_distance_km": total_km,
        "n_stopovers": sum(1 for x in tour[1:-1] if x == depot),
        "w_violations": w_viol,
        "v_violations": v_viol,
        "r_violations": r_viol,
    }
    return tour, metrics


def tour_cost(perm: np.ndarray, inst: ECTSPInstance) -> float:
    """Just the total completion time for use as fitness."""
    _, m = greedy_stopover_insert(perm, inst)
    return m["total_time_min"]


def two_opt(perm: np.ndarray, inst: ECTSPInstance, max_passes: int = 2) -> np.ndarray:
    """Simple 2-opt over the customer permutation (depot handled by decoder)."""
    best = perm.copy()
    best_cost = tour_cost(best, inst)
    n = len(best)
    for _ in range(max_passes):
        improved = False
        for i in range(n - 1):
            for j in range(i + 2, n):
                new = best.copy()
                new[i:j+1] = new[i:j+1][::-1]
                c = tour_cost(new, inst)
                if c + 1e-9 < best_cost:
                    best, best_cost = new, c
                    improved = True
        if not improved:
            break
    return best


def random_keys_decode(x: np.ndarray) -> np.ndarray:
    """Bean's random-keys: argsort of x gives a permutation of indices.
    Here indices are 0..n-1; customers are 1..n so we add 1."""
    return np.argsort(x) + 1
