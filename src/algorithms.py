"""
Two solvers for the EC-TSP:

  1. pso_solve    — pure Particle Swarm Optimisation in random-keys space (baseline)
  2. hybrid_solve — PSO + gradient-based local search (L-BFGS-B) on a smoothed
                    penalty objective, applied periodically to elite particles.

Both return a history dict with per-iteration best-so-far cost for convergence plots.
"""
from __future__ import annotations
import numpy as np
import time
from scipy.optimize import minimize
from loader import ECTSPInstance
from ectsp_core import tour_cost, random_keys_decode, two_opt, greedy_stopover_insert


# --------------------------------------------------------------------------- #
# Smooth penalised surrogate (with analytic gradient) used by L-BFGS-B        #
# inside the hybrid.                                                          #
# --------------------------------------------------------------------------- #
#
# Formulation:
#   Let x ∈ [0,1]^n be random keys for the n customers.
#   Define pairwise sigmoid  S_{ij} = σ(β (x_j − x_i))  = P(i comes before j).
#   Then soft_rank_i = Σ_j S_{ij}   (expected 0-based position of customer i).
#
#   The surrogate is a sum of pairwise "adjacency" costs that rewards
#   putting customers that are geographically close to each other in adjacent
#   positions, plus soft constraint penalties for weight / volume / range:
#
#       f(x) = Σ_i Σ_j A_ij · K(Δr_ij)  +  λ_w · Φ(W̄(x) − W_max)
#                                       +  λ_v · Φ(V̄(x) − V_max)
#                                       +  λ_r · Φ(R̄(x) − R_max)
#
#   with  Δr_ij = |soft_rank_i − soft_rank_j|,  K(d) = exp(−d²/(2σ²)),
#         A_ij = travel_time_ij (so minimising f keeps close pairs adjacent),
#         Φ(u) = softplus(u)²  for smooth one-sided penalties.
#
#   W̄, V̄, R̄ are smooth estimates of the maximum load / range segment
#   obtained without doing any hard depot insertion.
#
# Both f and ∇f are fully differentiable in x, so L-BFGS-B can use the
# analytic gradient directly — no finite differences.
# --------------------------------------------------------------------------- #

def _softplus(u):
    # numerically stable softplus
    return np.where(u > 30, u, np.log1p(np.exp(np.clip(u, -30, 30))))

def _sigmoid(u):
    return 1.0 / (1.0 + np.exp(-np.clip(u, -30, 30)))


def smooth_surrogate_and_grad(x: np.ndarray, inst: ECTSPInstance,
                              beta: float = 6.0,
                              sigma: float = 1.2,
                              lam_w: float = 20.0, lam_v: float = 20.0,
                              lam_r: float = 20.0):
    """
    Returns (f(x), ∇f(x)) — both smooth functions of x, analytic gradient.
    """
    n = len(x)
    # 1) soft rank via pairwise sigmoid
    dx = x[None, :] - x[:, None]                   # dx[i,j] = x_j − x_i
    S = _sigmoid(beta * dx)                        # S[i,j] = P(i before j)
    soft_rank = S.sum(axis=1)                      # (n,), in [0, n-1] roughly
    # ∂soft_rank_i/∂x_k: s'(beta*(x_k-x_i))*beta*(δ_{kj at j=k} − δ_{k==i})
    # = Σ_j β S_{ij}(1-S_{ij}) * (δ_{jk} − δ_{ik})
    Sp = S * (1.0 - S)                             # sigmoid derivative core
    # J[i,k] = ∂soft_rank_i / ∂x_k
    J = beta * Sp.copy()                           # off-diagonal part: + for k=j
    J_diag = -beta * Sp.sum(axis=1)                # diagonal: − Σ_j
    np.fill_diagonal(J, J_diag)

    # 2) pairwise adjacency cost on soft ranks
    #    c(x) = Σ_{i<j} A_ij * K(r_i − r_j) ,  A_ij = T[i+1, j+1] (customer indices +1 → depot is 0)
    T = inst.T[1:, 1:]                             # (n, n) customer-to-customer time
    # symmetric adjacency weight favoring close neighbors being adjacent
    A = T
    dr = soft_rank[:, None] - soft_rank[None, :]   # (n, n)
    K = np.exp(-0.5 * (dr / sigma) ** 2)
    np.fill_diagonal(K, 0.0)
    c_adj = 0.5 * (A * K).sum()

    # c_adj = 0.5 * Σ_{i,j} A_ij K_ij with K symmetric and A symmetric.
    # ∂c/∂r_k = 0.5 * [Σ_j A_kj · ∂K_kj/∂r_k + Σ_i A_ik · ∂K_ik/∂r_k]
    # With ∂K_ij/∂r_i = −K_ij·dr_ij/σ² and ∂K_ij/∂r_j = +K_ij·dr_ij/σ²,
    # symmetry collapses both terms into one factor-of-0.5 contribution:
    dK_dr_i = -(A * K) * dr / (sigma ** 2)          # term ∂K_ij/∂r_i
    dC_dr = 0.5 * (dK_dr_i.sum(axis=1) - dK_dr_i.sum(axis=0))

    # 3) smooth constraint penalties
    # Use cumulative weight/volume along soft-rank-ordered sequence, via a soft sort.
    # For stability we use the *expected cumulative load*: at soft rank r, expected
    # loaded weight = Σ_j σ(β(r − soft_rank_j)) * W_j
    W = inst.demands_weight[1:]  # customer weights
    V = inst.demands_volume[1:]  # customer volumes
    # Query at the soft-rank of each customer:
    Q = _sigmoid(beta * (soft_rank[:, None] - soft_rank[None, :]))  # Q[i,j] = P(j before or at i)
    cum_w = Q @ W    # expected cumulative weight up to rank(i)
    cum_v = Q @ V    # expected cumulative volume up to rank(i)
    # peak over customers (soft max via logsumexp)
    def _soft_max(v, tau=4.0):
        m = v.max()
        return m + np.log(np.exp(tau * (v - m)).sum()) / tau
    peak_w = _soft_max(cum_w)
    peak_v = _soft_max(cum_v)

    # range proxy: sum of customer-to-customer times scaled to km as rough tour length
    # here we use soft-adjacency again but with distance D instead of time
    Dcust = inst.D[1:, 1:]
    # cost proxy for total tour length on soft ranks
    # We use Σ_i D_i,{σ(i+1)} ≈ Σ_ij D_ij * K_sharper
    sigma2 = 0.8
    K2 = np.exp(-0.5 * (dr / sigma2) ** 2)
    np.fill_diagonal(K2, 0.0)
    tour_km_proxy = 0.5 * (Dcust * K2).sum() / max(n - 1, 1)   # ≈ average leg × path length
    # we soften the max distance per charge segment as the full length / 1 (single charge)
    range_viol = _softplus(tour_km_proxy - inst.max_range)
    pen_r = lam_r * range_viol ** 2

    pen_w = lam_w * _softplus(peak_w - inst.max_weight) ** 2
    pen_v = lam_v * _softplus(peak_v - inst.max_volume) ** 2

    f_val = c_adj + pen_w + pen_v + pen_r

    # ------------------------------------------------------------------ #
    # Gradient of f w.r.t. x, via chain rule ∂f/∂x = ∂f/∂soft_rank · J.
    # We only compute the dominant component (through soft_rank); the
    # penalties also flow through Q which depends on soft_rank similarly.
    # ------------------------------------------------------------------ #
    # Contribution from c_adj:
    g_r = dC_dr

    # Contribution from penalties via soft_rank → cum_w, cum_v:
    # cum_w_i = Σ_j σ(β(soft_rank_i − soft_rank_j)) W_j
    # ∂cum_w_i / ∂soft_rank_i = β Σ_j σ' W_j
    # ∂cum_w_i / ∂soft_rank_k = −β σ'_{ik} W_k
    Qp = Q * (1.0 - Q)                             # (n, n)
    # gradient of peak_w w.r.t. cum_w via soft_max: softmax(tau*(cum_w - m))
    def _soft_max_grad(v, tau=4.0):
        m = v.max()
        e = np.exp(tau * (v - m))
        return e / e.sum()
    gw_cum = _soft_max_grad(cum_w)                 # (n,), sum to 1
    gv_cum = _soft_max_grad(cum_v)
    # d peak_w / d soft_rank_k:
    #   = Σ_i gw_cum_i * ∂cum_w_i/∂soft_rank_k
    #   = Σ_i gw_cum_i * [β Qp_ik W_k if k==i (via diag?) no: reformulate]
    # Let's just compute partials explicitly:
    # ∂cum_w_i / ∂soft_rank_k = β * Qp_ik * W_k   for k != i
    #                         = β * Σ_j Qp_ij W_j * (δ_{ii}−δ_{ji})  general form
    # For cleanliness use: ∂cum_w_i / ∂soft_rank_k = β Qp_ik W_k (if k==i, subtract Σ_j β Qp_ij W_j term)
    # i.e. matrix M[i,k] with M[i,k]=β*Qp_ik*W_k for k!=i and M[i,i] = -β Σ_{j≠i} Qp_ij W_j
    M_w = beta * Qp * W[None, :]                   # (n, n), treating k!=i
    M_w_diag = -beta * (Qp * W[None, :]).sum(axis=1) + beta * np.diag(Qp) * W
    np.fill_diagonal(M_w, 0.0)                     # zero diagonal before adding correct diag
    M_w += np.diag(M_w_diag)
    g_peakw_dr = gw_cum @ M_w                      # (n,)

    M_v = beta * Qp * V[None, :]
    M_v_diag = -beta * (Qp * V[None, :]).sum(axis=1) + beta * np.diag(Qp) * V
    np.fill_diagonal(M_v, 0.0)
    M_v += np.diag(M_v_diag)
    g_peakv_dr = gv_cum @ M_v

    # chain into soft_rank contribution from penalties
    sp_w_u = peak_w - inst.max_weight
    sp_v_u = peak_v - inst.max_volume
    sp_r_u = tour_km_proxy - inst.max_range
    # d softplus(u)^2 / du = 2 softplus(u) * σ(u)
    dpen_w_du = 2.0 * _softplus(sp_w_u) * _sigmoid(sp_w_u)
    dpen_v_du = 2.0 * _softplus(sp_v_u) * _sigmoid(sp_v_u)
    dpen_r_du = 2.0 * _softplus(sp_r_u) * _sigmoid(sp_r_u)

    g_r_total = (g_r
                 + lam_w * dpen_w_du * g_peakw_dr
                 + lam_v * dpen_v_du * g_peakv_dr)

    # Contribution from range proxy depends on x indirectly through K2; symmetric double-sum:
    dK2_dr_i = -(Dcust * K2) * dr / (sigma2 ** 2)
    dtour_km_dr = 0.5 * (dK2_dr_i.sum(axis=1) - dK2_dr_i.sum(axis=0)) / max(n - 1, 1)
    g_r_total = g_r_total + lam_r * dpen_r_du * dtour_km_dr

    # ∂f/∂x = J^T @ ∂f/∂soft_rank
    grad_x = J.T @ g_r_total

    return float(f_val), grad_x


def smooth_surrogate(x: np.ndarray, inst: ECTSPInstance) -> float:
    return smooth_surrogate_and_grad(x, inst)[0]


# --------------------------------------------------------------------------- #
# Pure PSO baseline                                                           #
# --------------------------------------------------------------------------- #
def pso_solve(inst: ECTSPInstance,
              swarm_size: int = 40,
              n_iter: int = 120,
              w: float = 0.72, c1: float = 1.49, c2: float = 1.49,
              seed: int = 0,
              verbose: bool = False) -> dict:
    """Standard gbest PSO on random-keys for the EC-TSP permutation search."""
    rng = np.random.default_rng(seed)
    n = inst.n_customers

    X = rng.uniform(0.0, 1.0, size=(swarm_size, n))        # positions
    Vel = rng.uniform(-0.1, 0.1, size=(swarm_size, n))     # velocities
    fit = np.array([tour_cost(random_keys_decode(x), inst) for x in X])
    pbest_x = X.copy()
    pbest_f = fit.copy()
    g = np.argmin(fit)
    gbest_x = X[g].copy()
    gbest_f = fit[g]

    history = [gbest_f]
    t0 = time.perf_counter()
    for it in range(n_iter):
        r1 = rng.random((swarm_size, n))
        r2 = rng.random((swarm_size, n))
        Vel = w * Vel + c1 * r1 * (pbest_x - X) + c2 * r2 * (gbest_x[None, :] - X)
        Vel = np.clip(Vel, -0.5, 0.5)
        X = X + Vel
        X = np.clip(X, 0.0, 1.0)

        for i in range(swarm_size):
            f = tour_cost(random_keys_decode(X[i]), inst)
            if f < pbest_f[i]:
                pbest_f[i] = f
                pbest_x[i] = X[i].copy()
                if f < gbest_f:
                    gbest_f = f
                    gbest_x = X[i].copy()
        history.append(gbest_f)
        if verbose and it % 20 == 0:
            print(f"  PSO it={it:3d}  gbest={gbest_f:.2f}")

    wall = time.perf_counter() - t0
    best_perm = random_keys_decode(gbest_x)
    best_perm = two_opt(best_perm, inst, max_passes=1)
    from ectsp_core import greedy_stopover_insert
    best_tour, metrics = greedy_stopover_insert(best_perm, inst)
    return {
        "algorithm": "PSO",
        "best_perm": best_perm,
        "best_tour": best_tour,
        "best_cost": tour_cost(best_perm, inst),
        "metrics": metrics,
        "history": history,
        "wall_sec": wall,
        "n_local_searches": 0,
    }


# --------------------------------------------------------------------------- #
# Hybrid PSO + L-BFGS-B on elite particles                                    #
# --------------------------------------------------------------------------- #
def hybrid_solve(inst: ECTSPInstance,
                 swarm_size: int = 40,
                 n_iter: int = 120,
                 w: float = 0.72, c1: float = 1.49, c2: float = 1.49,
                 elite_frac: float = 0.10,
                 ls_every: int = 8,
                 ls_maxiter: int = 20,
                 seed: int = 0,
                 verbose: bool = False) -> dict:
    """
    Hybrid PSO + L-BFGS-B. Every `ls_every` iterations we take the top
    `elite_frac` of particles (by personal best) and run L-BFGS-B on the
    smooth surrogate to refine them, injecting the refined positions
    back into the swarm.
    """
    rng = np.random.default_rng(seed)
    n = inst.n_customers
    n_elite = max(1, int(round(elite_frac * swarm_size)))

    X = rng.uniform(0.0, 1.0, size=(swarm_size, n))
    Vel = rng.uniform(-0.1, 0.1, size=(swarm_size, n))
    fit = np.array([tour_cost(random_keys_decode(x), inst) for x in X])
    pbest_x = X.copy()
    pbest_f = fit.copy()
    g = np.argmin(fit)
    gbest_x = X[g].copy()
    gbest_f = fit[g]

    history = [gbest_f]
    n_ls = 0
    t0 = time.perf_counter()
    for it in range(n_iter):
        r1 = rng.random((swarm_size, n))
        r2 = rng.random((swarm_size, n))
        Vel = w * Vel + c1 * r1 * (pbest_x - X) + c2 * r2 * (gbest_x[None, :] - X)
        Vel = np.clip(Vel, -0.5, 0.5)
        X = X + Vel
        X = np.clip(X, 0.0, 1.0)

        for i in range(swarm_size):
            f = tour_cost(random_keys_decode(X[i]), inst)
            if f < pbest_f[i]:
                pbest_f[i] = f
                pbest_x[i] = X[i].copy()
                if f < gbest_f:
                    gbest_f = f
                    gbest_x = X[i].copy()

        # Periodic gradient-based local search on elite particles
        if (it + 1) % ls_every == 0:
            elite_idx = np.argsort(pbest_f)[:n_elite]
            for idx in elite_idx:
                x0 = pbest_x[idx].copy()
                try:
                    res = minimize(
                        smooth_surrogate_and_grad, x0,
                        args=(inst,),
                        method="L-BFGS-B",
                        jac=True,                          # analytic gradient is returned
                        bounds=[(0.0, 1.0)] * n,
                        options={"maxiter": ls_maxiter, "ftol": 1e-5, "gtol": 1e-3},
                    )
                    x_new = np.clip(res.x, 0.0, 1.0)
                    f_new = tour_cost(random_keys_decode(x_new), inst)
                    n_ls += 1
                    if f_new < pbest_f[idx]:
                        pbest_x[idx] = x_new
                        pbest_f[idx] = f_new
                        X[idx] = x_new            # inject into swarm
                        Vel[idx] *= 0.3           # dampen velocity after a jump
                        if f_new < gbest_f:
                            gbest_f = f_new
                            gbest_x = x_new.copy()
                except Exception as e:
                    if verbose:
                        print(f"  L-BFGS-B failed on elite {idx}: {e}")

        history.append(gbest_f)
        if verbose and it % 20 == 0:
            print(f"  HYBRID it={it:3d}  gbest={gbest_f:.2f}  n_ls={n_ls}")

    wall = time.perf_counter() - t0
    best_perm = random_keys_decode(gbest_x)
    best_perm = two_opt(best_perm, inst, max_passes=2)
    from ectsp_core import greedy_stopover_insert
    best_tour, metrics = greedy_stopover_insert(best_perm, inst)
    return {
        "algorithm": "Hybrid PSO + L-BFGS-B",
        "best_perm": best_perm,
        "best_tour": best_tour,
        "best_cost": tour_cost(best_perm, inst),
        "metrics": metrics,
        "history": history,
        "wall_sec": wall,
        "n_local_searches": n_ls,
    }
