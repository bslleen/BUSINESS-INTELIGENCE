"""Passport control as a continuous-time Markov chain (chaîne de Markov), PLAN.md §4.9.

State k = number of passengers in passport control (queue + booths).
With Poisson arrivals (rate λ) and c booths with exponential service (rate μ),
this is a birth-death process:

    k -> k+1 at rate λ            (birth: an arrival)
    k -> k-1 at rate min(k, c) μ  (death: an end of service)

Generator matrix Q (truncated at N states, no birth from state N):
    Q[k, k+1] = λ,  Q[k, k-1] = min(k, c) μ,  Q[k, k] = -(sum of the row's other entries)

The stationary distribution π solves  π Q = 0,  Σ π_k = 1. We solve it
numerically and compare it with (1) the closed form of theory.py and (2) the
fraction of time the passport-only simulation spends in each state.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..theory import mmc_state_probabilities


def generator(lam: float, mu: float, c: int, n_max: int) -> np.ndarray:
    """Truncated generator Q of the M/M/c birth-death chain, states 0..n_max."""
    n = n_max + 1
    Q = np.zeros((n, n))
    for k in range(n):
        if k < n_max:
            Q[k, k + 1] = lam
        if k > 0:
            Q[k, k - 1] = min(k, c) * mu
        Q[k, k] = -Q[k].sum()
    return Q


def stationary(Q: np.ndarray) -> np.ndarray:
    """Solve π Q = 0 with Σ π = 1 (replace one balance equation by the normalization)."""
    n = Q.shape[0]
    A = Q.T.copy()
    A[-1, :] = 1.0
    b = np.zeros(n)
    b[-1] = 1.0
    return np.linalg.solve(A, b)


def time_in_state(arrive: np.ndarray, depart: np.ndarray, t0: float, t1: float, k_max: int) -> np.ndarray:
    """Fraction of [t0, t1] spent with k customers present, k = 0..k_max (last bin: k >= k_max)."""
    times = np.concatenate([arrive, depart])
    steps = np.concatenate([np.ones(len(arrive)), -np.ones(len(depart))])
    order = np.lexsort((-steps, times))          # at equal times, arrival before departure
    times, steps = times[order], steps[order]
    level = np.cumsum(steps)
    # level just before t0, then the piecewise-constant path inside [t0, t1]
    before = times <= t0
    start_level = level[before][-1] if before.any() else 0
    inside = (times > t0) & (times < t1)
    t = np.concatenate([[t0], times[inside], [t1]])
    lv = np.concatenate([[start_level], level[inside]])
    hist = np.zeros(k_max + 1)
    np.add.at(hist, np.minimum(lv.astype(int), k_max), np.diff(t))
    return hist / (t1 - t0)


def compare_closed_form(lam: float, mu: float, c: int, n_max: int) -> pd.DataFrame:
    """π from the generator (numerical) vs the closed form, states 0..n_max."""
    pi_num = stationary(generator(lam, mu, c, n_max))
    pi_closed = mmc_state_probabilities(lam, mu, c, n_max)
    return pd.DataFrame({"k": np.arange(n_max + 1), "pi_ctmc": pi_num, "pi_closed_form": pi_closed,
                         "abs_diff": np.abs(pi_num - pi_closed)})
