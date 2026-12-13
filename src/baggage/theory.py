"""Queueing theory used to validate the simulation (course Ch. I "files
d'attente", Ch. II performance evaluation).

Passport control is modeled like the course's bank example: Poisson arrivals
(rate λ), c parallel booths, exponential service (rate μ), one FIFO queue:
an M/M/c queue in Kendall notation.

With a = λ/μ (offered load, in Erlangs) and ρ = a/c < 1 (utilization):

    Erlang B  B(c, a)  : by the stable recursion  B(0) = 1,  B(k) = a B(k-1) / (k + a B(k-1))
    Erlang C  C(c, a) = P(wait > 0) = B / (1 - ρ (1 - B))
    Lq = C ρ / (1 - ρ)          mean number waiting
    Wq = Lq / λ = C / (c μ - λ) mean wait in queue
    W  = Wq + 1/μ               mean time in the system
    L  = λ W = Lq + a           mean number in the system  (Little's law)

Stationary distribution (birth-death chain, births λ, deaths min(k, c) μ):
    π_k = π_0 a^k / k!                    for k <  c
    π_k = π_0 a^k / (c! c^(k-c))          for k >= c
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class MMcResult:
    lam: float          # arrival rate (1/s)
    mu: float           # service rate per server (1/s)
    c: int              # number of servers
    a: float            # offered load λ/μ (Erlang)
    rho: float          # utilization λ/(cμ)
    p0: float           # P(system empty)
    p_wait: float       # Erlang C: P(an arrival has to wait)
    Lq: float           # mean number in queue
    Wq: float           # mean wait in queue (s)
    W: float            # mean time in system (s)
    L: float            # mean number in system

    def as_dict(self) -> dict:
        return asdict(self)


def erlang_b(c: int, a: float) -> float:
    """Blocking probability of M/M/c/c (Erlang B), stable recursion."""
    if c < 0 or a < 0:
        raise ValueError("c and a must be >= 0")
    b = 1.0
    for k in range(1, c + 1):
        b = a * b / (k + a * b)
    return b


def erlang_c(c: int, a: float) -> float:
    """Probability of waiting in M/M/c (Erlang C). Needs a < c."""
    if a >= c:
        raise ValueError(f"unstable queue: offered load a = {a:.3f} >= c = {c}")
    b = erlang_b(c, a)
    rho = a / c
    return b / (1.0 - rho * (1.0 - b))


def mmc(lam: float, mu: float, c: int) -> MMcResult:
    """Steady-state performance of an M/M/c queue."""
    if lam <= 0 or mu <= 0 or c < 1:
        raise ValueError("need lam > 0, mu > 0, c >= 1")
    a = lam / mu
    rho = a / c
    if rho >= 1:
        raise ValueError(f"unstable queue: rho = {rho:.3f} >= 1 (no steady state)")
    p_wait = erlang_c(c, a)
    lq = p_wait * rho / (1.0 - rho)
    wq = lq / lam
    w = wq + 1.0 / mu
    # P0 from the series (fine for the small c used here)
    s = sum(a ** k / math.factorial(k) for k in range(c)) + a ** c / (math.factorial(c) * (1.0 - rho))
    return MMcResult(lam=lam, mu=mu, c=c, a=a, rho=rho, p0=1.0 / s, p_wait=p_wait,
                     Lq=lq, Wq=wq, W=w, L=lam * w)


def mmc_state_probabilities(lam: float, mu: float, c: int, n_max: int) -> np.ndarray:
    """π_0 .. π_{n_max} of the M/M/c birth-death chain (closed form)."""
    r = mmc(lam, mu, c)
    a = r.a
    k = np.arange(n_max + 1)
    log_terms = np.where(
        k < c,
        k * math.log(a) - np.array([math.lgamma(i + 1) for i in k]),
        k * math.log(a) - math.lgamma(c + 1) - (k - c) * math.log(c),
    )
    return r.p0 * np.exp(log_terms)


def arrival_rate_for(rho: float, mu: float, c: int) -> float:
    """λ giving utilization ρ with c servers of rate μ."""
    return rho * c * mu
