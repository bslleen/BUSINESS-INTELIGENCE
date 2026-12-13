"""Analytic model of a baggage carousel (PLAN.md §4.3).

The belt is a closed loop of length L (m) moving at constant speed v (m/s).
Bags are put on it at the loading point, position 0. A bag loaded at time t0
is at position

    x(t) = ((t - t0) * v) mod L

so we never need to simulate the belt step by step: the next time a bag
passes a given position p is computed exactly. This keeps the simulation
discrete-event even though the belt moves continuously (hybrid system, §4.6),
and lets the visualizer draw every bag exactly from (t0, v, L) alone.
"""

from __future__ import annotations

import math
from typing import Iterator

# Relative tolerance (in laps) used when t falls exactly on a pass time
# but floating-point rounding puts it a hair after it.
_EPS = 1e-9


def lap_time(length_m: float, speed_mps: float) -> float:
    """Time (s) for one full turn of the belt."""
    return length_m / speed_mps


def position(t: float, t0: float, speed_mps: float, length_m: float) -> float:
    """Position (m, in [0, L)) at time t of a bag loaded at time t0."""
    return ((t - t0) * speed_mps) % length_m


def next_pass_time(t0: float, p: float, t: float, speed_mps: float, length_m: float) -> float:
    """Earliest time >= t at which a bag loaded at t0 is at position p.

    The bag reaches p for the first time at t0 + p/v, then once every lap
    L/v. If t is before that first pass, the answer is the first pass.
    """
    p = p % length_m
    lap = lap_time(length_m, speed_mps)
    first = t0 + p / speed_mps
    if t <= first:
        return first
    laps_needed = math.ceil((t - first) / lap - _EPS)
    return first + laps_needed * lap


def pass_times(t0: float, p: float, t_from: float, speed_mps: float, length_m: float) -> Iterator[float]:
    """All the times >= t_from at which the bag passes p (an endless iterator)."""
    tp = next_pass_time(t0, p, t_from, speed_mps, length_m)
    lap = lap_time(length_m, speed_mps)
    while True:
        yield tp
        tp += lap
