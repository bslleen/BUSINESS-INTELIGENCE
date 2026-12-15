"""Experiments: replications, common random numbers, confidence intervals,
paired comparison against the baseline, and one-at-a-time sensitivity sweeps
(PLAN.md §7).

Conventions
-----------
* Terminating simulation: one replication = one flight bank, from on-blocks
  to the last passenger exit. No warm-up.
* Replication r (r = 0, 1, ..., R-1) uses seed = config.seed + r, in EVERY
  scenario. Together with the fixed, per-entity random streams (model.py)
  this gives common random numbers (CRN): replication r of two scenarios
  sees the same passengers, bags, walking times, service times and grab luck.
* 95 % confidence intervals use Student's t with R - 1 degrees of freedom.
* "Is R enough?": relative half-width = half-width / |mean|, target 5 %.
  If it is above the target, the R needed is about R * (rel / target)^2.
* Paired comparison: d_r = scenario_r - baseline_r, CI on mean(d). For a
  "lower is better" KPI the scenario is significantly better when the whole
  CI is below 0, significantly worse when it is above 0.
"""

from __future__ import annotations

import math
import os
import re
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy import stats

from .config import Config, load_config
from .kpis import FLAT_METRICS, compute_kpis, flat_kpis, passenger_table
from .model import simulate

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIDENCE = 0.95
TARGET_REL_HALF_WIDTH = 0.05


# --------------------------------------------------------------------------- #
# Running replications
# --------------------------------------------------------------------------- #

@dataclass
class Replications:
    """R replications of one configuration."""

    name: str
    config: Config
    metrics: pd.DataFrame          # one row per replication (index = seed), one column per flat KPI
    carousel_waits: np.ndarray     # every passenger's carousel wait (min), pooled over replications

    @property
    def reps(self) -> int:
        return len(self.metrics)


def _one_replication(args: tuple[Config, int]) -> tuple[dict, np.ndarray]:
    config, seed = args
    trace = simulate(config, seed=seed)
    k = compute_kpis(trace)
    row = flat_kpis(k)
    row["completed"] = k["completed"]
    waits = passenger_table(trace)["carousel_wait"].dropna().to_numpy() / 60.0
    return row, waits


def _map(func, items: list, jobs: int) -> list:
    if jobs <= 1 or len(items) <= 1:
        return [func(item) for item in items]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        return list(pool.map(func, items, chunksize=max(1, len(items) // (4 * jobs))))


def default_jobs() -> int:
    return max(1, min(8, os.cpu_count() or 1))


def seeds_for(config: Config, reps: int) -> list[int]:
    """Replication r uses seed config.seed + r (the same in every scenario: CRN)."""
    return [config.seed + r for r in range(reps)]


def replicate(config: Config, reps: int, jobs: int = 1, name: str | None = None) -> Replications:
    """Run ``reps`` replications of ``config``. Results do not depend on ``jobs``."""
    if reps < 2:
        raise ValueError("at least 2 replications are needed for a confidence interval")
    seeds = seeds_for(config, reps)
    results = _map(_one_replication, [(config, s) for s in seeds], jobs)
    metrics = pd.DataFrame([row for row, _ in results], index=pd.Index(seeds, name="seed"))
    if not metrics["completed"].all():
        bad = list(metrics.index[~metrics["completed"]])
        raise RuntimeError(f"{config.name}: replications with seeds {bad} hit the horizon before the last exit")
    waits = np.concatenate([w for _, w in results]) if results else np.array([])
    return Replications(name or config.name, config, metrics.drop(columns="completed"), waits)


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #

def t_interval(values: Sequence[float], confidence: float = CONFIDENCE) -> dict:
    """Mean, standard deviation and Student-t confidence interval."""
    x = np.asarray(values, dtype=float)
    x = x[~np.isnan(x)]
    n = len(x)
    if n == 0:
        return {"n": 0, "mean": math.nan, "sd": math.nan, "half_width": math.nan,
                "ci_low": math.nan, "ci_high": math.nan}
    mean = float(x.mean())
    if n < 2:
        return {"n": 1, "mean": mean, "sd": math.nan, "half_width": math.nan, "ci_low": math.nan, "ci_high": math.nan}
    sd = float(x.std(ddof=1))
    hw = float(stats.t.ppf(0.5 + confidence / 2, df=n - 1) * sd / math.sqrt(n))
    return {"n": n, "mean": mean, "sd": sd, "half_width": hw, "ci_low": mean - hw, "ci_high": mean + hw}


def reps_needed(n: int, rel_half_width: float, target: float = TARGET_REL_HALF_WIDTH) -> int:
    """Replications needed to bring the relative half-width down to ``target``
    (half-width shrinks like 1/sqrt(R))."""
    if math.isnan(rel_half_width) or rel_half_width <= target:
        return n
    return int(math.ceil(n * (rel_half_width / target) ** 2))


def summarize(reps: Replications, metrics: Sequence[str] | None = None,
              target: float = TARGET_REL_HALF_WIDTH) -> pd.DataFrame:
    """One row per metric: mean, sd, 95 % CI, relative half-width, R needed."""
    rows = {}
    for m in metrics or reps.metrics.columns:
        ci = t_interval(reps.metrics[m])
        rel = ci["half_width"] / abs(ci["mean"]) if ci["mean"] not in (0, 0.0) and not math.isnan(ci["mean"]) else math.nan
        rows[m] = {**ci, "rel_half_width": rel, "reps_needed": reps_needed(ci["n"], rel, target),
                   "enough_reps": bool(math.isnan(rel) or rel <= target)}
    return pd.DataFrame.from_dict(rows, orient="index")


def paired_difference(scenario: Replications, baseline: Replications,
                      metrics: Sequence[str] | None = None) -> pd.DataFrame:
    """Paired differences scenario - baseline, replication by replication (same seeds)."""
    common = scenario.metrics.index.intersection(baseline.metrics.index)
    if len(common) < 2:
        raise ValueError("the two experiments share fewer than 2 seeds; pairing needs common seeds")
    rows = {}
    for m in metrics or scenario.metrics.columns:
        d = scenario.metrics.loc[common, m] - baseline.metrics.loc[common, m]
        ci = t_interval(d)
        direction = FLAT_METRICS.get(m, (m, None))[1]
        if math.isnan(ci["ci_low"]) or (ci["ci_low"] <= 0 <= ci["ci_high"]):
            verdict = "no significant difference"
        elif direction is None:
            verdict = "significantly higher" if ci["ci_low"] > 0 else "significantly lower"
        else:
            lower_is_better = direction == "lower"
            improved = (ci["ci_high"] < 0) if lower_is_better else (ci["ci_low"] > 0)
            verdict = "significantly better" if improved else "significantly worse"
        rows[m] = {**{f"diff_{k}": v for k, v in ci.items() if k != "n"}, "n_pairs": ci["n"], "verdict": verdict}
    return pd.DataFrame.from_dict(rows, orient="index")


def representative_seed(scenario: Replications, baseline: Replications,
                        metric: str = "carousel_wait_mean") -> dict:
    """The replication whose paired difference is closest to the mean difference (ties: lowest seed).

    Used to choose which run to show in a video: a single run picked this way looks like the average.
    It is an illustration only; conclusions always come from all the replications."""
    d = (scenario.metrics[metric] - baseline.metrics[metric]).dropna().sort_index()
    if d.empty:
        raise ValueError("the two experiments share no seed")
    seed = int((d - d.mean()).abs().idxmin())
    return {"seed": seed, "diff": float(d.loc[seed]), "mean_diff": float(d.mean()), "n": len(d)}


# --------------------------------------------------------------------------- #
# Changing one parameter (sensitivity sweeps)
# --------------------------------------------------------------------------- #

_TOKEN = re.compile(r"^([A-Za-z_]\w*)(?:\[(\*|\d+)\])?$")


def set_param(data: dict, path: str, value: Any) -> None:
    """Set a value in a config dict, in place.

    Paths: ``ramp.agents``, ``flights[1].on_blocks_min`` (list index),
    ``carousels[*].speed_mps`` (every element of a list).
    """
    parts = path.split(".")
    targets = [data]
    for i, part in enumerate(parts):
        match = _TOKEN.match(part)
        if not match:
            raise ValueError(f"bad parameter path {path!r} at {part!r}")
        key, index = match.groups()
        last = i == len(parts) - 1
        next_targets = []
        for target in targets:
            if key not in target:
                raise KeyError(f"{path!r}: no key {key!r}")
            if index is None:
                if last:
                    target[key] = value
                else:
                    next_targets.append(target[key])
            else:
                items = target[key]
                if not isinstance(items, list):
                    raise ValueError(f"{path!r}: {key!r} is not a list")
                chosen = range(len(items)) if index == "*" else [int(index)]
                for j in chosen:
                    if j >= len(items):
                        raise IndexError(f"{path!r}: {key} has only {len(items)} element(s)")
                    if last:
                        items[j] = value
                    else:
                        next_targets.append(items[j])
        targets = next_targets


def with_param(config: Config, path: str, value: Any) -> Config:
    """A copy of ``config`` with one parameter changed (validated again)."""
    data = config.to_dict()
    set_param(data, path, value)
    return Config.model_validate(data)


def sweep_runs(config: Config, path: str, values: Sequence[Any], reps: int, jobs: int = 1) -> dict[Any, Replications]:
    """One-at-a-time sweep: for each value, R replications (same seeds: CRN)."""
    return {value: replicate(with_param(config, path, value), reps, jobs=jobs, name=f"{path}={value}")
            for value in values}


def sweep_summary(config_name: str, path: str, runs: dict[Any, Replications]) -> pd.DataFrame:
    """One row per (value, metric) with the mean and 95 % CI."""
    rows = []
    for value, r in runs.items():
        s = summarize(r)
        s.insert(0, "value", value)
        rows.append(s.rename_axis("metric").reset_index())
    out = pd.concat(rows, ignore_index=True)
    out.insert(0, "param", path)
    out.insert(0, "config", config_name)
    return out


def sweep_replications(config_name: str, path: str, runs: dict[Any, Replications]) -> pd.DataFrame:
    """Every replication of a sweep, one row per (value, seed)."""
    parts = []
    for value, r in runs.items():
        part = r.metrics.reset_index()
        part.insert(0, "value", value)
        parts.append(part)
    out = pd.concat(parts, ignore_index=True)
    out.insert(0, "param", path)
    out.insert(0, "config", config_name)
    return out


def sweep(config: Config, path: str, values: Sequence[Any], reps: int, jobs: int = 1) -> pd.DataFrame:
    """Sweep and summarize: one row per (value, metric) with the mean and 95 % CI."""
    return sweep_summary(config.name, path, sweep_runs(config, path, values, reps, jobs))


# Sensitivity presets from PLAN.md §7 (+ the gap between the two flights).
SCENARIOS_DIR = PROJECT_ROOT / "configs" / "scenarios"
BASELINE_PATH = PROJECT_ROOT / "configs" / "baseline.yaml"
FLIGHT_GAPS = [0, 3, 5, 6, 7, 8, 9, 10, 15]   # min; 6-9 locate the second-carousel cut-off to the minute
SWEEP_PRESETS: dict[str, list[tuple[Path, str, list]]] = {
    "agents": [(BASELINE_PATH, "ramp.agents", [2, 3, 4, 5, 6])],
    "cart_capacity": [(BASELINE_PATH, "carts.capacity", [20, 30, 40, 50, 60])],
    "booths": [(BASELINE_PATH, "passport.booths", [2, 3, 4, 5, 6, 7, 8])],
    "belt_speed": [(BASELINE_PATH, "carousels[*].speed_mps", [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60])],
    "flight_gap": [
        (SCENARIOS_DIR / "s4_two_flights_same_belt.yaml", "flights[1].on_blocks_min", FLIGHT_GAPS),
        (SCENARIOS_DIR / "s5_two_flights_two_belts.yaml", "flights[1].on_blocks_min", FLIGHT_GAPS),
    ],
}


def run_preset(name: str, reps: int, jobs: int = 1) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run a preset. Returns (summary: one row per config/value/metric,
    replications: one row per config/value/seed)."""
    if name not in SWEEP_PRESETS:
        raise KeyError(f"unknown preset {name!r}; choose from {', '.join(SWEEP_PRESETS)}")
    summaries, raws = [], []
    for path, param, values in SWEEP_PRESETS[name]:
        cfg = load_config(path)
        runs = sweep_runs(cfg, param, values, reps, jobs)
        summaries.append(sweep_summary(cfg.name, param, runs))
        raws.append(sweep_replications(cfg.name, param, runs))
    summary, raw = pd.concat(summaries, ignore_index=True), pd.concat(raws, ignore_index=True)
    summary.insert(0, "preset", name)
    raw.insert(0, "preset", name)
    return summary, raw


def replications_from_frame(name: str, frame: pd.DataFrame) -> Replications:
    """Rebuild a Replications object (metrics only) from saved CSV rows indexed by seed."""
    metrics = frame.set_index("seed")[[c for c in frame.columns if c in FLAT_METRICS]]
    return Replications(name, None, metrics, np.array([]))
