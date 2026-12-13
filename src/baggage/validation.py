"""Phase 4: validation (PLAN.md §8).

1. M/M/c sub-model vs Erlang C.
   A long passport-only sub-model: Poisson arrivals (rate λ), c booths,
   exponential service (rate μ). It uses the same SimPy resource as the main
   model and the project's own samplers (``exp(mean)`` by inverse transform).
   Unlike the main model (one flight bank: a terminating, non-stationary
   simulation), this one runs long enough to reach steady state, so the
   formulas of ``theory.py`` apply. Steady-state estimation: R independent
   replications, the first ``warmup`` customers of each are deleted
   (initial-transient bias: the queue starts empty), 95 % t-intervals.

2. Little's law, L = λ W, on the traces of the MAIN model.
   For a finite run where every customer enters and leaves inside the
   observation window, Little's law holds exactly on each sample path:
   (time-average number present) x (window) = sum of the individual times.
   L is taken from the KPI code (time-average of a counter), W from the
   individual timestamps, so agreement checks that the two computations are
   consistent: passport queue, passport hall (queue + booths), carousel area.

3. Face validity: first and last bag vs the reference targets.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import simpy

from .config import Config, load_config
from .distributions import RandomStreams, parse_distribution
from .experiment import BASELINE_PATH, SCENARIOS_DIR, _map, t_interval
from .kpis import compute_kpis, flat_kpis, level_stats, passenger_table
from .model import simulate
from .theory import arrival_rate_for, mmc

MMC_METRICS = {           # metric -> (label, unit)
    "Wq": ("Mean wait in queue Wq", "s"),
    "W": ("Mean time in system W", "s"),
    "Lq": ("Mean number in queue Lq", "pax"),
    "L": ("Mean number in system L", "pax"),
    "p_wait": ("P(wait > 0) (Erlang C)", ""),
}


# --------------------------------------------------------------------------- #
# 1. M/M/c sub-model
# --------------------------------------------------------------------------- #

def _overlap_time(start: np.ndarray, end: np.ndarray, t0: float, t1: float) -> float:
    """Sum over customers of the time their [start, end] interval spends inside [t0, t1]."""
    return float(np.clip(np.minimum(end, t1) - np.maximum(start, t0), 0, None).sum())


def mmc_submodel(lam: float, mu: float, c: int, n_customers: int, warmup: int, seed: int,
                 state_kmax: int | None = None) -> dict:
    """One replication of the passport-only M/M/c sub-model; steady-state estimates.

    With ``state_kmax``, also returns ``time_in_state``: the fraction of the
    observation window spent with k customers present, k = 0..state_kmax
    (used by the Markov-chain check, formal/markov.py)."""
    if not 0 <= warmup < n_customers - 1:
        raise ValueError("need 0 <= warmup < n_customers - 1")
    streams = RandomStreams(seed)
    arrival_rng, service_rng = streams["mmc.arrivals"], streams["mmc.service"]
    interarrival = parse_distribution(f"exp({1 / lam})")
    service = parse_distribution(f"exp({1 / mu})")

    env = simpy.Environment()
    booths = simpy.Resource(env, capacity=c)
    arrive, start, depart = (np.empty(n_customers) for _ in range(3))

    def customer(i: int):
        arrive[i] = env.now
        with booths.request() as request:
            yield request
            start[i] = env.now
            yield env.timeout(service.sample(service_rng))
        depart[i] = env.now

    def source():
        for i in range(n_customers):
            env.process(customer(i))
            yield env.timeout(interarrival.sample(arrival_rng))

    env.process(source())
    env.run()

    keep = slice(warmup, None)
    t0, t1 = arrive[warmup], arrive[-1]
    span = t1 - t0
    wait = start - arrive
    n_in_window = int(((arrive >= t0) & (arrive < t1)).sum())
    result = {
        "seed": seed,
        "Wq": float(wait[keep].mean()),
        "W": float((depart - arrive)[keep].mean()),
        "p_wait": float((wait[keep] > 1e-9).mean()),
        "Lq": _overlap_time(arrive, start, t0, t1) / span,
        "L": _overlap_time(arrive, depart, t0, t1) / span,
        "lam_hat": n_in_window / span,
    }
    if state_kmax is not None:
        from .formal.markov import time_in_state

        result["time_in_state"] = time_in_state(arrive, depart, t0, t1, state_kmax)
    return result


def _submodel_job(args):
    rho, lam, mu, c, n, warmup, seed = args
    return {"rho": rho, **mmc_submodel(lam, mu, c, n, warmup, seed)}


def mmc_validation(rhos: Sequence[float], mu: float, c: int, reps: int, n_customers: int, warmup: int,
                   jobs: int = 1, first_seed: int = 1) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (table: one row per rho x metric, raw: one row per replication)."""
    jobs_args = [(rho, arrival_rate_for(rho, mu, c), mu, c, n_customers, warmup, first_seed + r)
                 for rho in rhos for r in range(reps)]
    raw = pd.DataFrame(_map(_submodel_job, jobs_args, jobs))
    rows = []
    for rho in rhos:
        theory = mmc(arrival_rate_for(rho, mu, c), mu, c)
        part = raw[raw["rho"] == rho]
        for m in MMC_METRICS:
            ci = t_interval(part[m])
            th = getattr(theory, m)
            rows.append({
                "rho": rho, "c": c, "mean_service_s": 1 / mu, "metric": m,
                "theory": th, "sim_mean": ci["mean"], "half_width": ci["half_width"],
                "ci_low": ci["ci_low"], "ci_high": ci["ci_high"],
                "rel_error": (ci["mean"] - th) / th if th else math.nan,
                "theory_in_ci": bool(ci["ci_low"] <= th <= ci["ci_high"]),
                "z": (ci["mean"] - th) / (ci["sd"] / math.sqrt(ci["n"])) if ci["sd"] > 0 else math.nan,
                "reps": ci["n"],
            })
    return pd.DataFrame(rows), raw


# --------------------------------------------------------------------------- #
# 2 + 3. Little's law and face validity on the main model
# --------------------------------------------------------------------------- #

LITTLE_AREAS = {
    "passport_queue": ("Passport queue", "arrive_passport_queue", "start_passport"),
    "passport_hall": ("Passport hall (queue + booths)", "arrive_passport_queue", "end_passport"),
    "carousel_area": ("Carousel waiting area", "arrive_carousel", "exit"),
}


def little_check(trace) -> list[dict]:
    """L (time-average counter) vs λ W (individual times) for each area of one trace."""
    pax = passenger_table(trace)
    ev = trace.of("pax")
    rows = []
    for key, (label, enter, leave) in LITTLE_AREAS.items():
        inside = pax[[enter, leave]].dropna()
        if inside.empty:
            continue
        sojourn = inside[leave] - inside[enter]
        t0, t1 = inside[enter].min(), inside[leave].max()
        lam = len(inside) / (t1 - t0)
        # L from the KPI code's counter (kpis.level_stats, unrounded), in trace order
        sel = ev[ev["event"].isin([enter, leave]) & ev["id"].isin(inside.index)]
        L = level_stats(sel["t"], sel["event"].map({enter: 1, leave: -1}))["average"]
        lw = lam * sojourn.mean()
        rows.append({"area": key, "label": label, "n": len(inside), "window_min": (t1 - t0) / 60,
                     "lambda_per_min": lam * 60, "W_min": sojourn.mean() / 60, "L": L, "lambda_W": lw,
                     "rel_error": abs(L - lw) / lw if lw else 0.0})
    return rows


def _model_job(args):
    from .verification import trace_invariants

    config, seed = args
    trace = simulate(config, seed=seed)
    flat = flat_kpis(compute_kpis(trace))
    rows = [{"scenario": config.name, "seed": seed, **r} for r in little_check(trace)]
    face = {"scenario": config.name, "seed": seed, "first_bag": flat["first_bag"], "last_bag": flat["last_bag"]}
    inv = {"scenario": config.name, "seed": seed, **trace_invariants(trace)}
    return rows, face, inv


def model_checks(configs: Sequence[Config], reps: int, jobs: int = 1
                 ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Little's law, first/last bag and trace invariants for every (config, replication)."""
    args = [(cfg, cfg.seed + r) for cfg in configs for r in range(reps)]
    results = _map(_model_job, args, jobs)
    little = pd.DataFrame([row for rows, _, _ in results for row in rows])
    face = pd.DataFrame([f for _, f, _ in results])
    invariants = pd.DataFrame([i for _, _, i in results])
    return little, face, invariants


def face_validity_table(face: pd.DataFrame, config: Config) -> pd.DataFrame:
    t = config.targets
    rows = []
    for scen, part in face.groupby("scenario", sort=False):
        for key, target in (("first_bag", t.first_bag_min), ("last_bag", t.last_bag_min)):
            ci = t_interval(part[key])
            rows.append({"scenario": scen, "KPI": key, "mean_min": ci["mean"], "half_width": ci["half_width"],
                         "min": part[key].min(), "max": part[key].max(), "reference_target_min": target,
                         "pct_reps_within_target": 100 * float((part[key] <= target).mean())})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Everything, with outputs
# --------------------------------------------------------------------------- #

@dataclass
class ValidationResult:
    deterministic: pd.DataFrame
    invariants: pd.DataFrame
    little: pd.DataFrame
    mmc_table: pd.DataFrame
    mmc_raw: pd.DataFrame
    face: pd.DataFrame
    files: list

    @property
    def all_verification_passed(self) -> bool:
        checks = self.invariants.drop(columns=["scenario", "seed"])
        return bool(self.deterministic["ok"].all() and checks.to_numpy().all()
                    and (self.little["rel_error"] < 1e-12).all())


def _fmt(x: float, digits: int = 3) -> str:
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{digits}f}"


def report_markdown(v: ValidationResult, reps: int, n_customers: int, warmup: int) -> str:
    from .comparison import markdown

    # --- Vérification ------------------------------------------------------
    det = v.deterministic
    det_md = pd.DataFrame({
        "check": det["check"], "by hand": det["how (by hand)"],
        "expected": det["expected"].map(lambda x: f"{x:g}" if float(x).is_integer() else f"{x:.4f}"),
        "simulated": det["simulated"].map(lambda x: f"{x:g}" if float(x).is_integer() else f"{x:.4f}"),
        "ok": det["ok"].map(lambda b: "yes" if b else "**NO**"),
    }).set_index("check")

    inv = v.invariants
    check_cols = [c for c in inv.columns if c not in ("scenario", "seed")]
    inv_rows = {}
    for scen, part in inv.groupby("scenario", sort=False):
        inv_rows[scen] = {c: f"{int(part[c].sum())}/{len(part)}" for c in check_cols}
    inv_md = pd.DataFrame.from_dict(inv_rows, orient="index").rename_axis("scenario")
    n_runs = len(inv)
    n_ok = int(inv[check_cols].all(axis=1).sum())

    lt = v.little.groupby(["scenario", "label"], sort=False).agg(
        reps=("seed", "nunique"), L=("L", "mean"), lambda_W=("lambda_W", "mean"),
        max_rel_error=("rel_error", "max")).reset_index()
    little_md = pd.DataFrame({
        "scenario": lt["scenario"], "area": lt["label"], "replications": lt["reps"],
        "mean L": lt["L"].map(_fmt), "mean λW": lt["lambda_W"].map(_fmt),
        "max |L − λW| / λW": lt["max_rel_error"].map(lambda e: f"{e:.1e}"),
    }).set_index("scenario")

    # --- Validation --------------------------------------------------------
    mt = v.mmc_table.copy()
    mmc_md = pd.DataFrame({
        "ρ": mt["rho"].map(lambda r: f"{r:.2f}"),
        "metric": mt["metric"].map(lambda m: f"{MMC_METRICS[m][0]} ({MMC_METRICS[m][1]})" if MMC_METRICS[m][1]
                                   else MMC_METRICS[m][0]),
        "theory": mt["theory"].map(_fmt),
        "simulation (mean ± 95 % CI)": [f"{_fmt(m)} ± {_fmt(h)}" for m, h in zip(mt["sim_mean"], mt["half_width"])],
        "rel. error": mt["rel_error"].map(lambda e: f"{100 * e:+.2f} %"),
        "theory in CI": mt["theory_in_ci"].map(lambda b: "yes" if b else "**no**"),
    }).set_index("ρ")
    n_in = int(mt["theory_in_ci"].sum())

    fv = v.face
    face_md = pd.DataFrame({
        "scenario": fv["scenario"], "KPI": fv["KPI"].map({"first_bag": "first bag", "last_bag": "last bag"}),
        "mean ± 95 % CI (min)": [f"{m:.2f} ± {h:.2f}" for m, h in zip(fv["mean_min"], fv["half_width"])],
        "range (min)": [f"{a:.1f} – {b:.1f}" for a, b in zip(fv["min"], fv["max"])],
        "reference target (min)": fv["reference_target_min"].map(lambda x: f"≤ {x:g}"),
        "% of replications within": fv["pct_reps_within_target"].map(lambda x: f"{x:.0f} %"),
    }).set_index("scenario")

    c = int(mt["c"].iloc[0])
    return "\n".join([
        "# Vérification et validation (Phase 4)\n",
        "Two different questions (course Ch. III):\n",
        "- **Vérification**: *is the model built right?* Does the program do what the conceptual model says? "
        "Checked against hand calculations, invariants and internal consistency. It says nothing about the "
        "real airport.",
        "- **Validation**: *is it the right model?* Does it behave like the real system, or like an independent "
        "reference (queueing theory, observed service levels)?\n",
        "# Part 1: Vérification\n",
        "## 1.1 Deterministic case, computed by hand\n",
        "Every duration is constant and the grab probability is 1, so the whole timeline can be computed on paper "
        "(2 passengers, 1 bag each, one of every resource, belt 100 m at 1 m/s, both passengers 30 m from the "
        "loading point). The simulation must reproduce it exactly (tolerance 1e-9 s).\n",
        markdown(det_md),
        f"\n**{int(det['ok'].sum())}/{len(det)} checks exact.**\n",
        "## 1.2 Conservation, ordering and state machines on every run\n",
        f"Each cell counts the runs that satisfy the check ({reps} replications per scenario). "
        "Conservation: every bag is picked exactly once and by its owner, every passenger exits exactly once, "
        "at the time of their last bag. Ordering: the trace is chronological and every row is a legal step of "
        "its entity's state machine (passenger, bag, cart, flight, loader; see formal/fsm.py), which also "
        "checks the order of each entity's events. Capacity: the belt never holds more bags than its capacity.\n",
        markdown(inv_md),
        f"\n**{n_ok}/{n_runs} runs pass every check.**\n",
        "## 1.3 Little's law (L = λW), a consistency check\n",
        "L is the time-average number of passengers present, computed by the KPI code from a counter "
        "(+1 when someone enters, −1 when they leave); λ is the number of passengers divided by the observation "
        "window, and W the mean of the individual times (leave − enter), computed from each passenger's own "
        "timestamps.\n",
        "**Why this is verification, not validation.** In a finite run where every passenger enters and leaves "
        "inside the observation window [T0, T1], Little's law is an exact identity: both sides equal "
        "(1 / (T1 − T0)) × Σ (time spent by each passenger), whatever the arrival process, the service times or "
        "the queue discipline. It therefore cannot tell whether the model resembles the real airport, since it "
        "would hold for any model. What it does test is that two independent computations in *our* code, a "
        "time-averaged counter and a sum of individual durations, agree. A bug in one of them (an event "
        "recorded twice, a missing exit, a wrong window) would break the equality. The errors below are pure "
        "floating-point rounding (about 1e-16).\n",
        markdown(little_md),
        "\n# Part 2: Validation\n",
        "## 2.1 Passport control vs M/M/c (Erlang C)\n",
        f"Passport-only sub-model: Poisson arrivals, c = {c} booths, exponential service with mean "
        f"{mt['mean_service_s'].iloc[0]:g} s (the baseline's), arrival rate set for each utilization ρ. "
        f"{reps} independent replications × {n_customers} customers, the first {warmup} deleted (warm-up). "
        f"Queueing theory is an independent reference: the formulas come from the M/M/c model, not from our "
        f"code. Theory falls inside the 95 % CI of the simulation in **{n_in} of {len(mt)}** checks "
        f"(with 95 % intervals about 1 in 20 is expected to miss by chance).\n",
        markdown(mmc_md),
        "\n## 2.2 Face validity: first and last bag\n",
        "Compared with reference service targets for a narrow-body (typical industry values, not official "
        "standards).\n",
        markdown(face_md),
    ]) + "\n"


def run_validation(reps: int, n_customers: int, warmup: int, jobs: int, out_dir: Path, fig_dir: Path | None,
                   rhos: Sequence[float] = (0.5, 0.7, 0.9), scenarios: Sequence[Path] | None = None,
                   log=print) -> ValidationResult:
    from . import figures
    from .verification import deterministic_case

    base = load_config(BASELINE_PATH)
    log("Vérification: deterministic case")
    det = deterministic_case()

    paths = scenarios or [BASELINE_PATH, *sorted(SCENARIOS_DIR.glob("*.yaml"))]
    configs = [load_config(p) for p in paths]
    log(f"Vérification: invariants, state machines, Little's law on {len(configs)} scenarios x {reps} reps")
    little, face_raw, invariants = model_checks(configs, reps, jobs)
    face = face_validity_table(face_raw[face_raw["scenario"] == "baseline"], base)

    mu, c = 1.0 / base.passport.service.mean, base.passport.booths
    log(f"Validation: M/M/{c} sub-model, rho = {list(rhos)}, {reps} reps x {n_customers} customers")
    table, raw = mmc_validation(rhos, mu, c, reps, n_customers, warmup, jobs)

    out_dir.mkdir(parents=True, exist_ok=True)
    det.to_csv(out_dir / "deterministic_case.csv", index=False)
    invariants.to_csv(out_dir / "trace_invariants.csv", index=False)
    table.to_csv(out_dir / "mmc_vs_erlang_c.csv", index=False)
    raw.to_csv(out_dir / "mmc_replications.csv", index=False)
    little.to_csv(out_dir / "little_law.csv", index=False)
    face.to_csv(out_dir / "face_validity.csv", index=False)
    result = ValidationResult(det, invariants, little, table, raw, face, [])
    (out_dir / "validation.md").write_text(report_markdown(result, reps, n_customers, warmup), encoding="utf-8")
    files = [out_dir / f for f in ("validation.md", "deterministic_case.csv", "trace_invariants.csv",
                                   "little_law.csv", "mmc_vs_erlang_c.csv", "mmc_replications.csv",
                                   "face_validity.csv")]
    if fig_dir is not None:
        files.append(figures.validation_mmc(table, fig_dir / "validation_mmc.png", base.lang))
        files.append(figures.validation_little(little, fig_dir / "validation_little.png", base.lang))
    result.files = files
    return result
