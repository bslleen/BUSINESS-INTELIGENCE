"""`baggage compare` and `baggage sweep`: run the experiments, print the tables,
save CSV files and the report figures.

Scenarios have a ``kind`` (set in each scenario file):

* policy  - an operational lever (s1 agents, s2 carts, s3 priority, s6 booths).
            Compared with the baseline WITH a better / worse verdict.
* stress  - more demand or worse conditions (s4, s5, s7, s8). Their difference
            from the baseline is shown with its CI, but WITHOUT a verdict:
            "worse than the baseline" is the expected effect, not a finding.

Extra pairs (``REFERENCE_PAIRS``) compare two scenarios with the same demand,
with a verdict: s5 vs s4 = one vs two carousels.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import pandas as pd

from . import figures
from .config import load_config
from .experiment import (
    BASELINE_PATH,
    SWEEP_PRESETS,
    TARGET_REL_HALF_WIDTH,
    Replications,
    paired_difference,
    replicate,
    run_preset,
    summarize,
    sweep,
)
from .kpis import FLAT_METRICS

# (scenario, reference, label): same demand, so a verdict makes sense.
REFERENCE_PAIRS = [("s5_two_flights_two_belts", "s4_two_flights_same_belt", "s5 vs s4")]

# Rows of the main comparison tables, in order.
TABLE_METRICS = [
    "carousel_wait_mean", "carousel_wait_p95", "pct_wait_over_5", "pct_wait_over_10",
    "passport_wait_mean", "total_time_mean", "total_time_p95", "bag_wait_share",
    "first_bag", "last_bag", "last_exit",
    "belt_full_blocking", "peak_bags_on_belt", "peak_crowd",
    "util_agents", "util_carts", "util_loaders", "util_booths",
    "active_util_agents", "active_util_carts", "active_util_loaders", "active_util_booths",
]
PAIRED_METRICS = ["carousel_wait_mean", "pct_wait_over_10", "passport_wait_mean", "total_time_mean",
                  "last_bag", "belt_full_blocking", "peak_crowd"]
PRIORITY_METRICS = ["prio_carousel_wait_mean", "nonprio_carousel_wait_mean",
                    "prio_total_time_mean", "nonprio_total_time_mean"]
SYMBOL = {"significantly better": "✓ better", "significantly worse": "✗ worse",
          "no significant difference": "n.s.", "significantly higher": "↑ higher", "significantly lower": "↓ lower"}


@dataclass
class Comparison:
    label: str               # e.g. "s1 - s0", "s5 vs s4"
    scenario: str
    reference: str
    group: str               # "policy" | "stress" | "pair"
    diff: pd.DataFrame       # output of paired_difference

    @property
    def show_verdict(self) -> bool:
        return self.group in ("policy", "pair")


def short(name: str) -> str:
    return "s0" if name == "baseline" else name.split("_")[0]


def _cell(mean: float, hw: float, digits: int = 2) -> str:
    if math.isnan(mean):
        return "-"
    if math.isnan(hw) or hw == 0:
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f} ± {hw:.{digits}f}"


def diff_cell(d: pd.DataFrame, metric: str, verdict: bool, digits: int = 2) -> str:
    row = d.loc[metric]
    text = (f"{row['diff_mean']:+.{digits}f} [{row['diff_ci_low']:+.{digits}f}, "
            f"{row['diff_ci_high']:+.{digits}f}]")
    return f"{text} {SYMBOL[row['verdict']]}" if verdict else text


def markdown(df: pd.DataFrame) -> str:
    """A plain markdown table (no extra dependency)."""
    header = "| " + " | ".join([df.index.name or ""] + [str(c) for c in df.columns]) + " |"
    sep = "|" + "|".join([":--"] + ["--:"] * len(df.columns)) + "|"
    rows = ["| " + " | ".join([str(i)] + [str(v) for v in r]) + " |" for i, r in zip(df.index, df.to_numpy())]
    return "\n".join([header, sep, *rows])


def groups(results: dict[str, Replications]) -> dict[str, list[str]]:
    out = {"policy": [], "stress": []}
    for name, r in results.items():
        if name == "baseline":
            continue
        if r.config.kind is None:
            raise ValueError(f"scenario {name} has no 'kind' (policy or stress) in its file")
        out[r.config.kind].append(name)
    return out


def build_comparisons(results: dict[str, Replications]) -> list[Comparison]:
    base = results["baseline"]
    comps = []
    for group, names in groups(results).items():
        for n in names:
            comps.append(Comparison(f"{short(n)} - s0", n, "baseline", group, paired_difference(results[n], base)))
    for scen, ref, label in REFERENCE_PAIRS:
        if scen in results and ref in results:
            comps.append(Comparison(label, scen, ref, "pair", paired_difference(results[scen], results[ref])))
    return comps


def comparison_tables(results: dict[str, Replications]) -> dict:
    summaries = {n: summarize(r) for n, r in results.items()}
    grp = groups(results)
    comps = build_comparisons(results)

    def kpi_table(names):
        return pd.DataFrame({
            short(n): [_cell(summaries[n].loc[m, "mean"], summaries[n].loc[m, "half_width"],
                             1 if m.startswith(("util", "active", "pct", "bag", "peak")) else 2)
                       for m in TABLE_METRICS]
            for n in ["baseline", *names]
        }, index=pd.Index([FLAT_METRICS[m][0] for m in TABLE_METRICS], name="KPI (mean ± 95 % CI half-width)"))

    def paired_table(group):
        chosen = [c for c in comps if c.group == group]
        return pd.DataFrame({
            FLAT_METRICS[m][0]: [diff_cell(c.diff, m, c.show_verdict) for c in chosen] for m in PAIRED_METRICS
        }, index=pd.Index([c.label for c in chosen], name="paired difference (95 % CI)"))

    reps = pd.DataFrame({
        "R": [r.reps for r in results.values()],
        "carousel wait: rel. half-width": [f"{100 * s.loc['carousel_wait_mean', 'rel_half_width']:.1f} %" for s in summaries.values()],
        "R needed (5 %)": [int(s.loc["carousel_wait_mean", "reps_needed"]) for s in summaries.values()],
        "total time: rel. half-width": [f"{100 * s.loc['total_time_mean', 'rel_half_width']:.1f} %" for s in summaries.values()],
        "R needed (5 %) ": [int(s.loc["total_time_mean", "reps_needed"]) for s in summaries.values()],
    }, index=pd.Index([short(n) for n in results], name="scenario"))

    priority = pd.DataFrame({
        FLAT_METRICS[m][0]: [_cell(summaries[n].loc[m, "mean"], summaries[n].loc[m, "half_width"]) for n in results]
        for m in PRIORITY_METRICS
    }, index=pd.Index([short(n) for n in results], name="scenario"))
    if "s3_priority_first" in results:
        d = paired_difference(results["s3_priority_first"], results["baseline"], PRIORITY_METRICS)
        priority.loc["s3 - s0"] = [diff_cell(d, m, verdict=True) for m in PRIORITY_METRICS]

    return {
        "summaries": summaries, "comparisons": comps,
        "kpis_policy": kpi_table(grp["policy"]), "kpis_stress": kpi_table(grp["stress"]),
        "paired_policy": paired_table("policy"), "paired_pair": paired_table("pair"),
        "paired_stress": paired_table("stress"), "priority": priority, "reps": reps,
    }


TABLE_TITLES = [
    ("kpis_policy", "Policy scenarios: KPIs (mean ± 95 % CI half-width)"),
    ("paired_policy", "Policy scenarios vs baseline: paired difference, same seeds (95 % CI)"),
    ("paired_pair", "Same demand, one vs two carousels: s5 - s4, paired (95 % CI)"),
    ("kpis_stress", "Stress scenarios: KPIs (mean ± 95 % CI half-width)"),
    ("paired_stress", "Stress scenarios vs baseline: paired difference (95 % CI; no verdict, the change is imposed)"),
    ("priority", "Priority vs non-priority passengers"),
    ("reps", "Are the replications enough? (target: relative half-width <= 5 %)"),
]


def run_compare(paths: Sequence[str | Path], reps: int, jobs: int, out_dir: Path, fig_dir: Path | None,
                baseline: Path = BASELINE_PATH, log=print) -> dict:
    configs = {}
    for path in [baseline, *paths]:
        cfg = load_config(path)
        configs.setdefault(cfg.name, cfg)          # the baseline once, even if listed again
    if "baseline" not in configs:
        raise ValueError(f"the baseline config {baseline} must be named 'baseline'")
    missing = [n for n, c in configs.items() if n != "baseline" and c.kind is None]
    if missing:
        raise ValueError(f"set 'kind: policy' or 'kind: stress' in: {', '.join(missing)}")
    first = configs["baseline"].seed
    log(f"{len(configs)} scenarios x {reps} replications (seeds {first}..{first + reps - 1}, the same in every "
        f"scenario: common random numbers), {jobs} process(es)")

    results: dict[str, Replications] = {}
    for name, cfg in configs.items():
        results[name] = replicate(cfg, reps, jobs=jobs)
        log(f"  done {name}")

    tables = comparison_tables(results)

    out_dir.mkdir(parents=True, exist_ok=True)
    pd.concat({n: r.metrics for n, r in results.items()}, names=["scenario"]).to_csv(out_dir / "replications.csv")
    pd.concat(tables["summaries"], names=["scenario", "metric"]).to_csv(out_dir / "summary.csv")
    paired = pd.concat({(c.label, c.group): c.diff for c in tables["comparisons"]}, names=["comparison", "group", "metric"])
    paired.to_csv(out_dir / "paired.csv")
    md = [f"# Scenario comparison ({reps} replications, common random numbers)\n"]
    for key, title in TABLE_TITLES:
        md += [f"\n## {title}\n", markdown(tables[key])]
    (out_dir / "comparison.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    saved = []
    if fig_dir is not None:
        lang = configs["baseline"].lang
        grp = groups(results)
        for g in ("policy", "stress"):
            names = ["baseline", *grp[g]]
            saved.append(figures.compare_means({n: tables["summaries"][n] for n in names},
                                               fig_dir / f"compare_means_{g}.png", lang))
        saved.append(figures.compare_paired([c for c in tables["comparisons"] if c.show_verdict],
                                            fig_dir / "compare_paired_policy.png", lang, verdicts=True))
        saved.append(figures.compare_paired([c for c in tables["comparisons"] if c.group == "stress"],
                                            fig_dir / "compare_paired_stress.png", lang, verdicts=False))
        order = ["baseline", *grp["policy"], *grp["stress"]]
        saved.append(figures.compare_wait_boxplots({n: results[n].carousel_waits for n in order},
                                                   fig_dir / "compare_wait_boxplots.png", lang))
        if "s3_priority_first" in results:
            saved.append(figures.priority_split(tables["summaries"], fig_dir / "priority_split.png", lang))
    tables["files"] = [out_dir / f for f in ("replications.csv", "summary.csv", "paired.csv", "comparison.md")] + saved
    return tables


def run_sweeps(presets: Sequence[str], reps: int, jobs: int, out_dir: Path, fig_dir: Path | None,
               log=print) -> dict[str, pd.DataFrame]:
    results = {}
    out_dir.mkdir(parents=True, exist_ok=True)
    lang = load_config(BASELINE_PATH).lang
    for name in presets:
        log(f"  sweep {name}: {SWEEP_PRESETS[name][0][1]} = {SWEEP_PRESETS[name][0][2]}")
        summary, raw = run_preset(name, reps, jobs)
        summary.to_csv(out_dir / f"sweep_{name}.csv", index=False)
        raw.to_csv(out_dir / f"sweep_{name}_replications.csv", index=False)
        if fig_dir is not None:
            figures.sweep_plot(summary, fig_dir / f"sweep_{name}.png", lang)
        results[name] = summary
    return results


def run_custom_sweep(config_path: Path, param: str, values: list, reps: int, jobs: int,
                     out_dir: Path, fig_dir: Path | None) -> pd.DataFrame:
    cfg = load_config(config_path)
    df = sweep(cfg, param, values, reps, jobs)
    safe = param.replace("[*]", "").replace("[", "").replace("]", "").replace(".", "_")
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / f"sweep_{cfg.name}_{safe}.csv", index=False)
    if fig_dir is not None:
        figures.sweep_plot(df, fig_dir / f"sweep_{cfg.name}_{safe}.png", cfg.lang)
    return df


def sweep_table(df: pd.DataFrame, metrics=("carousel_wait_mean", "total_time_mean")) -> pd.DataFrame:
    """Compact table: one row per (config, value), mean ± CI for the chosen metrics."""
    rows = {}
    for (cfg, value), part in df.groupby(["config", "value"], sort=False):
        part = part.set_index("metric")
        rows[(short(cfg), value)] = {FLAT_METRICS[m][0]: _cell(part.loc[m, "mean"], part.loc[m, "half_width"])
                                     for m in metrics}
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index = pd.MultiIndex.from_tuples(out.index, names=["config", df["param"].iloc[0]])
    return out
