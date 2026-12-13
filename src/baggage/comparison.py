"""`baggage compare` and `baggage sweep`: run the experiments, print the tables,
save CSV files and the report figures."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Sequence

import numpy as np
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

# Rows of the main comparison table, in order.
TABLE_METRICS = [
    "carousel_wait_mean", "carousel_wait_p95", "pct_wait_over_5", "pct_wait_over_10",
    "passport_wait_mean", "total_time_mean", "total_time_p95", "bag_wait_share",
    "first_bag", "last_bag", "last_exit",
    "belt_full_blocking", "peak_bags_on_belt", "peak_crowd",
    "util_agents", "util_carts", "util_loaders", "util_booths",
    "active_util_agents", "active_util_carts", "active_util_loaders", "active_util_booths",
]
PAIRED_METRICS = ["carousel_wait_mean", "pct_wait_over_10", "passport_wait_mean", "total_time_mean", "last_bag"]
PRIORITY_METRICS = ["prio_carousel_wait_mean", "nonprio_carousel_wait_mean",
                    "prio_total_time_mean", "nonprio_total_time_mean"]


def _short(name: str) -> str:
    return "s0 base" if name == "baseline" else name.split("_")[0]


def _cell(mean: float, hw: float, digits: int = 2) -> str:
    if math.isnan(mean):
        return "-"
    if math.isnan(hw) or hw == 0:
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f} ± {hw:.{digits}f}"


def _markdown(df: pd.DataFrame) -> str:
    """A plain markdown table (no extra dependency)."""
    header = "| " + " | ".join([df.index.name or ""] + [str(c) for c in df.columns]) + " |"
    sep = "|" + "|".join([":--"] + ["--:"] * len(df.columns)) + "|"
    rows = ["| " + " | ".join([str(i)] + [str(v) for v in r]) + " |" for i, r in zip(df.index, df.to_numpy())]
    return "\n".join([header, sep, *rows])


def comparison_tables(results: dict[str, Replications]) -> dict[str, pd.DataFrame]:
    """Build the four tables: means ± CI, paired differences, R check, priority split."""
    summaries = {n: summarize(r) for n, r in results.items()}
    base = results["baseline"]
    diffs = {n: paired_difference(r, base) for n, r in results.items() if n != "baseline"}

    main = pd.DataFrame({
        _short(n): [_cell(s.loc[m, "mean"], s.loc[m, "half_width"], 1 if m.startswith(("util", "active", "pct", "bag", "peak")) else 2)
                    for m in TABLE_METRICS]
        for n, s in summaries.items()
    }, index=pd.Index([FLAT_METRICS[m][0] for m in TABLE_METRICS], name="KPI (mean ± 95 % CI half-width)"))

    symbol = {"significantly better": "✓ better", "significantly worse": "✗ worse",
              "no significant difference": "n.s.", "significantly higher": "↑", "significantly lower": "↓"}
    paired = pd.DataFrame({
        FLAT_METRICS[m][0]: [
            f"{d.loc[m, 'diff_mean']:+.2f} [{d.loc[m, 'diff_ci_low']:+.2f}, {d.loc[m, 'diff_ci_high']:+.2f}] "
            f"{symbol[d.loc[m, 'verdict']]}"
            for d in diffs.values()
        ] for m in PAIRED_METRICS
    }, index=pd.Index([_short(n) for n in diffs], name="scenario - baseline (95 % CI)"))

    reps = pd.DataFrame({
        "R": [r.reps for r in results.values()],
        "carousel wait: rel. half-width": [f"{100 * s.loc['carousel_wait_mean', 'rel_half_width']:.1f} %" for s in summaries.values()],
        "R needed (5 %)": [int(s.loc["carousel_wait_mean", "reps_needed"]) for s in summaries.values()],
        "total time: rel. half-width": [f"{100 * s.loc['total_time_mean', 'rel_half_width']:.1f} %" for s in summaries.values()],
        "R needed (5 % )": [int(s.loc["total_time_mean", "reps_needed"]) for s in summaries.values()],
    }, index=pd.Index([_short(n) for n in results], name="scenario"))

    priority = pd.DataFrame({
        FLAT_METRICS[m][0]: [_cell(s.loc[m, "mean"], s.loc[m, "half_width"]) for s in summaries.values()]
        for m in PRIORITY_METRICS
    }, index=pd.Index([_short(n) for n in results], name="scenario"))
    if "s3_priority_first" in results:
        d = paired_difference(results["s3_priority_first"], base, PRIORITY_METRICS)
        priority.loc["s3 - base"] = [
            f"{d.loc[m, 'diff_mean']:+.2f} [{d.loc[m, 'diff_ci_low']:+.2f}, {d.loc[m, 'diff_ci_high']:+.2f}] "
            f"{symbol[d.loc[m, 'verdict']]}" for m in PRIORITY_METRICS]

    return {"summaries": summaries, "diffs": diffs, "main": main, "paired": paired, "reps": reps, "priority": priority}


def run_compare(paths: Sequence[str | Path], reps: int, jobs: int, out_dir: Path, fig_dir: Path | None,
                baseline: Path = BASELINE_PATH, log=print) -> dict:
    configs = {}
    for path in [baseline, *paths]:
        cfg = load_config(path)
        configs.setdefault(cfg.name, cfg)          # the baseline once, even if listed again
    if "baseline" not in configs:
        raise ValueError(f"the baseline config {baseline} must be named 'baseline'")
    seeds = list(range(configs["baseline"].seed, configs["baseline"].seed + reps))
    log(f"{len(configs)} scenarios x {reps} replications (seeds {seeds[0]}..{seeds[-1]}, the same in every "
        f"scenario: common random numbers), {jobs} process(es)")

    results: dict[str, Replications] = {}
    for name, cfg in configs.items():
        results[name] = replicate(cfg, reps, jobs=jobs)
        log(f"  done {name}")

    tables = comparison_tables(results)

    out_dir.mkdir(parents=True, exist_ok=True)
    pd.concat({n: r.metrics for n, r in results.items()}, names=["scenario"]).to_csv(out_dir / "replications.csv")
    pd.concat(tables["summaries"], names=["scenario", "metric"]).to_csv(out_dir / "summary.csv")
    pd.concat(tables["diffs"], names=["scenario", "metric"]).to_csv(out_dir / "paired_vs_baseline.csv")
    md = [
        f"# Scenario comparison ({reps} replications, CRN)\n",
        "## KPIs: mean ± half-width of the 95 % CI\n", _markdown(tables["main"]),
        "\n## Paired difference vs baseline (same seeds)\n", _markdown(tables["paired"]),
        "\n## Priority vs non-priority passengers\n", _markdown(tables["priority"]),
        f"\n## Are {reps} replications enough? (target: relative half-width <= "
        f"{100 * TARGET_REL_HALF_WIDTH:.0f} %)\n", _markdown(tables["reps"]),
    ]
    (out_dir / "comparison.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    saved = []
    if fig_dir is not None:
        lang = configs["baseline"].lang
        saved.append(figures.compare_means(tables["summaries"], fig_dir / "compare_means_ci.png", lang))
        saved.append(figures.compare_paired(tables["diffs"], fig_dir / "compare_paired_diff.png", lang))
        saved.append(figures.compare_wait_boxplots({n: r.carousel_waits for n, r in results.items()},
                                                   fig_dir / "compare_wait_boxplots.png", lang))
        if "s3_priority_first" in results:
            saved.append(figures.priority_split(tables["summaries"], fig_dir / "priority_split.png", lang))
    tables["files"] = [out_dir / f for f in ("replications.csv", "summary.csv", "paired_vs_baseline.csv",
                                            "comparison.md")] + saved
    return tables


def run_sweeps(presets: Sequence[str], reps: int, jobs: int, out_dir: Path, fig_dir: Path | None,
               log=print) -> dict[str, pd.DataFrame]:
    results = {}
    out_dir.mkdir(parents=True, exist_ok=True)
    lang = load_config(BASELINE_PATH).lang
    for name in presets:
        log(f"  sweep {name}: {SWEEP_PRESETS[name][0][1]} = {SWEEP_PRESETS[name][0][2]}")
        df = run_preset(name, reps, jobs)
        df.to_csv(out_dir / f"sweep_{name}.csv", index=False)
        if fig_dir is not None:
            figures.sweep_plot(df, fig_dir / f"sweep_{name}.png", lang)
        results[name] = df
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
        rows[(_short(cfg), value)] = {FLAT_METRICS[m][0]: _cell(part.loc[m, "mean"], part.loc[m, "half_width"])
                                      for m in metrics}
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index = pd.MultiIndex.from_tuples(out.index, names=["config", df["param"].iloc[0]])
    return out
