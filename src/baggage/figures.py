"""Static report figures (matplotlib, PNG) for the experiments of Phase 3.

Style: one y-axis per chart (two measures -> two panels), thin marks,
recessive grid, categorical colors in a fixed order (blue, then orange),
CIs as whiskers or light bands. Labels follow the config's ``lang`` (fr/en).
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")   # files only, no window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE, ORANGE = "#257de0", "#f47230"        # categorical slots 1 and 2
NEUTRAL = "#9c9c9c"                          # "no significant difference", reference lines
TEXT, TEXT_2 = "#191919", "#666666"

LABELS = {
    "fr": {
        "carousel_wait_mean": "Attente au tapis, moyenne (min)",
        "total_time_mean": "Temps total, moyenne (min)",
        "diff": "Différence appariée vs référence (min)",
        "better": "significativement mieux",
        "worse": "significativement moins bien",
        "ns": "pas de différence significative",
        "wait_dist": "Attente au tapis par passager (min)",
        "priority": "prioritaires",
        "non_priority": "non prioritaires",
        "ci": "IC 95 %",
        "reps": "réplications",
        "ramp.agents": "Agents de piste",
        "carts.capacity": "Capacité d'un chariot (bagages)",
        "passport.booths": "Guichets de passeport",
        "carousels[*].speed_mps": "Vitesse du tapis (m/s)",
        "flights[1].on_blocks_min": "Écart entre les deux vols (min)",
        "s4_two_flights_same_belt": "même tapis (s4)",
        "s5_two_flights_two_belts": "deux tapis (s5)",
        "baseline_line": "référence",
    },
    "en": {
        "carousel_wait_mean": "Carousel wait, mean (min)",
        "total_time_mean": "Total time, mean (min)",
        "diff": "Paired difference vs baseline (min)",
        "better": "significantly better",
        "worse": "significantly worse",
        "ns": "no significant difference",
        "wait_dist": "Carousel wait per passenger (min)",
        "priority": "priority",
        "non_priority": "non-priority",
        "ci": "95 % CI",
        "reps": "replications",
        "ramp.agents": "Ramp agents",
        "carts.capacity": "Cart capacity (bags)",
        "passport.booths": "Passport booths",
        "carousels[*].speed_mps": "Belt speed (m/s)",
        "flights[1].on_blocks_min": "Gap between the two flights (min)",
        "s4_two_flights_same_belt": "same belt (s4)",
        "s5_two_flights_two_belts": "two belts (s5)",
        "baseline_line": "baseline",
    },
}


def _style() -> None:
    plt.rcParams.update({
        "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.edgecolor": "#d0d0d0", "axes.linewidth": 0.8,
        "axes.labelcolor": TEXT, "xtick.color": TEXT_2, "ytick.color": TEXT_2,
        "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "font.size": 9.5, "axes.titlesize": 10.5, "axes.titleweight": "bold",
        "axes.titlelocation": "left", "legend.frameon": False,
    })


def scenario_label(name: str) -> str:
    """'s1_more_agents' -> 's1 more agents', 'baseline' -> 's0 baseline'."""
    return "s0 baseline" if name == "baseline" else name.replace("_", " ")


def _save(fig, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# Scenario comparison
# --------------------------------------------------------------------------- #

def compare_means(summaries: dict[str, pd.DataFrame], out: Path, lang: str = "fr",
                  metrics=("carousel_wait_mean", "total_time_mean")) -> Path:
    """Mean ± 95 % CI per scenario, one panel per metric (horizontal bars)."""
    _style()
    L = LABELS[lang]
    names = list(summaries)
    y = np.arange(len(names))[::-1]
    fig, axes = plt.subplots(1, len(metrics), figsize=(5.2 * len(metrics), 0.42 * len(names) + 1.4), sharey=True)
    for ax, m in zip(np.atleast_1d(axes), metrics):
        means = np.array([summaries[n].loc[m, "mean"] for n in names])
        hws = np.array([summaries[n].loc[m, "half_width"] for n in names])
        ax.barh(y, means, height=0.55, color=BLUE, zorder=2)
        ax.errorbar(means, y, xerr=hws, fmt="none", ecolor=TEXT, elinewidth=1.1, capsize=3, zorder=3)
        if "baseline" in summaries:
            ax.axvline(summaries["baseline"].loc[m, "mean"], color=NEUTRAL, ls="--", lw=1, zorder=1)
        ax.set_title(L[m])
        ax.grid(axis="y", visible=False)
        for yi, mi, hi in zip(y, means, hws):
            ax.text(mi + hi + 0.02 * max(means + hws), yi, f"{mi:.1f}", va="center", fontsize=8, color=TEXT_2,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 1}, zorder=4)
    np.atleast_1d(axes)[0].set_yticks(y, [scenario_label(n) for n in names])
    fig.text(0.01, -0.02, f"{L['ci']}, t de Student" if lang == "fr" else f"{L['ci']}, Student t",
             fontsize=8, color=TEXT_2)
    return _save(fig, out)


def compare_paired(diffs: dict[str, pd.DataFrame], out: Path, lang: str = "fr",
                   metrics=("carousel_wait_mean", "total_time_mean")) -> Path:
    """Forest plot of paired differences vs baseline, with the significance verdict."""
    _style()
    L = LABELS[lang]
    names = [n for n in diffs if n != "baseline"]
    y = np.arange(len(names))[::-1]
    colors = {"significantly better": BLUE, "significantly worse": ORANGE}
    fig, axes = plt.subplots(1, len(metrics), figsize=(5.2 * len(metrics), 0.42 * len(names) + 1.6), sharey=True)
    for ax, m in zip(np.atleast_1d(axes), metrics):
        ax.axvline(0, color=TEXT_2, lw=1)
        for yi, n in zip(y, names):
            row = diffs[n].loc[m]
            c = colors.get(row["verdict"], NEUTRAL)
            ax.plot([row["diff_ci_low"], row["diff_ci_high"]], [yi, yi], color=c, lw=2, solid_capstyle="round")
            ax.plot(row["diff_mean"], yi, "o", ms=7, color=c, mec="white", mew=1.5, zorder=3)
        ax.set_title(L[m])
        ax.set_xlabel(L["diff"])
        ax.grid(axis="y", visible=False)
    np.atleast_1d(axes)[0].set_yticks(y, [scenario_label(n) for n in names])
    handles = [plt.Line2D([], [], color=c, marker="o", lw=2, label=L[k])
               for k, c in (("better", BLUE), ("worse", ORANGE), ("ns", NEUTRAL))]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06), fontsize=8.5)
    return _save(fig, out)


def compare_wait_boxplots(waits: dict[str, np.ndarray], out: Path, lang: str = "fr") -> Path:
    """Distribution of every passenger's carousel wait, pooled over replications."""
    _style()
    L = LABELS[lang]
    names = list(waits)
    fig, ax = plt.subplots(figsize=(10, 4))
    bp = ax.boxplot([waits[n] for n in names], widths=0.5, patch_artist=True, showfliers=True,
                    flierprops={"marker": ".", "markersize": 2, "markerfacecolor": NEUTRAL, "markeredgecolor": NEUTRAL},
                    medianprops={"color": TEXT, "lw": 1.5}, whiskerprops={"color": TEXT_2},
                    capprops={"color": TEXT_2}, boxprops={"edgecolor": BLUE})
    for box in bp["boxes"]:
        box.set_facecolor("#cce3fd")
    import textwrap

    ticks = []
    for n in names:
        sid, _, rest = scenario_label(n).partition(" ")
        ticks.append(sid + "\n" + "\n".join(textwrap.wrap(rest, 11)))
    ax.set_xticks(range(1, len(names) + 1), ticks, fontsize=8)
    ax.set_ylabel(L["wait_dist"])
    ax.grid(axis="x", visible=False)
    return _save(fig, out)


def priority_split(summaries: dict[str, pd.DataFrame], out: Path, lang: str = "fr",
                   scenarios=("baseline", "s3_priority_first")) -> Path:
    """Priority vs non-priority passengers, for the given scenarios (grouped bars, 95 % CI)."""
    _style()
    L = LABELS[lang]
    names = [s for s in scenarios if s in summaries]
    panels = [("carousel_wait_mean", "prio_carousel_wait_mean", "nonprio_carousel_wait_mean"),
              ("total_time_mean", "prio_total_time_mean", "nonprio_total_time_mean")]
    x = np.arange(len(names))
    w = 0.36
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for ax, (title, prio, nonprio) in zip(axes, panels):
        for offset, metric, color, key in ((-w / 2 - 0.01, prio, BLUE, "priority"),
                                           (w / 2 + 0.01, nonprio, ORANGE, "non_priority")):
            means = [summaries[n].loc[metric, "mean"] for n in names]
            hws = [summaries[n].loc[metric, "half_width"] for n in names]
            ax.bar(x + offset, means, width=w, color=color, label=L[key], zorder=2)
            ax.errorbar(x + offset, means, yerr=hws, fmt="none", ecolor=TEXT, elinewidth=1.1, capsize=3, zorder=3)
        ax.set_xticks(x, [scenario_label(n) for n in names])
        ax.set_title(L[title])
        ax.grid(axis="x", visible=False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.06), fontsize=8.5)
    return _save(fig, out)


# --------------------------------------------------------------------------- #
# Sensitivity sweeps
# --------------------------------------------------------------------------- #

def sweep_plot(results: pd.DataFrame, out: Path, lang: str = "fr",
               metrics=("carousel_wait_mean", "total_time_mean")) -> Path:
    """Mean ± 95 % CI band against the swept value; one line per config, one panel per metric."""
    _style()
    L = LABELS[lang]
    param = results["param"].iloc[0]
    configs = list(dict.fromkeys(results["config"]))
    colors = [BLUE, ORANGE]
    fig, axes = plt.subplots(1, len(metrics), figsize=(5.0 * len(metrics), 3.6))
    for ax, m in zip(np.atleast_1d(axes), metrics):
        for color, cfg in zip(colors, configs):
            d = results[(results["config"] == cfg) & (results["metric"] == m)].sort_values("value")
            x = d["value"].astype(float).to_numpy()
            ax.fill_between(x, d["ci_low"], d["ci_high"], color=color, alpha=0.15, lw=0)
            label = L.get(cfg, scenario_label(cfg))
            ax.plot(x, d["mean"], color=color, lw=2, marker="o", ms=5, mec="white", mew=1.2, label=label)
        ax.set_title(L[m])
        ax.set_xlabel(L.get(param, param))
        ax.set_ylim(bottom=0)
    if len(configs) > 1:
        np.atleast_1d(axes)[0].legend(fontsize=8.5)
    n = int(results["n"].iloc[0])
    fig.text(0.01, -0.03, f"{L['ci']} ({n} {L['reps']})", fontsize=8, color=TEXT_2)
    return _save(fig, out)
