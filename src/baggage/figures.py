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
        "diff_generic": "Différence appariée, IC 95 % (min)",
        "no_verdict": "Scénarios de stress : effet imposé, montré sans verdict (IC 95 %, mêmes graines).",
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
        "diff_generic": "Paired difference, 95 % CI (min)",
        "no_verdict": "Stress scenarios: imposed change, shown without a verdict (95 % CI, same seeds).",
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


def compare_paired(comparisons: list, out: Path, lang: str = "fr", verdicts: bool = True,
                   metrics=("carousel_wait_mean", "total_time_mean")) -> Path:
    """Forest plot of paired differences (each ``comparison`` has .label and .diff).

    With ``verdicts``: points colored better / worse / n.s. Without (stress
    scenarios): one neutral color and no verdict, the change being imposed.
    """
    _style()
    L = LABELS[lang]
    y = np.arange(len(comparisons))[::-1]
    colors = {"significantly better": BLUE, "significantly worse": ORANGE}
    fig, axes = plt.subplots(1, len(metrics), figsize=(5.2 * len(metrics), 0.42 * len(comparisons) + 1.6),
                             sharey=True)
    for ax, m in zip(np.atleast_1d(axes), metrics):
        ax.axvline(0, color=TEXT_2, lw=1)
        for yi, comp in zip(y, comparisons):
            row = comp.diff.loc[m]
            c = colors.get(row["verdict"], NEUTRAL) if verdicts else TEXT_2
            ax.plot([row["diff_ci_low"], row["diff_ci_high"]], [yi, yi], color=c, lw=2, solid_capstyle="round")
            ax.plot(row["diff_mean"], yi, "o", ms=7, color=c, mec="white", mew=1.5, zorder=3)
        ax.set_title(L[m])
        ax.set_xlabel(L["diff_generic"])
        ax.grid(axis="y", visible=False)
    np.atleast_1d(axes)[0].set_yticks(y, [c.label for c in comparisons])
    if verdicts:
        handles = [plt.Line2D([], [], color=c, marker="o", lw=2, label=L[k])
                   for k, c in (("better", BLUE), ("worse", ORANGE), ("ns", NEUTRAL))]
        fig.legend(handles=handles, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.0), fontsize=8.5)
    else:
        fig.text(0.01, -0.09, L["no_verdict"], fontsize=8, color=TEXT_2)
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


# --------------------------------------------------------------------------- #
# Validation (Phase 4)
# --------------------------------------------------------------------------- #

AQUA = "#00b894"   # categorical slot 3

VALIDATION_LABELS = {
    "fr": {"Wq": "Attente en file Wq (s)", "Lq": "Longueur de file Lq", "p_wait": "P(attente > 0)",
           "rho": "Taux d'utilisation ρ", "theory": "théorie (Erlang C)", "sim": "simulation (IC 95 %)",
           "L": "L : nombre moyen présent (compteur)", "lw": "λ·W : débit × temps moyen (individus)",
           "passport_queue": "file du passeport", "passport_hall": "salle du passeport",
           "carousel_area": "zone du tapis", "identity": "L = λW"},
    "en": {"Wq": "Queue wait Wq (s)", "Lq": "Queue length Lq", "p_wait": "P(wait > 0)",
           "rho": "Utilization ρ", "theory": "theory (Erlang C)", "sim": "simulation (95 % CI)",
           "L": "L: mean number present (counter)", "lw": "λ·W: throughput × mean time (individuals)",
           "passport_queue": "passport queue", "passport_hall": "passport hall",
           "carousel_area": "carousel area", "identity": "L = λW"},
}


def validation_mmc(table: pd.DataFrame, out: Path, lang: str = "fr", metrics=("Wq", "Lq", "p_wait")) -> Path:
    """Exact Erlang C curve vs simulation (points with 95 % CI), one panel per metric."""
    from .theory import arrival_rate_for, mmc

    _style()
    L = VALIDATION_LABELS[lang]
    c, mu = int(table["c"].iloc[0]), 1.0 / float(table["mean_service_s"].iloc[0])
    grid = np.linspace(0.3, min(0.95, table["rho"].max() + 0.04), 120)
    curve = [mmc(arrival_rate_for(r, mu, c), mu, c) for r in grid]
    fig, axes = plt.subplots(1, len(metrics), figsize=(4.3 * len(metrics), 3.5))
    for ax, m in zip(axes, metrics):
        d = table[table["metric"] == m].sort_values("rho")
        ax.plot(grid, [getattr(r, m) for r in curve], color=TEXT_2, lw=1.5, ls="--", label=L["theory"], zorder=2)
        ax.errorbar(d["rho"], d["sim_mean"], yerr=d["half_width"], fmt="o", color=BLUE, ms=6, mec="white",
                    mew=1.2, ecolor=BLUE, elinewidth=1.5, capsize=3, label=L["sim"], zorder=3)
        ax.set_title(L[m])
        ax.set_xlabel(L["rho"])
        ax.set_ylim(bottom=0)
    axes[0].legend(fontsize=8.5, loc="upper left")
    fig.text(0.01, -0.04, f"M/M/{c}, 1/μ = {1 / mu:g} s", fontsize=8, color=TEXT_2)
    return _save(fig, out)


def validation_little(little: pd.DataFrame, out: Path, lang: str = "fr") -> Path:
    """L (time-average counter) against λW (individual times), one panel per area; points sit on y = x."""
    _style()
    L = VALIDATION_LABELS[lang]
    areas = ("passport_queue", "passport_hall", "carousel_area")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, color, area in zip(axes, (BLUE, ORANGE, AQUA), areas):
        d = little[little["area"] == area]
        hi = float(max(d["L"].max(), d["lambda_W"].max())) * 1.05
        ax.plot([0, hi], [0, hi], color=TEXT_2, lw=1, ls="--", zorder=1, label=L["identity"])
        ax.plot(d["lambda_W"], d["L"], "o", ms=5, color=color, mec="white", mew=0.8, zorder=2)
        ax.set_xlim(0, hi)
        ax.set_ylim(0, hi)
        ax.set_aspect("equal")
        err = d["rel_error"].max()
        ax.set_title(L[area])
        word = "écart relatif max" if lang == "fr" else "max relative error"
        ax.text(0.97, 0.04, f"{word} : {err:.0e}" if lang == "fr" else f"{word}: {err:.0e}",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color=TEXT_2)
        ax.set_xlabel(L["lw"], fontsize=8.5)
    axes[0].set_ylabel(L["L"], fontsize=8.5)
    axes[0].legend(fontsize=8.5, loc="upper left")
    return _save(fig, out)
