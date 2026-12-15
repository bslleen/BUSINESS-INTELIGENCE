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
from matplotlib.ticker import ScalarFormatter

from .findings import PRACTICAL_MIN
from .names import scenario_label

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
        "small": "significatif, mais moins de 15 s",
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
        "small": "significant, but under 15 s",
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


class _CommaFormatter(ScalarFormatter):
    """Axis numbers with a decimal comma."""

    def __call__(self, x, pos=None):
        return super().__call__(x, pos).replace(".", ",")


def _num(x: float, digits: int, lang: str) -> str:
    txt = f"{x:.{digits}f}"
    return txt.replace(".", ",") if lang == "fr" else txt


def _save(fig, path: Path, lang: str) -> Path:
    if lang == "fr":
        for ax in fig.axes:
            for axis in (ax.xaxis, ax.yaxis):
                if type(axis.get_major_formatter()) is ScalarFormatter:
                    axis.set_major_formatter(_CommaFormatter())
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
            ax.text(mi + hi + 0.02 * max(means + hws), yi, _num(mi, 1, lang), va="center", fontsize=8, color=TEXT_2,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 1}, zorder=4)
    np.atleast_1d(axes)[0].set_yticks(y, [scenario_label(n, lang) for n in names])
    fig.text(0.01, -0.02, f"{L['ci']}, t de Student" if lang == "fr" else f"{L['ci']}, Student t",
             fontsize=8, color=TEXT_2)
    return _save(fig, out, lang)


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
            # both metrics are times in minutes: under the practical threshold, the marker is hollow
            small = verdicts and c != NEUTRAL and abs(row["diff_mean"]) < PRACTICAL_MIN
            ax.plot([row["diff_ci_low"], row["diff_ci_high"]], [yi, yi], color=c, lw=2, solid_capstyle="round")
            ax.plot(row["diff_mean"], yi, "o", ms=7, color="white" if small else c, mec=c if small else "white",
                    mew=1.5, zorder=3)
        ax.set_title(L[m])
        ax.set_xlabel(L["diff_generic"])
        ax.locator_params(axis="x", nbins=6)
        ax.grid(axis="y", visible=False)
    np.atleast_1d(axes)[0].set_yticks(y, [c.label.replace(" vs ", " - ") for c in comparisons])
    if verdicts:
        handles = [plt.Line2D([], [], color=c, marker="o", lw=2, label=L[k])
                   for k, c in (("better", BLUE), ("worse", ORANGE), ("ns", NEUTRAL))]
        handles.insert(2, plt.Line2D([], [], color=TEXT_2, marker="o", mfc="white", lw=2, label=L["small"]))
        fig.legend(handles=handles, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.0), fontsize=8.5)
    else:
        fig.text(0.01, -0.09, L["no_verdict"], fontsize=8, color=TEXT_2)
    return _save(fig, out, lang)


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
        sid, _, rest = scenario_label(n, lang).partition(" ")
        ticks.append(sid + "\n" + "\n".join(textwrap.wrap(rest, 12, break_long_words=False)))
    ax.set_xticks(range(1, len(names) + 1), ticks, fontsize=8)
    ax.set_ylabel(L["wait_dist"])
    ax.grid(axis="x", visible=False)
    return _save(fig, out, lang)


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
        ax.set_xticks(x, [scenario_label(n, lang) for n in names])
        ax.set_title(L[title])
        ax.grid(axis="x", visible=False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.06), fontsize=8.5)
    return _save(fig, out, lang)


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
            label = L.get(cfg, scenario_label(cfg, lang))
            ax.plot(x, d["mean"], color=color, lw=2, marker="o", ms=5, mec="white", mew=1.2, label=label)
        ax.set_title(L[m])
        ax.set_xlabel(L.get(param, param))
        ax.set_ylim(bottom=0)
    if len(configs) > 1:
        np.atleast_1d(axes)[0].legend(fontsize=8.5)
    n = int(results["n"].iloc[0])
    fig.text(0.01, -0.03, f"{L['ci']} ({n} {L['reps']})", fontsize=8, color=TEXT_2)
    return _save(fig, out, lang)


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
    return _save(fig, out, lang)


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
    return _save(fig, out, lang)


# --------------------------------------------------------------------------- #
# Markov chain and random numbers (Phase 4b)
# --------------------------------------------------------------------------- #

def markov_pi(table: pd.DataFrame, out: Path, lang: str = "fr") -> Path:
    """π_k: closed form (bars), πQ = 0 (marks), simulated share of time (points with 95 % CI)."""
    _style()
    fr = lang == "fr"
    k = table["k"].to_numpy()
    fig, ax = plt.subplots(figsize=(9, 3.8))
    ax.bar(k, table["pi_closed_form_binned"], width=0.7, color="#cce3fd", label="forme close" if fr else "closed form",
           zorder=1)
    num = table["k"] < table["k"].max()
    ax.plot(k[num], table["pi_ctmc"][num], "_", ms=14, mew=2, color=TEXT, label="π Q = 0 (numérique)" if fr
            else "π Q = 0 (numerical)", zorder=2)
    ax.errorbar(k, table["sim_mean"], yerr=table["sim_half_width"], fmt="o", ms=4.5, color=BLUE, mec="white",
                mew=0.8, ecolor=BLUE, elinewidth=1.2, capsize=2,
                label="simulation, part du temps (IC 95 %)" if fr else "simulation, share of time (95 % CI)", zorder=3)
    labels = [str(i) for i in k[:-1]] + [f"≥{k[-1]}"]
    ax.set_xticks(k, labels, fontsize=7.5)
    ax.set_xlabel("k : passagers au contrôle passeport" if fr else "k: passengers in passport control")
    ax.set_ylabel("$\\pi_k$")
    ax.grid(axis="x", visible=False)
    a = table.attrs
    ax.set_title((f"Loi stationnaire M/M/{a['c']}, ρ = {_num(a['rho'], 1, lang)}" if fr else f"Stationary distribution M/M/{a['c']}, ρ = {a['rho']}"))
    ax.legend(fontsize=8.5)
    return _save(fig, out, lang)


def rng_planes(samples: dict[str, np.ndarray], out: Path, lang: str = "fr", n_points: int = 6000) -> Path:
    """Consecutive triples (u_n, u_n+1, u_n+2) seen edge-on to RANDU's planes 9x - 6y + z = integer."""
    _style()
    fr = lang == "fr"
    normal = np.array([9.0, -6.0, 1.0])
    view = np.cross(normal, [0.0, 0.0, 1.0])          # a direction lying in the planes
    azim = float(np.degrees(np.arctan2(view[1], view[0])))
    names = list(samples)
    fig = plt.figure(figsize=(4.2 * len(names), 4.4))
    for i, name in enumerate(names):
        u = samples[name][: 3 * n_points]
        x, y, z = u[:-2:3], u[1:-1:3], u[2::3]
        ax = fig.add_subplot(1, len(names), i + 1, projection="3d")
        ax.scatter(x, y, z, s=0.6, color=ORANGE if "RANDU" in name else BLUE, alpha=0.7, depthshade=False)
        ax.view_init(elev=0, azim=azim)
        ax.set_title(name.split(" (")[0], fontsize=10.5, loc="center")
        ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
        ax.set_box_aspect((1, 1, 1))
    fig.suptitle(("Triplets consécutifs vus dans l'axe des plans 9x − 6y + z = entier : RANDU tombe sur 15 plans"
                  if fr else "Consecutive triples seen along the planes 9x − 6y + z = integer: RANDU lies on 15 planes"),
                 fontsize=10.5, y=0.98)
    return _save(fig, out, lang)


def rng_autocorr(acf: pd.DataFrame, n: int, out: Path, lang: str = "fr") -> Path:
    _style()
    fr = lang == "fr"
    gens = list(dict.fromkeys(acf["generator"]))
    fig, ax = plt.subplots(figsize=(8, 3.4))
    band = 1.96 / np.sqrt(n)
    ax.axhspan(-band, band, color="#ececec", zorder=0, label="±1,96/√n (95 %)" if fr else "±1.96/√n (95 %)")
    ax.axhline(0, color=TEXT_2, lw=0.8)
    for j, (gen, color) in enumerate(zip(gens, (BLUE, AQUA, ORANGE))):
        d = acf[acf["generator"] == gen]
        ax.plot(d["lag"] + (j - 1) * 0.18, d["r"], "o", ms=5, color=color, mec="white", mew=0.8,
                label=gen.split(" (")[0])
    ax.set_xticks(range(1, 11))
    ax.set_xlabel("décalage k" if fr else "lag")
    ax.set_ylabel("autocorrélation $r_k$" if fr else "autocorrelation $r_k$")
    ax.legend(fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    return _save(fig, out, lang)


def sampling_check(samples: dict[str, np.ndarray], cases: dict, out: Path, lang: str = "fr",
                   specs=("exp(75)", "tri(60, 90, 150)", "norm(300, 90, min=60)")) -> Path:
    """Histogram of the project's samplers vs the theoretical density."""
    _style()
    fr = lang == "fr"
    fig, axes = plt.subplots(1, len(specs), figsize=(4.3 * len(specs), 3.4))
    for ax, spec in zip(axes, specs):
        x = samples[spec]
        method, dist = cases[spec]
        lo, hi = np.percentile(x, [0, 99.5])
        ax.hist(x, bins=60, range=(lo, hi), density=True, color="#cce3fd", edgecolor="white", linewidth=0.4,
                label="échantillon" if fr else "sample")
        grid = np.linspace(lo, hi, 400)
        ax.plot(grid, dist.pdf(grid), color=BLUE, lw=2, label="densité théorique" if fr else "theoretical density")
        ax.set_title(spec)
        fr_methods = {"inverse transform: x = -m ln(1 - U)": "inversion : x = −m ln(1 − U)",
                      "inverse transform, two branches": "inversion, deux branches",
                      "normal + rejection (truncation)": "loi normale + rejet (troncature)",
                      "NumPy normal (no closed-form inverse)": "loi normale NumPy"}
        ax.set_xlabel(fr_methods.get(method, method) if fr else method, fontsize=8.5, color=TEXT_2)
        ax.set_yticks([])
    axes[0].legend(fontsize=8)
    return _save(fig, out, lang)
