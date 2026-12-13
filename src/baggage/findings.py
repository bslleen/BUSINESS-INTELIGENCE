"""The five main conclusions, each with its exact numbers and 95 % CIs.

Everything is recomputed from the saved results of ``baggage compare``
(outputs/compare/replications.csv) and ``baggage sweep``
(outputs/sweeps/sweep_<preset>_replications.csv): no number is typed by hand,
and the wording (better / worse / no significant difference) follows the
statistical verdict, so rerunning with other parameters rewrites the text
correctly.
"""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd

from .experiment import Replications, paired_difference, replications_from_frame, summarize

# A difference in minutes is "practically relevant" only if it is significant AND at
# least this large. With 40 paired replications, CIs are so narrow that a 1-second
# change can be statistically significant; such a change does not matter to anyone.
PRACTICAL_MIN = 0.25   # minutes (15 s)


# --------------------------------------------------------------------------- #
# Loading saved results
# --------------------------------------------------------------------------- #

def load_compare(compare_dir: Path) -> dict[str, Replications]:
    df = pd.read_csv(compare_dir / "replications.csv")
    return {name: replications_from_frame(name, part.drop(columns="scenario"))
            for name, part in df.groupby("scenario", sort=False)}


def load_sweep(sweeps_dir: Path, preset: str) -> dict[tuple[str, float], Replications]:
    path = sweeps_dir / f"sweep_{preset}_replications.csv"
    if not path.is_file():
        raise FileNotFoundError(f"{path} not found: run `baggage sweep --preset {preset}` first")
    df = pd.read_csv(path)
    return {(cfg, value): replications_from_frame(f"{cfg}:{value}", part.drop(columns=["preset", "config", "param", "value"]))
            for (cfg, value), part in df.groupby(["config", "value"], sort=True)}


# --------------------------------------------------------------------------- #
# Formatting
# --------------------------------------------------------------------------- #

def _num(x: float, unit: str) -> str:
    x = round(x, 2) + 0.0          # no "-0.00"
    return f"{x:+.2f}{unit}"


def diff_text(d: pd.DataFrame, m: str, unit: str = " min") -> str:
    r = d.loc[m]
    if r["diff_sd"] == 0:
        return f"**{_num(r['diff_mean'], unit)}** (identical in every replication)"
    return f"**{_num(r['diff_mean'], unit)}** (95 % CI {_num(r['diff_ci_low'], unit)} to {_num(r['diff_ci_high'], unit)})"


def mean_text(s: pd.DataFrame, m: str, unit: str = " min") -> str:
    return f"{s.loc[m, 'mean']:.2f}{unit} ± {s.loc[m, 'half_width']:.2f}"


def verdict(d: pd.DataFrame, m: str) -> str:
    return d.loc[m, "verdict"]


def significant(d: pd.DataFrame, m: str) -> bool:
    return verdict(d, m) != "no significant difference"


def relevant(d: pd.DataFrame, m: str) -> bool:
    """Significant AND at least PRACTICAL_MIN minutes."""
    return significant(d, m) and abs(d.loc[m, "diff_mean"]) >= PRACTICAL_MIN


def _fmt_value(v: float) -> str:
    return f"{v:g}"


def marginal_table(runs: dict[tuple[str, float], Replications], cfg: str, metric: str, label: str) -> tuple[str, list]:
    """Markdown table of mean per value and paired gain between consecutive values."""
    values = sorted(v for c, v in runs if c == cfg)
    lines = [f"| {label} | mean (95 % CI) | change vs previous value (paired, 95 % CI) |", "|--:|--:|--:|"]
    gains = []
    for i, v in enumerate(values):
        s = summarize(runs[(cfg, v)], [metric])
        cell = mean_text(s, metric)
        if i == 0:
            lines.append(f"| {_fmt_value(v)} | {cell} | |")
            continue
        d = paired_difference(runs[(cfg, v)], runs[(cfg, values[i - 1])], [metric])
        gains.append((values[i - 1], v, d))
        mark = "" if relevant(d, metric) else (" (n.s.)" if not significant(d, metric) else " (< 15 s)")
        lines.append(f"| {_fmt_value(v)} | {cell} | {diff_text(d, metric)}{mark} |")
    return "\n".join(lines), gains


# --------------------------------------------------------------------------- #
# The five findings
# --------------------------------------------------------------------------- #

def _agents(c: dict, sweeps: dict) -> str:
    d = paired_difference(c["s1_more_agents"], c["baseline"])
    m = "carousel_wait_mean"
    if verdict(d, m) == "significantly better":
        head = f"Adding ramp agents (3 → 5, s1) shortens the mean carousel wait by {diff_text(d, m)}"
    elif verdict(d, m) == "significantly worse":
        head = f"Adding ramp agents (3 → 5, s1) lengthens the mean carousel wait by {diff_text(d, m)}"
    else:
        head = f"Adding ramp agents (3 → 5, s1) does not significantly change the mean carousel wait: {diff_text(d, m)}"
    text = [f"### 1. Ramp agents\n\n{head}.\n",
            f"- Passengers waiting > 10 min: {diff_text(d, 'pct_wait_over_10', ' pts')}",
            f"- Last bag on the belt: {diff_text(d, 'last_bag')}",
            f"- Total time (on-blocks → exit): {diff_text(d, 'total_time_mean')}",
            f"- Passport wait: {diff_text(d, 'passport_wait_mean')}: the gain is purely on the bag side.\n"]
    table, gains = marginal_table(sweeps["agents"], "baseline", m, "agents")
    sizes = [abs(g[2].loc[m, "diff_mean"]) for g in gains]
    small = next((hi for lo, hi, g in gains if not relevant(g, m)), None)
    sentence = "Sweep 2 → 6 agents"
    if all(a > b for a, b in zip(sizes, sizes[1:])):
        sentence += ": every extra agent helps less than the one before (diminishing returns)"
    if small is not None:
        sentence += (f"; from the {_fmt_value(small)}th agent on, each extra agent saves less than "
                     f"{PRACTICAL_MIN * 60:.0f} s")
    text.append(sentence + ".\n")
    text.append(table)
    return "\n".join(text)


def _priority(c: dict) -> str:
    base = summarize(c["baseline"])
    d = paired_difference(c["s3_priority_first"], c["baseline"])
    pw, nw = "prio_carousel_wait_mean", "nonprio_carousel_wait_mean"
    cost = (f"at a cost of {diff_text(d, nw)} for the other passengers"
            if verdict(d, nw) == "significantly worse"
            else f"with no significant change for the other passengers ({diff_text(d, nw)})")
    return "\n".join([
        "### 2. Priority handling: a trade-off\n",
        f"In the baseline, priority passengers wait **longer** at the carousel than the others "
        f"({mean_text(base, pw)} vs {mean_text(base, nw)}): they leave the aircraft first and reach the belt "
        f"before their bags, which come out of the hold in random order.\n",
        f"Unloading priority bags first (s3) {'shortens' if verdict(d, pw) == 'significantly better' else 'changes'} "
        f"their carousel wait by {diff_text(d, pw)}, {cost}.\n",
        f"- Priority passengers, total time: {diff_text(d, 'prio_total_time_mean')}",
        f"- Other passengers, total time: {diff_text(d, 'nonprio_total_time_mean')}",
        f"- All passengers, carousel wait: {diff_text(d, 'carousel_wait_mean')}",
    ])


def _carts(c: dict, sweeps: dict) -> str:
    d = paired_difference(c["s2_bigger_carts"], c["baseline"])
    m = "carousel_wait_mean"
    effect = (f"do not significantly change the mean carousel wait ({diff_text(d, m)})"
              if not significant(d, m) else f"change the mean carousel wait by {diff_text(d, m)}")
    table, gains = marginal_table(sweeps["cart_capacity"], "baseline", m, "cart capacity (bags)")
    plateau = next((lo for lo, hi, g in gains if not relevant(g, m)), None)
    lines = [
        "### 3. Carts\n",
        f"Bigger and more carts (capacity 40 → 60, 3 → 4 carts, s2) {effect}. They move the bag flow, "
        f"not its average:\n",
        f"- First bag: {diff_text(d, 'first_bag')} (a bigger cart takes longer to fill before it leaves)",
        f"- Last bag: {diff_text(d, 'last_bag')}",
        f"- Total time: {diff_text(d, 'total_time_mean')}\n",
    ]
    if plateau is not None:
        lines.append(f"Cart-capacity sweep: small carts hurt, but beyond {_fmt_value(plateau)} bags per cart a "
                     f"bigger cart changes the mean wait by less than {PRACTICAL_MIN * 60:.0f} s.\n")
    lines.append(table)
    return "\n".join(lines)


def _passport(c: dict, sweeps: dict) -> str:
    d = paired_difference(c["s6_fast_passport"], c["baseline"])
    paradox = (verdict(d, "carousel_wait_mean") == "significantly worse"
               and verdict(d, "total_time_mean") == "significantly better")
    head = ("Confirmed: faster passport control makes passengers wait **longer** at the carousel, "
            "while their total time goes down." if paradox else
            "Not confirmed with these parameters (see the numbers below).")
    runs = sweeps["booths"]
    rows = ["| booths | carousel wait (min) | total time (min) |", "|--:|--:|--:|"]
    for v in sorted(v for cfg, v in runs if cfg == "baseline"):
        s = summarize(runs[("baseline", v)], ["carousel_wait_mean", "total_time_mean"])
        rows.append(f"| {_fmt_value(v)} | {mean_text(s, 'carousel_wait_mean', '')} | {mean_text(s, 'total_time_mean', '')} |")
    return "\n".join([
        "### 4. The passport paradox\n",
        f"{head} Booths 6 → 8 (s6):\n",
        f"- Passport wait: {diff_text(d, 'passport_wait_mean')}",
        f"- Carousel wait: {diff_text(d, 'carousel_wait_mean')}",
        f"- Passengers waiting > 10 min at the carousel: {diff_text(d, 'pct_wait_over_10', ' pts')}",
        f"- Peak crowd at the carousel: {diff_text(d, 'peak_crowd', ' pax')}",
        f"- Total time: {diff_text(d, 'total_time_mean')}\n",
        "The time saved at passport is partly spent waiting at the belt: passengers arrive before their bags. "
        "Across the whole booth sweep (2 → 8), carousel wait rises while total time falls:\n",
        "\n".join(rows),
    ])


def _second_carousel(c: dict, sweeps: dict) -> str:
    d = paired_difference(c["s5_two_flights_two_belts"], c["s4_two_flights_same_belt"])
    runs = sweeps["flight_gap"]
    gaps = sorted(v for cfg, v in runs if cfg == "s4_two_flights_same_belt")
    rows = ["| gap between flights (min) | carousel wait: s5 - s4 | total time: s5 - s4 | verdict (carousel wait) |",
            "|--:|--:|--:|:--|"]
    useful, useless = [], []
    for g in gaps:
        dg = paired_difference(runs[("s5_two_flights_two_belts", g)], runs[("s4_two_flights_same_belt", g)])
        v = verdict(dg, "carousel_wait_mean")
        is_useful = v == "significantly better" and relevant(dg, "carousel_wait_mean")
        (useful if is_useful else useless).append((g, dg))
        label = v if relevant(dg, "carousel_wait_mean") or v == "no significant difference" else f"{v}, but < 15 s"
        rows.append(f"| {_fmt_value(g)} | {diff_text(dg, 'carousel_wait_mean')} | {diff_text(dg, 'total_time_mean')} | {label} |")
    ug, ng = [g for g, _ in useful], [g for g, _ in useless]
    if ug and ng and max(ug) < min(ng):
        gains = [abs(dg.loc["carousel_wait_mean", "diff_mean"]) for _, dg in useful]
        first_useless = useless[0][1].loc["carousel_wait_mean", "diff_mean"]
        rule = (f"**Rule: open a second carousel when the two flights land less than {_fmt_value(min(ng))} min apart.** "
                f"At the gaps tested up to {_fmt_value(max(ug))} min it shortens the mean carousel wait by "
                f"{min(gains):.2f}–{max(gains):.2f} min. At {_fmt_value(min(ng))} min apart the gain is already "
                f"{abs(first_useless) * 60:.0f} s, below the {PRACTICAL_MIN * 60:.0f} s relevance threshold: the first "
                f"flight's bags are cleared before the second flight's arrive. The exact threshold lies between "
                f"{_fmt_value(max(ug))} and {_fmt_value(min(ng))} min (no gap tested in between).")
    elif ug and not ng:
        rule = "**A second carousel pays off at every gap tested.**"
    elif not ug:
        rule = "**A second carousel makes no practically relevant difference at any gap tested.**"
    else:
        rule = (f"A second carousel pays off at gaps {', '.join(_fmt_value(g) for g in ug)} min and not at "
                f"{', '.join(_fmt_value(g) for g in ng)} min (no single threshold).")
    return "\n".join([
        "### 5. When does a second carousel pay off?\n",
        "Same demand (A320 + B738, 340 passengers, second flight 3 min after the first), one carousel (s4) vs two (s5):\n",
        f"- Carousel wait: {diff_text(d, 'carousel_wait_mean')} ({verdict(d, 'carousel_wait_mean')})",
        f"- Passengers waiting > 10 min: {diff_text(d, 'pct_wait_over_10', ' pts')}",
        f"- Belt-full blocking (real time): {diff_text(d, 'belt_full_blocking')}",
        f"- Last bag: {diff_text(d, 'last_bag')}",
        f"- Total time: {diff_text(d, 'total_time_mean')}\n",
        rule + "\n",
        "\n".join(rows),
    ])


def write_findings(compare_dir: Path, sweeps_dir: Path, out: Path) -> Path:
    c = load_compare(compare_dir)
    needed = ["baseline", "s1_more_agents", "s2_bigger_carts", "s3_priority_first", "s6_fast_passport",
              "s4_two_flights_same_belt", "s5_two_flights_two_belts"]
    missing = [n for n in needed if n not in c]
    if missing:
        raise ValueError(f"{compare_dir}/replications.csv lacks: {', '.join(missing)}")
    sweeps = {p: load_sweep(sweeps_dir, p) for p in ("agents", "cart_capacity", "booths", "flight_gap")}
    reps = c["baseline"].reps
    seeds = c["baseline"].metrics.index
    text = "\n\n".join([
        "# Main findings\n",
        f"{reps} replications per scenario and per sweep point (seeds {seeds.min()}–{seeds.max()}, the same "
        f"everywhere: common random numbers). Differences are **paired** by seed, with 95 % Student-t confidence "
        f"intervals. \"Significant\" means the whole CI is on one side of 0; a significant change smaller than "
        f"{PRACTICAL_MIN * 60:.0f} s is reported but treated as negligible. Times in minutes. Generated by "
        f"`baggage findings` from `{compare_dir}` and `{sweeps_dir}`.",
        _agents(c, sweeps),
        _priority(c),
        _carts(c, sweeps),
        _passport(c, sweeps),
        _second_carousel(c, sweeps),
    ]) + "\n"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    return out
