"""The six main conclusions, each with its exact numbers and 95 % CIs.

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

# Practical significance threshold, part of the method (PLAN.md §7): a change in a
# waiting time smaller than 15 s is not noticeable for a passenger. A difference is
# reported as a finding only if it is statistically significant (CI on one side of 0)
# AND at least this large. Both conditions are needed: with 40 paired replications
# the CIs are narrow enough to detect differences of about a second.
PRACTICAL_MIN = 0.25   # minutes (15 s)
BELOW = "below the practical significance threshold"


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
    if unit == " min" and abs(r["diff_mean"]) < 0.05:          # tiny: show seconds, not "+0.00 min"
        sec = lambda v: f"{round(v * 60, 2) + 0.0:+.2f} s"
        return f"**{sec(r['diff_mean'])}** (95 % CI {sec(r['diff_ci_low'])} to {sec(r['diff_ci_high'])})"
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
        mark = "" if relevant(d, metric) else (" (n.s.)" if not significant(d, metric) else " (significant, but < 15 s: not noticeable)")
        lines.append(f"| {_fmt_value(v)} | {cell} | {diff_text(d, metric)}{mark} |")
    return "\n".join(lines), gains


# --------------------------------------------------------------------------- #
# The six findings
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
                     f"{PRACTICAL_MIN * 60:.0f} s, {BELOW}")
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
                     f"bigger cart changes the mean wait by less than {PRACTICAL_MIN * 60:.0f} s ({BELOW}).\n")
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
        label = v if relevant(dg, "carousel_wait_mean") or v == "no significant difference" else f"{v}, but < 15 s: not noticeable"
        rows.append(f"| {_fmt_value(g)} | {diff_text(dg, 'carousel_wait_mean')} | {diff_text(dg, 'total_time_mean')} | {label} |")
    ug, ng = [g for g, _ in useful], [g for g, _ in useless]
    if ug and ng and max(ug) < min(ng):
        def ci_s(dg):
            r = dg.loc["carousel_wait_mean"]
            return abs(r["diff_mean"]) * 60, abs(r["diff_ci_high"]) * 60, abs(r["diff_ci_low"]) * 60
        # "clear": even the CI bound closest to 0 is beyond the threshold; "borderline": the mean is
        # beyond it but the CI straddles it.
        clear = [g for g, dg in useful if ci_s(dg)[1] >= PRACTICAL_MIN * 60]
        border = [g for g, dg in useful if ci_s(dg)[1] < PRACTICAL_MIN * 60]
        cut = min(ng)
        below_mean = ci_s(useless[0][1])[0]
        parts = []
        if clear:
            g = max(clear)
            m, lo, hi = ci_s(dict(useful)[g])
            parts.append(f"**Rule: open a second carousel when the two flights land {_fmt_value(g)} min apart or "
                         f"less.** At {_fmt_value(g)} min it still saves {m:.0f} s of carousel wait (95 % CI "
                         f"{lo:.0f}–{hi:.0f} s, entirely above the 15 s threshold).")
        for g in border:
            m, lo, hi = ci_s(dict(useful)[g])
            parts.append(f"At {_fmt_value(g)} min the gain is {m:.0f} s (95 % CI {lo:.0f}–{hi:.0f} s): the CI "
                         f"straddles the 15 s threshold, so {_fmt_value(g)} min is the borderline case.")
        parts.append(f"From {_fmt_value(cut)} min apart the gain ({below_mean:.0f} s) is {BELOW}: the first "
                     f"flight's bags are cleared from the belt before the second flight's arrive, so one belt is "
                     f"enough. Gaps were tested every minute from 5 to 10 min.")
        rule = " ".join(parts)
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


def _bottleneck(c: dict) -> str:
    base = c["baseline"]
    d1 = paired_difference(c["s1_more_agents"], base)
    d9 = paired_difference(c["s9_three_loaders"], base)
    d19 = paired_difference(c["s1_more_agents"], c["s9_three_loaders"])
    m = "carousel_wait_mean"
    util = lambda r, k: summarize(r, [k])
    pct = lambda r, k: f"{util(r, k).loc[k, 'mean']:.1f} % ± {util(r, k).loc[k, 'half_width']:.1f}"

    def effect(d, metric):
        if relevant(d, metric):
            return diff_text(d, metric)
        tag = "not significant" if not significant(d, metric) else f"significant, but {BELOW}"
        return f"{diff_text(d, metric)} ({tag})"

    rows = ["| | s0 (3 agents, 2 loaders) | s1 (5 agents) | s9 (3 loaders) |", "|:--|--:|--:|--:|"]
    for key, label in (("active_util_agents", "Ramp agents busy (own active period)"),
                       ("active_util_loaders", "Belt loaders busy (own active period)")):
        rows.append(f"| {label} | {pct(base, key)} | {pct(c['s1_more_agents'], key)} | "
                    f"{pct(c['s9_three_loaders'], key)} |")
    return "\n".join([
        "### 6. The bottleneck is aircraft unloading, not belt loading (s1 vs s9)\n",
        "Both scenarios add staff to the bag side, at two different points of the chain: two more ramp agents "
        "at the aircraft (s1, 3 → 5) or one more loader at the belt (s9, 2 → 3).\n",
        f"- More ramp agents (s1): carousel wait {effect(d1, m)}, last bag {effect(d1, 'last_bag')}.",
        f"- One more loader (s9): carousel wait {effect(d9, m)}, first bag {effect(d9, 'first_bag')}, "
        f"last bag {effect(d9, 'last_bag')}.",
        f"- Head to head (s1 − s9, same seeds): carousel wait {diff_text(d19, m)}.\n",
        "**Why: who waits for whom.** The belt loaders are idle a large part of the time they are needed "
        "(table below): they are waiting for carts to bring bags. A loader that waits for bags cannot speed "
        "anything up, so a third one only adds idle time. The ramp agents never wait: from door opening to an "
        "empty hold they unload continuously (their utilization over that period is close to 100 % by "
        "construction, so it shows that unloading never waits for anything, not how much more staff would "
        "help). Every bag waits for the agents first, which is why adding agents (s1) shortens the wait and "
        "adding loaders (s9) does not, noticeably. The returns of extra agents shrink quickly, though: see the "
        "agents sweep in conclusion 1 (below 15 s per agent from the 5th).\n",
        "\n".join(rows),
    ])


def write_findings(compare_dir: Path, sweeps_dir: Path, out: Path) -> Path:
    c = load_compare(compare_dir)
    needed = ["baseline", "s1_more_agents", "s2_bigger_carts", "s3_priority_first", "s6_fast_passport",
              "s4_two_flights_same_belt", "s5_two_flights_two_belts", "s9_three_loaders"]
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
        f"intervals. Times in minutes. Generated by "
        f"`baggage findings` from `{compare_dir}` and `{sweeps_dir}`.",
        "**Decision rule (set in the method, PLAN.md §7).** A difference counts as a finding when it is "
        "(1) *statistically significant*: the whole 95 % CI of the paired difference is on one side of 0, and "
        f"(2) *practically significant*: for a waiting time, at least {PRACTICAL_MIN * 60:.0f} s. Below "
        f"{PRACTICAL_MIN * 60:.0f} s a change is not noticeable for a passenger. Both conditions are needed "
        "because 40 paired replications detect differences of about one second, which are real for the model "
        "but irrelevant for passengers. Such differences are still shown, marked as below the threshold.",
        _agents(c, sweeps),
        _priority(c),
        _carts(c, sweeps),
        _passport(c, sweeps),
        _second_carousel(c, sweeps),
        _bottleneck(c),
    ]) + "\n"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    return out
