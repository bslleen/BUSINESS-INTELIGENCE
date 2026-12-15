"""Page 2: several scenarios, R replications each, same seeds (common random numbers)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from baggage.comparison import build_comparisons
from baggage.experiment import Replications, replicate, summarize
from baggage.findings import relevant, significant
from dashboard import charts, ui
from dashboard.ui import num, t

DEFAULT = ["s1_more_agents", "s4_two_flights_same_belt", "s5_two_flights_two_belts", "s6_fast_passport",
           "s9_three_loaders"]


@st.cache_data(show_spinner=False, max_entries=60)
def _replicate(name: str, reps: int, config_text: str) -> Replications:
    """Cached by scenario, R and the content of the config (so editing the YAML file invalidates it)."""
    return replicate(ui.scenario_config(name), reps, jobs=1, name=name)


def run_scenarios(names: list[str], reps: int) -> dict[str, Replications]:
    bar, out = st.progress(0.0), {}
    for i, name in enumerate(names):
        bar.progress(i / len(names), text=ui.scenario_label(name))
        out[name] = _replicate(name, reps, str(ui.scenario_config(name).to_dict()))
    bar.empty()
    return out


def verdict(d: pd.DataFrame, metric: str, judged: bool) -> tuple[str, str]:
    """(text, tone). The method of PLAN.md §7: significant AND at least 15 s for a waiting time."""
    if not judged:
        return t("effet imposé (stress)", "imposed effect (stress)"), "imposed"
    if not significant(d, metric):
        return t("pas de différence significative", "no significant difference"), "neutral"
    if not relevant(d, metric):
        return t("significatif mais < 15 s", "significant but < 15 s"), "neutral"
    v = d.loc[metric, "verdict"]
    if v.endswith("better"):
        return t("✓ mieux", "✓ better"), "good"
    if v.endswith("worse"):
        return t("✗ moins bien", "✗ worse"), "bad"
    return t("différence significative", "significant difference"), "imposed"


def page() -> None:
    st.title(t("Comparer des scénarios", "Compare scenarios"))
    with st.form("compare"):
        a, b, c = st.columns([5, 2, 1], vertical_alignment="bottom")
        names = a.multiselect(t("Scénarios (la référence s0 est toujours incluse)", "Scenarios (baseline s0 is always included)"),
                              [n for n in ui.scenario_paths() if n != "baseline"], DEFAULT, format_func=ui.scenario_label)
        reps = b.slider(t("Réplications R", "Replications R"), 5, 100, 40, 5)
        pressed = c.form_submit_button(t("Lancer", "Run"), type="primary", width="stretch")
    if pressed or "compare_request" not in st.session_state:
        st.session_state["compare_request"] = (sorted(names), reps)
    names, reps = st.session_state["compare_request"]
    results = run_scenarios(["baseline", *names], reps)

    metric = st.selectbox(t("Indicateur des graphiques", "KPI shown in the charts"), list(ui.METRICS),
                          format_func=ui.metric_label)
    summaries = {n: summarize(r, list(ui.METRICS)) for n, r in results.items()}
    base_label = ui.scenario_label("baseline")

    rel = {n: s.loc["carousel_wait_mean", "rel_half_width"] for n, s in summaries.items()}
    weak = [ui.short(n) for n, x in rel.items() if x > 0.05]
    if weak:
        st.info(t(f"R = {reps} est un peu faible pour {', '.join(weak)} : la demi-largeur de l'IC de l'attente dépasse 5 % "
                  "de la moyenne.", f"R = {reps} is a little low for {', '.join(weak)}: the CI half-width of the wait is "
                  "above 5 % of the mean."))

    left, right = st.columns(2)
    with left:
        st.subheader(t("Moyenne et IC à 95 %", "Mean and 95 % CI"))
        means = pd.DataFrame([{"label": ui.scenario_label(n), "mean": s.loc[metric, "mean"],
                               "half_width": s.loc[metric, "half_width"], "text": num(s.loc[metric, "mean"], 2)}
                              for n, s in summaries.items()])
        ui.show(charts.means_bar(means, ui.metric_label(metric), base_label), f"means {metric}",
                means.drop(columns="text"))
    with right:
        st.subheader(t("Attente au tapis, tous les passagers", "Carousel wait, every passenger"))
        q = {n: np.percentile(r.carousel_waits, [5, 25, 50, 75, 95]) for n, r in results.items()}
        boxes = pd.DataFrame([{"label": ui.scenario_label(n), **dict(zip(("p5", "q1", "median", "q3", "p95"), v))}
                              for n, v in q.items()])
        ui.show(charts.wait_boxes(boxes, t("Attente (min) ; moustaches : 5e et 95e centiles",
                                           "Wait (min); whiskers: 5th and 95th percentiles"), base_label), "wait boxes", boxes)

    if names:
        st.subheader(t("Différence appariée (mêmes graines), IC à 95 %", "Paired difference (same seeds), 95 % CI"))
        rows = []
        for c in build_comparisons(results):
            d = c.diff.loc[metric]
            text, tone = verdict(c.diff, metric, c.show_verdict)
            rows.append({"label": f"{ui.short(c.scenario)} − {ui.short(c.reference)}", "diff": d["diff_mean"],
                         "low": d["diff_ci_low"], "high": d["diff_ci_high"], "verdict": text, "tone": tone})
        paired = pd.DataFrame(rows)
        ui.show(charts.paired_dots(paired, t("Différence : ", "Difference: ") + ui.metric_label(metric),
                                   metric in charts.TIME_METRICS, t("moins de 15 s", "under 15 s")),
                f"paired {metric}", paired.drop(columns="tone"))
        st.caption(t("Un verdict n'est donné qu'aux leviers de l'aéroport et à s5 − s4 (même demande). Les scénarios de stress "
                     "imposent des conditions plus difficiles : être moins bien n'est pas une conclusion.",
                     "Only levers the airport controls, and s5 − s4 (same demand), get a verdict. Stress scenarios impose "
                     "harder conditions: being worse is not a finding."))

    st.subheader(t("Tous les indicateurs, moyenne ± demi-largeur de l'IC", "All KPIs, mean ± CI half-width"))
    table = pd.DataFrame({ui.short(n): [f"{num(s.loc[m, 'mean'], 2)} ± {num(s.loc[m, 'half_width'], 2)}" for m in ui.METRICS]
                          for n, s in summaries.items()}, index=[ui.metric_label(m) for m in ui.METRICS])
    st.dataframe(table, width="stretch", height=38 + 35 * len(table))
    raw = pd.concat([r.metrics.reset_index().assign(scenario=n) for n, r in results.items()])
    st.download_button(t("CSV : toutes les réplications", "CSV: every replication"), raw.to_csv(index=False).encode(),
                       "replications.csv", "text/csv", on_click="ignore", icon=":material/download:")
