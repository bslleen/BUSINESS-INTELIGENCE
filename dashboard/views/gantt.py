"""Page 5: one row per bag, one colour per stage, from aircraft arrival to pickup."""

from __future__ import annotations

import streamlit as st

from baggage.kpis import bag_table, passenger_table
from baggage.model import simulate
from baggage.trace import Trace
from dashboard import charts, ui
from dashboard.ui import num, t


def page() -> None:
    st.title(t("Où passe le temps de chaque bagage ?", "Where does each bag's time go?"))
    last = st.session_state.get("run_path")
    sources = (["last"] if last else []) + list(ui.scenario_paths())
    a, b, c, d = st.columns([3, 1, 2, 2])
    source = a.selectbox(t("Exécution", "Run"), sources, format_func=lambda s: (
        t("Dernière exécution de la page 1", "Last run of page 1") if s == "last" else ui.scenario_label(s)))
    seed = b.number_input(t("Graine", "Seed"), 0, 100_000, 1, disabled=source == "last")
    trace = Trace.load(last) if source == "last" else simulate(ui.scenario_config(source), seed=int(seed))
    table = charts.gantt_table(bag_table(trace), passenger_table(trace))

    flights = [f["id"] for f in trace.meta["layout"]["flights"]]
    chosen = c.multiselect(t("Vols", "Flights"), flights, flights, key=f"gantt_{'_'.join(flights)}")
    orders = {"unloaded": t("ordre de déchargement", "unloading order"), "picked": t("heure de récupération", "pickup time"),
              "belt": t("temps passé sur le tapis", "time on the belt")}
    order = d.selectbox(t("Trier par", "Sort by"), list(orders), format_func=orders.get)
    table = table[table["flight"].isin(chosen)]
    if table.empty:
        st.info(t("Aucun bagage à afficher.", "No bag to show."))
        return
    table = table.sort_values({"unloaded": "cart_start", "picked": "picked", "belt": "belt"}[order]).reset_index(drop=True)

    names = {"hold": t("en soute", "in the hold"), "cart": t("sur chariot, au poste", "on a cart, at the stand"),
             "transit": t("en route", "in transit"), "hall": t("en salle, avant le tapis", "in the hall, before the belt"),
             "belt": t("sur le tapis", "on the belt")}
    longest = max(charts.STAGES, key=lambda s: table[s].mean())
    early = (table["owner_arrives"] < table["belt_start"]).mean() * 100
    st.markdown(t(f"L'étape la plus longue est **{names[longest]}** ({num(table[longest].mean())} min en moyenne). "
                  f"Pour **{num(early, 0)} %** des bagages, le propriétaire est au tapis avant son bagage.",
                  f"The longest stage is **{names[longest]}** ({num(table[longest].mean())} min on average). For "
                  f"**{num(early, 0)} %** of the bags, the owner is at the belt before the bag."))
    st.subheader(t("Durée moyenne de chaque étape", "Mean length of each stage"))
    means = table[charts.STAGES].mean().rename("mean_min").rename_axis("stage").reset_index()
    ui.show(charts.stage_means(table, names, t("Minutes par bagage", "Minutes per bag"),
                               [f"{num(m)} min" for m in means["mean_min"]]), "stage means", means)
    st.subheader(t(f"{len(table)} bagages, une ligne par bagage", f"{len(table)} bags, one row per bag"))
    ui.show(charts.gantt(table, names, t("Temps depuis le début (min)", "Time since the start (min)"),
                         t("Bagages", "Bags"), t("le propriétaire arrive au tapis", "the owner reaches the belt")),
            "bag gantt", table)
