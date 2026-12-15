"""Page 1: one run. Parameters in the sidebar, KPI cards, histogram, timeline, animation button."""

from __future__ import annotations

import subprocess
import sys

import pandas as pd
import streamlit as st

from baggage.config import Config, load_config
from baggage.experiment import BASELINE_PATH, PROJECT_ROOT, set_param
from baggage.kpis import compute_kpis, flat_kpis, passenger_table
from baggage.model import simulate
from baggage.trace import Trace
from dashboard import charts, ui
from dashboard.ui import num, t

RUNS = ui.OUTPUTS / "dashboard"


def _sidebar() -> tuple[Config, bool]:
    """Scenario + sliders pre-filled from it. Returns the config and whether Run was pressed."""
    sb = st.sidebar
    name = sb.selectbox(t("Partir du scénario", "Start from scenario"), list(ui.scenario_paths()),
                        format_func=ui.scenario_label)
    cfg = ui.scenario_config(name)
    k = lambda p: f"run_{name}_{p}"           # one set of widgets per scenario: choosing another one resets them
    changes: dict[str, object] = {}
    with sb.form("params"):
        seed = st.number_input(t("Graine", "Seed"), 0, 100_000, cfg.seed, key=k("seed"))
        for i, f in enumerate(cfg.flights):
            changes[f"flights[{i}].n_pax"] = st.slider(t("Passagers", "Passengers") + f" {f.id}", 20, 300, f.n_pax,
                                                       key=k(f"pax{i}"))
            if i:
                changes[f"flights[{i}].on_blocks_min"] = st.slider(
                    t("Arrivée de", "Arrival of") + f" {f.id} (min)", 0.0, 60.0, float(f.on_blocks_min), 1.0, key=k(f"gap{i}"))
        st.markdown(f"**{t('Passeport', 'Passport')}**")
        changes["passport.booths"] = st.slider(t("Guichets", "Booths"), 1, 12, cfg.passport.booths, key=k("booths"))
        mean = st.slider(t("Service moyen (s)", "Mean service (s)"), 10, 120, int(cfg.passport.service.mean), key=k("serv"))
        if mean != int(cfg.passport.service.mean):
            changes["passport.service"] = f"exp({mean})"
        st.markdown(f"**{t('Piste et chariots', 'Ramp and carts')}**")
        changes["ramp.agents"] = st.slider(t("Agents de piste", "Ramp agents"), 1, 10, cfg.ramp.agents, key=k("agents"))
        changes["ramp.priority_first"] = st.toggle(t("Bagages prioritaires d'abord", "Priority bags first"),
                                                   cfg.ramp.priority_first, key=k("prio"))
        changes["carts.count"] = st.slider(t("Chariots", "Carts"), 1, 6, cfg.carts.count, key=k("carts"))
        changes["carts.capacity"] = st.slider(t("Bagages par chariot", "Bags per cart"), 10, 80, cfg.carts.capacity, 5,
                                              key=k("cap"))
        st.markdown(f"**{t('Tapis', 'Belt')}**")
        changes["belt_loading.loaders"] = st.slider(t("Bagagistes", "Loaders"), 1, 6, cfg.belt_loading.loaders, key=k("load"))
        changes["carousels[*].speed_mps"] = st.slider(t("Vitesse (m/s)", "Speed (m/s)"), 0.20, 0.80,
                                                      cfg.carousels[0].speed_mps, 0.05, key=k("speed"))
        changes["carousels[*].capacity_bags"] = st.slider(t("Capacité (bagages)", "Capacity (bags)"), 20, 200,
                                                          cfg.carousels[0].capacity_bags, 10, key=k("belt"))
        changes["passengers.grab_probability"] = st.slider(
            t("Probabilité de saisir son bagage", "Chance of grabbing one's bag"), 0.50, 1.0,
            cfg.passengers.grab_probability, 0.05, key=k("grab"))
        pressed = st.form_submit_button(t("Lancer", "Run"), type="primary", width="stretch", icon=":material/play_arrow:")

    original = cfg.to_dict()
    data = cfg.to_dict()
    for path, value in changes.items():
        set_param(data, path, value)
    modified = data != original
    data["seed"] = int(seed)
    if modified:
        data["name"] = f"{name}_custom"
    return Config.model_validate(data), pressed


def _open_animation(path) -> None:
    subprocess.Popen([sys.executable, "-m", "baggage.cli", "viz", "--trace", str(path)], cwd=PROJECT_ROOT,
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)


def _cards(k: dict, ref: dict | None) -> None:
    cards = [("carousel_wait_mean", t("Attente moyenne au tapis", "Mean carousel wait"), " min", 1),
             ("pct_wait_over_10", t("Attendent > 10 min", "Waiting > 10 min"), " %", 1),
             ("passport_wait_mean", t("Attente au passeport", "Passport wait"), " min", 1),
             ("total_time_mean", t("Temps total moyen", "Mean total time"), " min", 1),
             ("first_bag", t("Premier bagage", "First bag"), " min", 1),
             ("last_bag", t("Dernier bagage", "Last bag"), " min", 1),
             ("peak_crowd", t("Pic de foule au tapis", "Peak crowd at a belt"), "", 0),
             ("belt_full_blocking", t("Tapis plein, blocage", "Belt-full blocking"), " min", 1)]
    for row in (cards[:4], cards[4:]):
        for col, (m, label, unit, digits) in zip(st.columns(4), row):
            delta = None
            if ref is not None:
                d = round(k[m] - ref[m], digits)
                delta = f"{num(d, digits, sign=True)}{unit}" if d else None
                if delta:
                    delta = delta.replace("−", "-", 1)          # Streamlit reads the sign to colour the arrow
            col.metric(label, f"{num(k[m], digits)}{unit}", delta, delta_color="inverse", border=True)


def page() -> None:
    st.title(t("Une exécution du modèle", "One run of the model"))
    cfg, pressed = _sidebar()
    if pressed or "run_path" not in st.session_state:
        trace = simulate(cfg)
        st.session_state["run_path"] = str(trace.save(RUNS / f"{cfg.name}_seed{cfg.seed}.parquet"))
    path = st.session_state["run_path"]
    trace = Trace.load(path)
    meta = trace.meta
    kpis = compute_kpis(trace)
    flat = flat_kpis(kpis)

    is_ref = meta["scenario"] == "baseline"
    ref = None if is_ref else flat_kpis(compute_kpis(simulate(load_config(BASELINE_PATH), seed=meta["seed"])))
    left, right = st.columns([4, 1], vertical_alignment="center")
    scenario, custom = meta["scenario"].removesuffix("_custom"), meta["scenario"].endswith("_custom")
    title = ui.scenario_label(scenario) + (t(" (modifié)", " (modified)") if custom else "")
    note = "" if is_ref else t(" Les flèches comparent à la référence, même graine.",
                               " Arrows compare with the baseline, same seed.")
    left.markdown(f"**{title}**, {t('graine', 'seed')} {meta['seed']}. "
                  + t("Une seule exécution : pour conclure, utiliser la page Comparaison.",
                      "A single run: to draw conclusions, use the Comparison page.") + note)
    if right.button(t("Ouvrir l'animation", "Open animation"), icon=":material/movie:", width="stretch"):
        _open_animation(path)
        st.toast(t("L'animation s'ouvre dans une fenêtre séparée.", "The animation opens in its own window."))
    if not trace.completed:
        st.warning(t("L'exécution a atteint l'horizon avant la sortie du dernier passager : KPI incomplets.",
                     "The run reached the horizon before the last passenger left: KPIs are incomplete."))
    _cards(flat, ref)

    pax = passenger_table(trace)
    waits = pax[pax["n_bags"] > 0][["flight", "carousel_wait"]].dropna()
    waits = pd.DataFrame({"flight": waits["flight"], "wait_min": waits["carousel_wait"] / 60}).reset_index(names="passenger")
    a, b = st.columns(2)
    with a:
        st.subheader(t("Attente au tapis par passager", "Carousel wait per passenger"))
        mean = flat["carousel_wait_mean"]
        ui.show(charts.wait_histogram(waits, mean, t("Attente (min)", "Wait (min)"), t("Passagers", "Passengers"),
                                      f"{t('moyenne', 'mean')} {num(mean)} min"), "wait histogram", waits)
        st.subheader(t("Livraison par vol", "Delivery per flight"))
        targets = kpis["targets"]
        ok = lambda x: "" if x is None else ("✓" if x else "✗")
        st.dataframe(pd.DataFrame([{
            t("Vol", "Flight"): fid, t("Bagages", "Bags"): f["n_bags"],
            t("Premier (min)", "First (min)"): f"{num(f['first_bag_min'])} {ok(f['first_bag_within_target'])}",
            t("Dernier (min)", "Last (min)"): f"{num(f['last_bag_min'])} {ok(f['last_bag_within_target'])}",
            t("Attente (min)", "Wait (min)"): num(f["mean_carousel_wait_min"]),
        } for fid, f in kpis["flights"].items()]), hide_index=True, width="stretch")
        st.caption(t(f"✓ : dans la cible de référence (premier ≤ {targets['first_bag_min']:g} min, dernier ≤ "
                     f"{targets['last_bag_min']:g} min après l'arrivée). Ce ne sont pas des normes officielles.",
                     f"✓: within the reference target (first ≤ {targets['first_bag_min']:g} min, last ≤ "
                     f"{targets['last_bag_min']:g} min after on-blocks). These are not official standards."))
    with b:
        from viz.interpolate import Scene           # exact counts over time, the same as in the animation

        scene = Scene(trace)
        series = pd.DataFrame({"t_min": scene.series_t / 60, **scene.series})
        st.subheader(t("Au fil du temps", "Over time"))
        ui.show(charts.timeline(series, {"queue": t("File du passeport (passagers)", "Passport queue (passengers)"),
                                         "waiting": t("Passagers au tapis", "Passengers at the belt"),
                                         "belt": t("Bagages sur le tapis", "Bags on the belt")},
                                t("Temps depuis l'arrivée (min)", "Time since on-blocks (min)")), "timeline", series)
