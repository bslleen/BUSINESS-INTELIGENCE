"""Page 3: one parameter over a range, everything else fixed, mean with its CI band."""

from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from baggage.experiment import sweep_runs, summarize
from dashboard import charts, ui
from dashboard.ui import num, t

# path -> (fr, en, min, max, step, default range, needs two flights)
PARAMS = {
    "passport.booths": ("Guichets de passeport", "Passport booths", 1, 12, 1, (2, 8), False),
    "ramp.agents": ("Agents de piste", "Ramp agents", 1, 10, 1, (2, 6), False),
    "carts.capacity": ("Bagages par chariot", "Bags per cart", 10, 80, 10, (20, 60), False),
    "carts.count": ("Nombre de chariots", "Number of carts", 1, 6, 1, (1, 5), False),
    "belt_loading.loaders": ("Bagagistes au tapis", "Belt loaders", 1, 6, 1, (1, 4), False),
    "carousels[*].speed_mps": ("Vitesse du tapis (m/s)", "Belt speed (m/s)", 0.2, 0.8, 0.05, (0.3, 0.6), False),
    "flights[1].on_blocks_min": ("Écart entre les deux vols (min)", "Gap between the two flights (min)", 0, 30, 1,
                                 (0, 10), True),
}
MAX_POINTS = 15


def current_value(cfg, path: str):
    """The value of ``path`` in a config (first element for a [*] list)."""
    node = cfg
    for part in path.replace("[*]", "[0]").split("."):
        key, _, index = part.partition("[")
        node = getattr(node, key)
        if index:
            node = node[int(index[:-1])]
    return node


@st.cache_data(show_spinner=False, max_entries=40)
def _sweep(scenario: str, path: str, values: tuple, reps: int, config_text: str) -> pd.DataFrame:
    runs = sweep_runs(ui.scenario_config(scenario), path, list(values), reps, jobs=1)
    return pd.concat([summarize(r, list(ui.METRICS)).rename_axis("metric").reset_index().assign(value=v)
                      for v, r in runs.items()], ignore_index=True)


def page() -> None:
    st.title(t("Analyse de sensibilité", "Sensitivity analysis"))
    st.markdown(t("Un paramètre varie, les autres restent fixes. Chaque point utilise les mêmes graines.",
                  "One parameter varies, the others stay fixed. Every point uses the same seeds."))
    a, b, c, d = st.columns([2, 2, 3, 2])
    path = a.selectbox(t("Paramètre", "Parameter"), list(PARAMS), format_func=lambda p: t(*PARAMS[p][:2]))
    fr, en, lo, hi, step, default, two = PARAMS[path]
    scenarios = [n for n in ui.scenario_paths() if not two or len(ui.scenario_config(n).flights) > 1]
    scenario = b.selectbox(t("Scénario de départ", "Starting scenario"), scenarios, format_func=ui.scenario_label,
                           key=f"sens_scen_{two}")
    start, end = c.slider(t("Plage", "Range"), lo, hi, default, step, key=f"sens_range_{path}")
    reps = d.slider(t("Réplications R", "Replications R"), 5, 60, 20, 5)
    values = np.round(np.arange(start, end + step / 2, step), 4)
    if len(values) > MAX_POINTS:
        values = values[np.unique(np.linspace(0, len(values) - 1, MAX_POINTS).round().astype(int))]
    if len(values) < 2:
        st.warning(t("Choisir une plage avec au moins deux valeurs.", "Choose a range with at least two values."))
        return
    values = tuple(float(v) if isinstance(step, float) else int(v) for v in values)

    cfg = ui.scenario_config(scenario)
    with st.spinner(t("Simulation…", "Simulating…")):
        df = _sweep(scenario, path, values, reps, str(cfg.to_dict()))
    now = float(current_value(cfg, path))
    digits = 2 if isinstance(step, float) else 0
    label = t(fr, en)
    for col, key, default_metric, color in zip(st.columns(2), ("left", "right"), ("carousel_wait_mean", "total_time_mean"),
                                               (charts.BLUE, charts.ORANGE)):
        with col:
            m = st.selectbox(t("Indicateur", "KPI"), list(ui.METRICS), list(ui.METRICS).index(default_metric),
                             format_func=ui.metric_label, key=f"sens_metric_{key}")
            part = df[df["metric"] == m][["value", "mean", "ci_low", "ci_high"]]
            ui.show(charts.sweep_line(part, label, ui.metric_label(m), color, now,
                                      f"{t('valeur du scénario :', 'scenario value:')} {num(now, digits)}"),
                    f"sweep {key} {path} {m}", part)
    st.caption(t("Bande : intervalle de confiance à 95 %. Les deux graphiques ont des échelles différentes.",
                 "Band: 95 % confidence interval. The two charts have different scales."))
