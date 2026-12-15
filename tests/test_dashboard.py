"""Dashboard (Phase 8): the chart data, the Petri net player, and every page opened without a browser."""

from __future__ import annotations

import subprocess
import sys

import pandas as pd
import pytest

pytest.importorskip("streamlit")
pytest.importorskip("plotly")

from streamlit.testing.v1 import AppTest  # noqa: E402

from baggage.config import load_config  # noqa: E402
from baggage.experiment import BASELINE_PATH, SCENARIOS_DIR  # noqa: E402
from baggage.formal.petri import baggage_claim_net  # noqa: E402
from baggage.kpis import bag_table, passenger_table  # noqa: E402
from baggage.model import simulate  # noqa: E402
from dashboard import charts, ui  # noqa: E402

PAGES = ["run", "compare", "sensitivity", "validation", "formal", "gantt"]


def open_page(name: str) -> AppTest:
    """One page alone: AppTest cannot follow the links of st.navigation."""
    script = f"from dashboard import ui\nfrom dashboard.views import {name}\nui.init_language()\n{name}.page()\n"
    return AppTest.from_string(script, default_timeout=120)


@pytest.fixture(autouse=True)
def _no_files_in_the_project(tmp_path, monkeypatch):
    from dashboard.views import run

    monkeypatch.setattr(run, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(ui, "FIGURES", tmp_path / "figures")


# ---------------------------------------------------------------------- pages --

@pytest.mark.parametrize("lang, texts", [("fr", 0), ("en", 1)])
@pytest.mark.parametrize("name", PAGES)
def test_page_opens(name, lang, texts):
    at = open_page(name)
    at.session_state["lang"] = lang
    at.run()
    assert not at.exception
    titles = {"run": ("Une exécution du modèle", "One run of the model"), "compare": ("Comparer des scénarios", "Compare scenarios"),
              "sensitivity": ("Analyse de sensibilité", "Sensitivity analysis"), "validation": ("Validation", "Validation"),
              "formal": ("Modèles formels", "Formal models"),
              "gantt": ("Où passe le temps de chaque bagage ?", "Where does each bag's time go?")}
    assert at.title[0].value == titles[name][texts]


@pytest.mark.parametrize("page, tab, shown", [
    ("formal", "Automates finis", "Table de transition"), ("formal", "Chaîne de Markov", "taux min(k, 6)"),
    ("validation", "Loi de Little", "L = λW"), ("validation", "Chaîne de Markov", "Régime stationnaire"),
    ("validation", "Nombres aléatoires", "RANDU")])
def test_every_tab_opens(page, tab, shown):
    at = open_page(page)
    at.session_state[{"formal": "formal_fr", "validation": "val_fr"}[page]] = tab
    at.run()
    assert not at.exception
    text = " ".join(x.value for x in [*at.markdown, *at.subheader, *at.info])
    assert shown in text or "Pas encore de résultats" in text       # results files are not in the repository


def test_validation_without_results_offers_to_compute(tmp_path, monkeypatch):
    monkeypatch.setattr(ui, "OUTPUTS", tmp_path)
    at = open_page("validation").run()
    assert not at.exception
    assert at.info[0].value == "Pas encore de résultats." and at.button[0].label == "Calculer"


def test_whole_app_starts():
    at = AppTest.from_file(str(ui.PROJECT_ROOT / "dashboard" / "streamlit_app.py"), default_timeout=60).run()
    assert not at.exception and at.title[0].value == "Une exécution du modèle"


def test_run_page_uses_the_sliders():
    at = open_page("run").run()
    before = {m.label: m.value for m in at.metric}
    next(s for s in at.slider if s.label == "Guichets").set_value(9)
    next(b for b in at.button if b.label == "Lancer").click().run()
    assert not at.exception
    after = {m.label: m for m in at.metric}

    cfg = load_config(BASELINE_PATH).to_dict()
    cfg["passport"]["booths"] = 9
    from baggage.config import Config
    pax = passenger_table(simulate(Config.model_validate(cfg)))
    expected = pax["passport_wait"].mean() / 60
    assert after["Attente au passeport"].value == ui.num(expected) + " min" != before["Attente au passeport"]
    assert after["Attente au passeport"].delta.startswith("-")


@pytest.mark.parametrize("scenario", [p.stem for p in sorted(SCENARIOS_DIR.glob("*.yaml"))])
def test_run_and_gantt_pages_on_every_scenario(scenario):
    at = open_page("run").run()
    at.selectbox[0].set_value(scenario).run()
    next(b for b in at.button if b.label == "Lancer").click().run()
    assert not at.exception and ui.NAMES[scenario] in " ".join(m.value for m in at.markdown)
    at = open_page("gantt").run()
    at.selectbox[0].set_value(scenario).run()
    assert not at.exception


# --------------------------------------------------------------- petri player --

def click(at: AppTest, key_or_label: str) -> AppTest:
    button = next(b for b in at.button if key_or_label in (b.key, b.label))
    assert not button.disabled
    return button.click().run()


def test_petri_player_fires_undoes_and_ends():
    at = open_page("formal").run()
    enabled = lambda: {b.key for b in at.button if b.key and b.key.startswith("fire_") and not b.disabled}
    assert enabled() == {"fire_unload", "fire_passport_service"}
    for t in ("unload", "dispatch", "arrive_hall", "load_belt"):
        click(at, f"fire_{t}")
    assert "fire_pick" not in enabled() and "synchronisation" in at.info[0].value      # a bag, but no passenger
    click(at, "fire_passport_service")
    click(at, "fire_walk_to_belt")
    assert "fire_pick" in enabled()
    click(at, "Annuler")
    assert "fire_pick" not in enabled() and len(at.session_state["petri_path"]) == 5
    click(at, "Jusqu'au bout")
    assert enabled() == set() and "Marquage final" in at.success[0].value
    net = baggage_claim_net(n_bags=2, belt_capacity=1)
    m = net.m0
    for t in at.session_state["petri_path"]:
        m = net.fire(m, t)
    assert net.as_dict(m)["P_exit"] == 1
    click(at, "Recommencer")
    assert at.session_state["petri_path"] == []


# --------------------------------------------------------------------- charts --

@pytest.mark.parametrize("path", [BASELINE_PATH, SCENARIOS_DIR / "s4_two_flights_same_belt.yaml"])
def test_gantt_stages_cover_the_whole_trip(path):
    """The five stages follow each other: their sum is on-blocks -> pickup, for every bag."""
    trace = simulate(load_config(path))
    bags, pax = bag_table(trace), passenger_table(trace)
    g = charts.gantt_table(bags, pax)
    assert len(g) == len(bags)
    assert (g[charts.STAGES] >= 0).all().all()
    assert (g["hold_start"] + g[charts.STAGES].sum(axis=1) - g["picked"]).abs().max() < 1e-9
    assert (g["owner_arrives"] <= g["picked"] + 1e-9).all()


def test_histogram_counts_every_passenger_once():
    waits = pd.DataFrame({"flight": ["A", "A", "A", "B", "B"], "wait_min": [0.0, 0.5, 1.0, 2.5, 3.0]})
    fig = charts.wait_histogram(waits, 1.4, "x", "y", "m")
    assert [list(b.y) for b in fig.data] == [[2, 1, 0], [0, 0, 2]]


def test_number_format(monkeypatch):
    monkeypatch.setattr(ui, "lang", lambda: "fr")
    assert (ui.num(-1.88, 2), ui.num(0.41, 2, sign=True), ui.num(None), ui.num(-0.01)) == ("−1,88", "+0,41", "—", "0,0")


# -------------------------------------------------------------------- imports --

def test_engine_never_loads_the_dashboard_libraries():
    code = ("import sys, baggage.model, baggage.kpis, baggage.experiment, baggage.comparison, baggage.cli;"
            "print([m for m in ('streamlit', 'plotly', 'pygame') if m in sys.modules])")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"
