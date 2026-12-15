"""Shared by every page: language, scenarios, number format, and how a chart is shown and exported."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

from baggage.config import Config, load_config
from baggage.experiment import BASELINE_PATH, PROJECT_ROOT, SCENARIOS_DIR
from viz.labels import NAMES

OUTPUTS = PROJECT_ROOT / "outputs"
FIGURES = PROJECT_ROOT / "report" / "figures"

# KPI -> (French label, English label)
METRICS = {
    "carousel_wait_mean": ("Attente au tapis, moyenne (min)", "Carousel wait, mean (min)"),
    "carousel_wait_p95": ("Attente au tapis, 95e centile (min)", "Carousel wait, p95 (min)"),
    "pct_wait_over_5": ("Passagers qui attendent > 5 min (%)", "Passengers waiting > 5 min (%)"),
    "pct_wait_over_10": ("Passagers qui attendent > 10 min (%)", "Passengers waiting > 10 min (%)"),
    "passport_wait_mean": ("Attente au passeport, moyenne (min)", "Passport wait, mean (min)"),
    "total_time_mean": ("Temps total, moyenne (min)", "Total time, mean (min)"),
    "first_bag": ("Premier bagage (min)", "First bag (min)"),
    "last_bag": ("Dernier bagage (min)", "Last bag (min)"),
    "belt_full_blocking": ("Blocage, tapis plein (min)", "Belt-full blocking (min)"),
    "peak_bags_on_belt": ("Pic de bagages sur un tapis", "Peak bags on a belt"),
    "peak_crowd": ("Pic de foule à un tapis (passagers)", "Peak crowd at a carousel (passengers)"),
}


# ------------------------------------------------------------------ language --

def init_language() -> None:
    if "lang" not in st.session_state:
        st.session_state["lang"] = load_config(BASELINE_PATH).lang


def language_switch() -> None:
    current = st.session_state["lang"]
    chosen = st.sidebar.radio("Langue / Language", ["fr", "en"], index=["fr", "en"].index(current), horizontal=True,
                              format_func={"fr": "Français", "en": "English"}.get)
    if chosen != current:
        st.session_state["lang"] = chosen
        st.rerun()


def lang() -> str:
    return st.session_state.get("lang", "fr")


def t(fr: str, en: str) -> str:
    return fr if lang() == "fr" else en


def num(x: float | None, digits: int = 1, sign: bool = False) -> str:
    """Decimal comma in French, true minus sign, '—' when undefined."""
    if x is None or pd.isna(x):
        return "—"
    txt = f"{round(float(x), digits) + 0.0:{'+' if sign else ''}.{digits}f}".replace("-", "−")
    return txt.replace(".", ",") if lang() == "fr" else txt


def metric_label(m: str) -> str:
    return t(*METRICS[m])


# ----------------------------------------------------------------- scenarios --

def scenario_paths() -> dict[str, Path]:
    return {"baseline": BASELINE_PATH, **{p.stem: p for p in sorted(SCENARIOS_DIR.glob("*.yaml"))}}


def short(name: str) -> str:
    return "s0" if name == "baseline" else name.split("_")[0]


def scenario_label(name: str) -> str:
    if lang() == "fr":
        return f"{short(name)} · {NAMES.get(name, name)}"
    return f"{short(name)} · " + (name if name == "baseline" else name.split("_", 1)[1].replace("_", " "))


def scenario_config(name: str) -> Config:
    return load_config(scenario_paths()[name])


# ------------------------------------------------------------ show and export --

def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def _export(name: str, data: pd.DataFrame | None, make_images) -> None:
    """One row of export buttons. Images are made on demand, saved to report/figures/, then offered."""
    slug, key = _slug(name), f"export_{_slug(name)}"
    with st.popover(t("Exporter / tableau", "Export / table"), icon=":material/download:"):
        if data is not None:
            st.download_button("CSV", data.to_csv(index=False).encode("utf-8"), f"{slug}.csv", "text/csv",
                               key=f"{key}_csv", on_click="ignore")
        if st.button(t("Créer PNG et SVG", "Make PNG and SVG"), key=f"{key}_make"):
            try:
                images = make_images()
            except Exception as exc:        # kaleido without Chrome, or no Graphviz: the page must survive
                st.error(t("Export impossible : ", "Export failed: ") + str(exc).splitlines()[0])
            else:
                FIGURES.mkdir(parents=True, exist_ok=True)
                for fmt, content in images.items():
                    path = FIGURES / f"dash_{slug}.{fmt}"
                    path.write_bytes(content)
                    st.download_button(fmt.upper(), content, path.name, key=f"{key}_{fmt}", on_click="ignore")
                st.caption(t("Enregistré dans", "Saved in") + f" report/figures/dash_{slug}.png, .svg")
        if data is not None:
            st.dataframe(data, hide_index=True, height=min(38 + 35 * len(data), 320))


def show(fig, name: str, data: pd.DataFrame | None = None) -> None:
    """A Plotly chart with its table view and exports. ``name`` must be unique on the page."""
    fig.update_layout(separators=", " if lang() == "fr" else ".,")
    st.plotly_chart(fig, theme=None, key=f"chart_{_slug(name)}", config={"displaylogo": False}, width="stretch")

    def images():
        w = 1100
        return {f: fig.to_image(format=f, width=w, height=fig.layout.height or 420, scale=2 if f == "png" else 1)
                for f in ("png", "svg")}

    _export(name, data, images)


def show_graph(g, name: str, data: pd.DataFrame | None = None, width: str | int = "stretch") -> None:
    """A Graphviz diagram (drawn in the browser) with exports (these need the `dot` program)."""
    st.graphviz_chart(g, width=width)
    _export(name, data, lambda: {f: g.pipe(format=f) for f in ("png", "svg")})


def run_cli(*args: str) -> None:
    """Run a `baggage` command in its own process (it uses several processes itself)."""
    with st.spinner("baggage " + " ".join(args)):
        out = subprocess.run([sys.executable, "-m", "baggage.cli", *args], cwd=PROJECT_ROOT, capture_output=True,
                             text=True)
    if out.returncode:
        st.error(out.stderr[-1500:])
    else:
        st.rerun()
