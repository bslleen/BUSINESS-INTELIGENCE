"""Dashboard entry point: ``streamlit run dashboard/streamlit_app.py`` (from the project root).

The dashboard only calls the engine (src/baggage) and reads the files it
writes; it contains no simulation logic. Pages are in dashboard/views/.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # so that `dashboard` and `viz` are importable

import streamlit as st  # noqa: E402

from dashboard import ui  # noqa: E402
from dashboard.ui import t  # noqa: E402
from dashboard.views import compare, formal, gantt, run, sensitivity, validation  # noqa: E402


def main() -> None:
    st.set_page_config(page_title="Baggage claim", page_icon="🧳", layout="wide")
    ui.init_language()
    pages = [
        st.Page(run.page, title=t("Exécution", "Single run"), icon=":material/play_circle:", url_path="run",
                default=True),
        st.Page(compare.page, title=t("Comparaison", "Comparison"), icon=":material/compare_arrows:",
                url_path="compare"),
        st.Page(sensitivity.page, title=t("Sensibilité", "Sensitivity"), icon=":material/show_chart:",
                url_path="sensitivity"),
        st.Page(validation.page, title="Validation", icon=":material/verified:", url_path="validation"),
        st.Page(formal.page, title=t("Modèles formels", "Formal models"), icon=":material/account_tree:",
                url_path="formal"),
        st.Page(gantt.page, title=t("Gantt des bagages", "Bag Gantt"), icon=":material/view_timeline:",
                url_path="gantt"),
    ]
    page = st.navigation(pages)
    ui.language_switch()
    page.run()


main()
