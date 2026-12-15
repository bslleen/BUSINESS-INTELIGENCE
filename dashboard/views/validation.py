"""Page 4: the model against theory (Erlang C, Little, Markov) and the random number tests.

Reads the results of `baggage validate`, `formal` and `rngtest`; each tab can run its command again.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from baggage.rngtests import generators
from dashboard import charts, ui
from dashboard.ui import num, t


def _load(path: str, command: str) -> pd.DataFrame | None:
    """A saved result, with a button to compute it (again). None if it does not exist yet."""
    file = ui.OUTPUTS / path
    if not file.is_file():
        st.info(t("Pas encore de résultats.", "No results yet."))
    if st.button(t("Recalculer", "Run again") if file.is_file() else t("Calculer", "Run"), key=f"cli_{command}_{path}",
                 icon=":material/refresh:", help=f"baggage {command}"):
        ui.run_cli(command)
    return pd.read_csv(file) if file.is_file() else None


def _erlang() -> None:
    df = _load("validation/mmc_vs_erlang_c.csv", "validate")
    if df is None:
        return
    inside = int(df["theory_in_ci"].sum())
    st.markdown(t(f"Le contrôle des passeports seul est une file M/M/6. La formule d'Erlang C tombe dans l'IC à 95 % de la "
                  f"simulation dans **{inside} cas sur {len(df)}**.",
                  f"Passport control alone is an M/M/6 queue. The Erlang C formula falls inside the simulation's 95 % CI in "
                  f"**{inside} of {len(df)}** checks."))
    ui.show(charts.erlang(df, {"Wq": t("Attente Wq (s)", "Wait Wq (s)"), "Lq": t("File Lq (passagers)", "Queue Lq (passengers)"),
                               "p_wait": t("P(attendre)", "P(wait)")}, t("théorie (Erlang C)", "theory (Erlang C)"),
                          t("simulation, IC 95 %", "simulation, 95 % CI"), t(",", ".")), "erlang c", df)
    table = pd.DataFrame({"ρ": df["rho"].map(lambda x: num(x, 1)), t("Indicateur", "Metric"): df["metric"].replace(
                              "p_wait", t("P(attendre)", "P(wait)")),
                          t("Théorie", "Theory"): df["theory"].map(lambda x: num(x, 4)),
                          "Simulation": [f"{num(m, 4)} ± {num(h, 4)}" for m, h in zip(df["sim_mean"], df["half_width"])],
                          t("Dans l'IC", "In the CI"): df["theory_in_ci"].map({True: "✓", False: "✗"})})
    st.dataframe(table, hide_index=True, width="stretch")


def _little() -> None:
    df = _load("validation/little_law.csv", "validate")
    if df is None:
        return
    error = f"{df['rel_error'].max():.0e}"
    st.markdown(t(f"L = λW sur les **{len(df)}** mesures (scénario × graine × zone). Plus grande erreur relative : {error}, "
                  "c'est l'arrondi de l'ordinateur. C'est une vérification du code : la loi est exacte sur toute exécution complète.",
                  f"L = λW on all **{len(df)}** measurements (scenario × seed × area). Largest relative error: {error}, the "
                  "computer's rounding. This checks the code: the law is exact on any complete run."))
    ui.show(charts.little(df, "λ × W", t("L : nombre moyen présent", "L: mean number present"), {
        "passport_queue": t("File du passeport", "Passport queue"),
        "passport_hall": t("File et guichets", "Queue and booths"),
        "carousel_area": t("Zone du tapis", "Carousel area")}), "little law", df)


def _markov() -> None:
    df = _load("formal/markov.csv", "formal")
    if df is None:
        return
    st.markdown(t(f"Régime stationnaire de la chaîne M/M/6 (ρ = 0,8). π calculé à partir de πQ = 0 égale la formule à "
                  f"{df['abs_diff'].max():.0e} près, et tombe dans l'IC de la simulation pour "
                  f"**{int(df['closed_in_ci'].sum())} états sur {len(df)}**.",
                  f"Steady state of the M/M/6 chain (ρ = 0.8). π solved from πQ = 0 equals the formula within "
                  f"{df['abs_diff'].max():.0e}, and lies inside the simulation's CI for "
                  f"**{int(df['closed_in_ci'].sum())} of {len(df)}** states."))
    ui.show(charts.markov_pi(df, t(f"k : passagers au contrôle (le dernier état regroupe k ≥ {df['k'].max()})",
                                   f"k: passengers in passport control (the last state groups k ≥ {df['k'].max()})"),
                             t("Probabilité π(k)", "Probability π(k)"), t("théorie", "theory"),
                             t("simulation, IC 95 %", "simulation, 95 % CI")), "markov steady state", df)


TESTS_FR = {"Chi-square uniformity (100 bins)": "Khi-deux, uniformité (100 classes)",
            "Kolmogorov-Smirnov vs U(0,1)": "Kolmogorov-Smirnov contre U(0,1)",
            "Runs above/below 0.5 (z)": "Suites au-dessus / au-dessous de 0,5 (z)",
            "Ljung-Box, autocorrelation lags 1-10": "Ljung-Box, autocorrélation, décalages 1 à 10",
            "Serial test, pairs (32 x 32 cells)": "Test sériel, paires (32 × 32 cases)",
            "Serial test, triples (16 x 16 x 16 cells)": "Test sériel, triplets (16 × 16 × 16 cases)"}


def _rng() -> None:
    df = _load("rngtest/rng_summary.csv", "rngtest")
    if df is None:
        return
    st.markdown(t("Chaque test est fait sur 30 échantillons de 100 000 nombres. Un bon générateur en rejette environ 1 sur 20 "
                  "par hasard : le verdict vient donc d'un second test, sur l'uniformité des 30 p-valeurs (seuil 0,01).",
                  "Each test is run on 30 samples of 100,000 numbers. A good generator still rejects about 1 in 20 by "
                  "chance, so the verdict comes from a second test on the uniformity of the 30 p-values (threshold 0.01)."))
    ok = df["verdict"].eq("passes")
    table = pd.DataFrame({
        t("Générateur", "Generator"): df["generator"].str.split(" (", regex=False).str[0],
        "Test": df["test"].map(lambda x: t(TESTS_FR.get(x, x), x)),
        t("Rejets à 5 %", "Rejections at 5 %"): [f"{r} / {n}" for r, n in zip(df["rejections_at_0.05"], df["samples"])],
        t("p-valeur du second test", "Second-level p-value"): df["second_level_p"].map(lambda p: "< 0.0001".replace(
            ".", t(",", ".")) if p < 1e-4 else num(p, 4)),
        "Verdict": ok.map({True: t("✓ réussi", "✓ passes"), False: t("✗ échoué", "✗ fails")})})
    st.dataframe(table, hide_index=True, width="stretch", height=38 + 35 * len(table))
    st.subheader(t("Triplets consécutifs (uₙ, uₙ₊₁, uₙ₊₂)", "Consecutive triples (uₙ, uₙ₊₁, uₙ₊₂)"))
    st.markdown(t("Les points de RANDU tombent sur 15 plans ; ceux de PCG64 remplissent le cube. Faire glisser pour tourner.",
                  "RANDU's points fall on 15 planes; PCG64's fill the cube. Drag to rotate."))
    samples = generators(12_000)
    for col, word, color in zip(st.columns(2), ("RANDU", "PCG64"), (charts.ORANGE, charts.BLUE)):
        with col:
            st.markdown(f"**{word}**")
            u = next(v for k, v in samples.items() if word in k)
            ui.show(charts.triples(u, color), f"triples {word}",
                    pd.DataFrame({"u0": u[:-2:3], "u1": u[1:-1:3], "u2": u[2::3]}).head(4000))


def page() -> None:
    st.title("Validation")
    names = ["Erlang C", t("Loi de Little", "Little's law"), t("Chaîne de Markov", "Markov chain"),
             t("Nombres aléatoires", "Random numbers")]
    choice = st.segmented_control("Section", names, default=names[0], label_visibility="collapsed", key=f"val_{ui.lang()}")
    {names[0]: _erlang, names[1]: _little, names[2]: _markov, names[3]: _rng}.get(choice, _erlang)()
