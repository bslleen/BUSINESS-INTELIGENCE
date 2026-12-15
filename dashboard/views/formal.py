"""Page 4b: state machines, the Petri net player, and the Markov chain."""

from __future__ import annotations

import random
from dataclasses import replace

import pandas as pd
import streamlit as st

from baggage.formal import diagrams
from baggage.formal.fsm import MACHINES
from baggage.formal.petri import PetriNet, analyse, baggage_claim_net
from dashboard import ui
from dashboard.ui import t

ENABLED = "#0a7d1c"

TRANSITIONS = {           # name -> (fr, en)
    "unload": ("Décharger un bagage", "Unload a bag"),
    "dispatch": ("Faire partir le chariot", "Send the cart"),
    "arrive_hall": ("Chariot arrivé en salle", "Cart reaches the hall"),
    "load_belt": ("Poser sur le tapis", "Put on the belt"),
    "passport_service": ("Contrôler le passeport", "Check the passport"),
    "walk_to_belt": ("Passager arrivé au tapis", "Passenger at the belt"),
    "pick": ("Récupérer un bagage", "Pick up a bag"),
    "exit": ("Sortir", "Leave"),
}
PLACES_FR = {"P_hold": "soute", "P_cart": "chariot", "P_transit": "transit", "P_hall": "salle", "P_belt": "tapis",
             "P_picked": "récupérés", "P_pax_passport": "passager\nau passeport", "P_pax_walk": "passager\nen marche",
             "P_pax_waiting": "passager\nau tapis", "P_exit": "sorti", "R_agents": "agents\nlibres",
             "R_carts": "chariots\nlibres", "R_loaders": "bagagistes\nlibres", "R_booths": "guichets\nlibres",
             "R_belt_free": "places libres\nau tapis"}


# ------------------------------------------------------------------ automata --

def _automata() -> None:
    names = {"pax": t("Passager", "Passenger"), "bag": t("Bagage", "Bag"), "cart": t("Chariot", "Cart"),
             "flight": t("Vol", "Flight"), "loader": t("Bagagiste", "Belt loader")}
    key = st.radio(t("Automate", "State machine"), list(names), format_func=names.get, horizontal=True)
    fsm = MACHINES[key]
    left, right = st.columns([2, 3])
    with left:
        table = pd.DataFrame([{t("État", "State"): x.source, t("Événement", "Event"): x.event, t("Condition", "Guard"): x.guard or "",
                               t("État suivant", "Next state"): x.target} for x in fsm.transitions])
        ui.show_graph(diagrams.fsm_diagram(fsm, names[key], "TB"), f"fsm {key}", table, width="content")
    with right:
        st.subheader(t("Table de transition", "Transition table"))
        st.dataframe(table, hide_index=True, width="stretch",
                     column_config={c: st.column_config.Column(width=w)
                                    for c, w in zip(table.columns, (185, 165, 105, 160))})
        file = ui.OUTPUTS / "formal" / "fsm_conformity.csv"
        if file.is_file():
            d = pd.read_csv(file)
            d = d[d["machine"] == fsm.name]
            n = f"{int(d['events'].sum()):,}".replace(",", t(" ", ","))
            st.metric(t("Événements simulés refusés par l'automate", "Simulated events rejected by the machine"),
                      f"{int(d['rejected'].sum())} / {n}", border=True)


# ----------------------------------------------------------------- petri net --

def petri_graph(net: PetriNet, marking: tuple):
    """The net with the tokens of ``marking``; transitions that can fire are green."""
    tokens = dict(zip(net.places, marking))
    g = diagrams.petri_diagram(replace(net, initial=tokens), "")
    # Streamlit fixes the text size inside a diagram, so compact shapes are what makes the text readable.
    g.attr(label="", ranksep="0.15", nodesep="0.15", pad="0.05")
    for p in net.places:
        g.node(p, width="0.85", fontsize="10")
    for name in net.transitions:
        g.node(f"t_{name}", name, fontsize="10", width="0.5", margin="0.05,0.04")
    if ui.lang() == "fr":
        for p, name in PLACES_FR.items():
            dots = diagrams._tokens(tokens[p])
            g.node(p, f"{name}\n{dots}" if dots else name)
    for name in net.enabled(marking):
        g.node(f"t_{name}", name, fillcolor=ENABLED, color=ENABLED)
    return g


@st.cache_resource(show_spinner=False)
def _analysis(n_bags: int, capacity: int):
    net = baggage_claim_net(n_bags=n_bags, belt_capacity=capacity)
    return net, analyse(net, n_bags, capacity)


def _player() -> None:
    a, b, _ = st.columns([1, 1, 3])
    n_bags = a.slider(t("Bagages du passager", "Passenger's bags"), 1, 3, 2)
    capacity = b.slider(t("Places sur le tapis", "Places on the belt"), 1, 3, 1)
    net, result = _analysis(n_bags, capacity)
    rg = result["graph"]
    state = st.session_state
    if state.get("petri_net") != (n_bags, capacity):
        state["petri_net"], state["petri_path"] = (n_bags, capacity), []
    path: list[str] = state["petri_path"]                    # the fired transitions; the marking follows from them
    markings = [net.m0]
    for name in path:
        markings.append(net.fire(markings[-1], name))
    marking = markings[-1]
    enabled = net.enabled(marking)
    number = {m: i for i, m in enumerate(rg.markings)}

    def fire(name: str) -> None:
        state["petri_path"] = [*path, name]

    def play_random(to_end: bool) -> None:
        m, steps = marking, []
        while net.enabled(m):
            steps.append(random.choice(net.enabled(m)))     # noqa: S311  (a toy player, not the simulation)
            m = net.fire(m, steps[-1])
            if not to_end:
                break
        state["petri_path"] = [*path, *steps]

    diagram = st.container()
    with st.container(border=True):
        st.markdown(t("**Tirer une transition**", "**Fire a transition**"))
        columns = st.columns(4)
        for i, (name, label) in enumerate(TRANSITIONS.items()):
            columns[i % 4].button(t(*label), key=f"fire_{name}", disabled=name not in enabled, on_click=fire, args=(name,),
                                  width="stretch", help=name)
        c1, c2, c3, c4 = st.columns(4)
        c1.button(t("Annuler", "Undo"), disabled=not path, width="stretch", icon=":material/undo:",
                  on_click=lambda: state.update(petri_path=path[:-1]))
        c2.button(t("Recommencer", "Restart"), disabled=not path, width="stretch", icon=":material/restart_alt:",
                  on_click=lambda: state.update(petri_path=[]))
        c3.button(t("Au hasard", "Random"), disabled=not enabled, width="stretch", icon=":material/casino:",
                  on_click=play_random, args=(False,))
        c4.button(t("Jusqu'au bout", "To the end"), disabled=not enabled, width="stretch", icon=":material/fast_forward:",
                  on_click=play_random, args=(True,))
    with diagram:
        st.markdown(t(f"Marquage **M{number[marking]}** sur {len(rg.markings)}, après {len(path)} tir(s). "
                      "En vert : les transitions franchissables. Pointillés orange : les ressources.",
                      f"Marking **M{number[marking]}** of {len(rg.markings)}, after {len(path)} firing(s). "
                      "Green: transitions that can fire. Dashed orange: resources."))
        ui.show_graph(petri_graph(net, marking), "petri net player",
                      pd.DataFrame({"place": net.places, t("jetons", "tokens"): marking}))
        if not enabled:
            st.success(t("Marquage final : le passager est sorti avec tous ses bagages. Aucune transition n'est franchissable, "
                         "c'est le seul blocage du réseau et il est voulu.",
                         "Final marking: the passenger left with every bag. No transition can fire; this is the net's only "
                         "dead marking, and it is the intended one."))
        elif marking[net.places.index("P_belt")] and not marking[net.places.index("P_pax_waiting")]:
            st.info(t("Un bagage est sur le tapis mais « pick » est bloquée : il faut aussi que le passager soit là "
                      "(synchronisation).", "A bag is on the belt but `pick` is blocked: the passenger must be there too "
                      "(synchronization)."))
    if path:
        st.caption("M0 " + " ".join(f"→ {name} → M{number[m]}" for name, m in zip(path, markings[1:])))

    st.subheader(t("Propriétés du réseau", "Properties of the net"))
    yes = lambda x: t("oui", "yes") if x else t("non", "no")
    rows = [
        (t("Borné", "Bounded"), yes(result["bounded"]), t(f"au plus {result['k_bound']} jeton(s) par place", f"at most {result['k_bound']} token(s) per place")),
        (t("Tapis jamais au-dessus de sa capacité", "Belt never above capacity"), yes(result["belt_within_capacity"]), ""),
        (t("Sans blocage avant la fin", "No deadlock before the end"), yes(result["only_dead_marking_is_final"]),
         t("le seul marquage mort est le marquage final", "the only dead marking is the final one")),
        (t("Quasi-vivant", "Quasi-live"), yes(all(result["quasi_live"].values())), t("chaque transition peut être tirée au moins une fois", "every transition can fire at least once")),
        (t("Vivant", "Live"), yes(all(result["live"].values())), t("normal : le processus se termine", "expected: the process ends")),
        (t("Réversible", "Reversible"), yes(result["reversible"]), t("normal : le passager ne revient pas dans l'avion", "expected: the passenger does not go back to the aircraft")),
        (t("Invariants conservés", "Invariants hold"), yes(all(ok for ok, _ in result["invariants"].values())),
         t("bagages, passager, places du tapis, chariots", "bags, passenger, belt places, carts")),
    ]
    st.dataframe(pd.DataFrame(rows, columns=[t("Propriété", "Property"), "", t("Commentaire", "Comment")]), hide_index=True,
                 width="stretch")
    if len(rg.markings) <= 60:
        with st.expander(t(f"Graphe des marquages accessibles ({len(rg.markings)})", f"Reachability graph ({len(rg.markings)})")):
            ui.show_graph(diagrams.reachability_diagram(rg, "", next(iter(rg.dead_markings()), None)), "petri reachability")


# -------------------------------------------------------------------- markov --

def _markov() -> None:
    c = st.slider(t("Guichets c", "Booths c"), 1, 10, ui.scenario_config("baseline").passport.booths)
    st.markdown(t(f"État k : nombre de passagers au contrôle. Arrivées au taux λ, départs au taux min(k, {c})·μ. En orange : tous les "
                  "guichets sont occupés, une file se forme.",
                  f"State k: passengers in passport control. Arrivals at rate λ, departures at rate min(k, {c})·μ. Orange: "
                  "every booth is busy and a queue forms."))
    ui.show_graph(diagrams.markov_diagram(c, max(9, c + 3)), "markov chain")
    st.caption(t("Comparaison avec la simulation : page Validation.", "Comparison with the simulation: Validation page."))


def page() -> None:
    st.title(t("Modèles formels", "Formal models"))
    names = [t("Réseau de Petri", "Petri net"), t("Automates finis", "State machines"), t("Chaîne de Markov", "Markov chain")]
    choice = st.segmented_control("Section", names, default=names[0], label_visibility="collapsed", key=f"formal_{ui.lang()}")
    {names[0]: _player, names[1]: _automata, names[2]: _markov}.get(choice, _player)()
