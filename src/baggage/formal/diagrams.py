"""Graphviz diagrams of the formal models: state machines, Petri net,
reachability graph, Markov chain. Each diagram is saved as .dot (always),
and as .png and .svg when the Graphviz `dot` program is installed."""

from __future__ import annotations

import shutil
from pathlib import Path

import graphviz

from .fsm import FSM
from .petri import PetriNet, ReachabilityGraph

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
TEXT, TEXT_2, LINE, FILL = "#191919", "#666666", "#9c9c9c", "#eaf2fc"
FONT = "Helvetica"


# French words of the diagrams. The state machines and the net keep the English identifiers of the code.
FSM_FR = {
    "ON_BOARD": "À BORD", "WALKING_TO_PASSPORT": "MARCHE VERS LE PASSEPORT", "IN_QUEUE": "DANS LA FILE",
    "AT_BOOTH": "AU GUICHET", "WALKING_TO_CAROUSEL": "MARCHE VERS LE TAPIS", "WAITING_BAGS": "ATTEND SES BAGAGES",
    "ALL_BAGS": "A TOUS SES BAGAGES", "EXITED": "SORTI",
    "IN_HOLD": "EN SOUTE", "ON_GROUND": "AU SOL", "ON_CART": "SUR CHARIOT", "IN_TRANSIT": "EN ROUTE",
    "IN_HALL": "EN SALLE", "ON_BELT": "SUR LE TAPIS", "PICKED": "RÉCUPÉRÉ",
    "AT_STAND": "AU POSTE", "TO_HALL": "VERS LA SALLE", "AT_HALL": "EN SALLE", "EMPTY": "VIDE", "TO_APRON": "RETOUR",
    "APPROACHING": "EN APPROCHE", "ON_STAND": "AU POSTE", "UNLOADING": "DÉCHARGEMENT", "HOLD_EMPTY": "SOUTE VIDE",
    "WORKING": "TRAVAILLE", "BLOCKED": "BLOQUÉ",
    "deplaned": "débarque", "arrive_passport_queue": "arrive à la file", "start_passport": "début du contrôle",
    "end_passport": "fin du contrôle", "arrive_carousel": "arrive au tapis", "exit": "sort", "pick": "prend un bagage",
    "unloaded": "déchargé", "on_cart": "mis sur chariot", "cart_depart": "départ du chariot",
    "arrive_hall": "arrive en salle", "on_belt": "posé sur le tapis", "missed": "manqué", "picked": "pris",
    "depart_to_hall": "part vers la salle", "depart_to_apron": "repart à vide", "arrive_apron": "arrive au poste",
    "on_blocks": "arrivée au poste", "door_open": "porte ouverte", "hold_empty": "soute vide",
    "block_start": "attend", "block_end": "reprend",
    "n_bags > 0": "bagages > 0", "n_bags = 0": "bagages = 0", "remaining > 1": "reste > 1", "remaining = 1": "reste = 1",
    "owner present, no grab": "propriétaire présent, raté", "owner present, grab": "propriétaire présent, saisi",
    "belt full": "tapis plein", "a place is free": "une place est libre",
}
PLACES_FR = {"P_hold": "soute", "P_cart": "chariot", "P_transit": "en route", "P_hall": "salle", "P_belt": "tapis",
             "P_picked": "récupérés", "P_pax_passport": "passager\nau passeport", "P_pax_walk": "passager\nen marche",
             "P_pax_waiting": "passager\nau tapis", "P_exit": "sorti", "R_agents": "agents\nlibres",
             "R_carts": "chariots\nlibres", "R_loaders": "bagagistes\nlibres", "R_booths": "guichets\nlibres",
             "R_belt_free": "places libres\nau tapis"}
TRANSITIONS_FR = {"unload": "décharger", "dispatch": "départ", "arrive_hall": "arrivée", "load_belt": "poser",
                  "passport_service": "contrôler", "walk_to_belt": "marcher", "pick": "prendre", "exit": "sortir"}


def fsm_word(word: str, lang: str) -> str:
    """A state, event or guard, as shown to the reader."""
    return FSM_FR.get(word, word) if lang == "fr" else word


def transition_name(name: str, lang: str) -> str:
    return TRANSITIONS_FR[name] if lang == "fr" else name


def place_name(place: str, lang: str) -> str:
    """"P_pax_waiting" -> "passager au tapis" (fr) or "pax waiting" (en)."""
    return PLACES_FR[place] if lang == "fr" else place.split("_", 1)[1].replace("_", " ")


def _base(name: str, rankdir: str = "LR", **graph_attr) -> graphviz.Digraph:
    g = graphviz.Digraph(name, format="png")
    attrs = {"rankdir": rankdir, "bgcolor": "white", "fontname": FONT, "pad": "0.3", "nodesep": "0.35",
             "ranksep": "0.45", **graph_attr}
    g.attr(**attrs)
    g.attr("node", fontname=FONT, fontsize="11", color=LINE, fontcolor=TEXT)
    g.attr("edge", fontname=FONT, fontsize="9.5", color=TEXT_2, fontcolor=TEXT_2, arrowsize="0.7")
    return g


def save(g: graphviz.Digraph, out_dir: Path, stem: str) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    dot_path = out_dir / f"{stem}.dot"
    dot_path.write_text(g.source, encoding="utf-8")
    files = [dot_path]
    if shutil.which("dot"):
        for fmt in ("png", "svg"):
            g.format = fmt
            if fmt == "png":
                g.attr(dpi="160")
            rendered = g.render(filename=stem, directory=str(out_dir), cleanup=True)
            files.append(Path(rendered))
    return files


# --------------------------------------------------------------------------- #
# State machines
# --------------------------------------------------------------------------- #

def fsm_diagram(fsm: FSM, title: str, rankdir: str = "LR", lang: str = "en") -> graphviz.Digraph:
    g = _base(fsm.name, rankdir, label=title, labelloc="t", fontsize="14")
    g.node("__start", "", shape="point", width="0.12", color=TEXT)
    for s in fsm.states:
        final = s in fsm.finals
        g.node(s, fsm_word(s, lang).replace("_", " "), shape="box", style="rounded,filled", fillcolor=FILL if not final else "#d7f5ec",
               color=BLUE if not final else AQUA, penwidth="1.4", peripheries="2" if final else "1")
    g.edge("__start", fsm.initial)
    # merge parallel edges (same source/target) into one label
    labels: dict[tuple[str, str], list[str]] = {}
    for t in fsm.transitions:
        labels.setdefault((t.source, t.target), []).append(
            fsm_word(t.event, lang) + (f"\n[{fsm_word(t.guard, lang)}]" if t.guard else ""))
    for (a, b), texts in labels.items():
        g.edge(a, b, label="\n".join(texts))
    return g


# --------------------------------------------------------------------------- #
# Petri net and reachability graph
# --------------------------------------------------------------------------- #

def _tokens(n: int) -> str:
    return "" if n == 0 else ("●" * n if n <= 3 else str(n))


def petri_diagram(net: PetriNet, title: str, lang: str = "en") -> graphviz.Digraph:
    g = _base("petri", "LR", label=title, labelloc="t", fontsize="14", ranksep="0.2", nodesep="0.2",
              pad="0.1")
    m0 = net.initial
    for p in net.places:
        resource = p.startswith("R_")
        name = place_name(p, lang)
        tokens = _tokens(m0.get(p, 0))
        g.node(p, f"{name}\n{tokens}" if tokens else name, shape="circle", width="0.95", fixedsize="true",
               color=ORANGE if resource else BLUE, penwidth="1.6", fontsize="9.5",
               style="dashed" if resource else "solid")
    for t, (pre, post) in net.transitions.items():
        g.node(f"t_{t}", transition_name(t, lang), shape="box", style="filled", fillcolor=TEXT, fontcolor="white", fontsize="10",
               height="0.3", width="0.6", margin="0.06,0.04", color=TEXT)
        for p, w in pre.items():
            g.edge(p, f"t_{t}", label=str(w) if w > 1 else "",
                   color=ORANGE if p.startswith("R_") else TEXT_2, style="dashed" if p.startswith("R_") else "solid")
        for p, w in post.items():
            g.edge(f"t_{t}", p, label=str(w) if w > 1 else "",
                   color=ORANGE if p.startswith("R_") else TEXT_2, style="dashed" if p.startswith("R_") else "solid")
    return g


SHORT = {"P_hold": "hold", "P_cart": "cart", "P_transit": "transit", "P_hall": "hall", "P_belt": "belt",
         "P_picked": "picked", "P_pax_passport": "pax@passport", "P_pax_walk": "pax walking",
         "P_pax_waiting": "pax@belt", "P_exit": "pax gone"}
SHORT_FR = {"P_hold": "soute", "P_cart": "chariot", "P_transit": "en route", "P_hall": "salle", "P_belt": "tapis",
            "P_picked": "récupéré", "P_pax_passport": "pass. passeport", "P_pax_walk": "pass. en marche",
            "P_pax_waiting": "pass. au tapis", "P_exit": "pass. sorti"}


def marking_label(net: PetriNet, m, lang: str = "en") -> str:
    d = dict(zip(net.places, m))
    short = SHORT_FR if lang == "fr" else SHORT
    parts = [f"{short[p]} : {n}" if n > 1 else short[p] for p, n in d.items() if p in short and n]
    return "\n".join(parts)


def reachability_diagram(rg: ReachabilityGraph, title: str, final_index: int | None = None,
                         lang: str = "en") -> graphviz.Digraph:
    g = _base("reachability", "TB", label=title, labelloc="t", fontsize="14", nodesep="0.25", ranksep="0.35")
    g.attr("node", fontsize="9")
    g.attr("edge", fontsize="8")
    for i, m in enumerate(rg.markings):
        start, final = i == 0, i == final_index
        g.node(str(i), f"M{i}\n{marking_label(rg.net, m, lang)}", shape="box", style="rounded,filled",
               fillcolor="#d7f5ec" if final else (FILL if start else "white"),
               color=AQUA if final else (BLUE if start else LINE),
               penwidth="1.8" if (start or final) else "1", peripheries="2" if final else "1")
    for a, t, b in rg.edges:
        g.edge(str(a), str(b), label=transition_name(t, lang))
    return g


# --------------------------------------------------------------------------- #
# Markov chain
# --------------------------------------------------------------------------- #

def markov_diagram(c: int, n_states: int = 9, title: str = "") -> graphviz.Digraph:
    g = _base("markov", "LR", label=title, labelloc="t", fontsize="14", nodesep="0.5")
    for k in range(n_states):
        g.node(str(k), str(k), shape="circle", width="0.5", fixedsize="true", color=BLUE, penwidth="1.5",
               style="filled", fillcolor=FILL if k < c else "#fde6da")
    g.node("more", "…", shape="plaintext", fontsize="16")
    for k in range(n_states):
        nxt = str(k + 1) if k + 1 < n_states else "more"
        g.edge(str(k), nxt, label="λ", color=BLUE, fontcolor=BLUE)
        death = f"{min(k + 1, c)}μ" if min(k + 1, c) > 1 else "μ"
        g.edge(nxt, str(k), label=death, color=ORANGE, fontcolor=ORANGE)
    return g


# --------------------------------------------------------------------------- #
# Process flow and software architecture (for the report)
# --------------------------------------------------------------------------- #

def flow_diagram(lang: str = "fr") -> graphviz.Digraph:
    """The two parallel flows (bags, passengers) that meet at the carousel (PLAN.md §4.1)."""
    fr = lang == "fr"
    w = lambda f, e: f if fr else e
    g = _base("flow", "TB", nodesep="0.3", ranksep="0.32", pad="0.1")
    g.attr("node", shape="box", style="rounded,filled", fillcolor=FILL, color=BLUE, fontsize="11", margin="0.12,0.07")

    def chain(nodes, color, fill):
        for key, text in nodes:
            g.node(key, text, color=color, fillcolor=fill)
        for (a, _), (b, _) in zip(nodes, nodes[1:]):
            g.edge(a, b)

    g.node("start", w("Arrivée de l'avion au poste", "Aircraft on blocks"), fillcolor="white", color=LINE)
    bags = [("door", w("Ouverture de la soute", "Hold door opens")), ("unload", w("Déchargement par les agents", "Agents unload")),
            ("cart", w("Trajet en chariot", "Cart trip")), ("hall", w("Mise sur le tapis par les bagagistes\n(bloquée si le tapis est plein)",
                                                                     "Loaders fill the belt\n(blocked if it is full)")),
            ("belt", w("Le bagage circule sur le tapis", "The bag circulates"))]
    pax = [("deplane", w("Débarquement", "Deplaning")), ("walk1", w("Marche vers le passeport", "Walk to passport")),
           ("booth", w("File, puis contrôle au guichet", "Queue, then booth")), ("walk2", w("Marche vers le tapis", "Walk to the belt")),
           ("wait", w("Attente au bord du tapis", "Wait at the belt"))]
    chain(bags, ORANGE, "#fdeee6")
    chain(pax, BLUE, FILL)
    g.edge("start", "door")
    g.edge("start", "deplane")
    g.node("pick", w("Le bagage passe devant\nson propriétaire", "The bag passes its owner"), color=AQUA, fillcolor="#d7f5ec")
    g.edge("belt", "pick")
    g.edge("wait", "pick")
    g.edge("pick", "belt", label=w("manqué", "missed"), style="dashed", constraint="false")
    g.node("out", w("Sortie avec tous ses bagages", "Exit with every bag"), fillcolor="white", color=LINE)
    g.edge("pick", "out")
    g.edge("walk2", "out", label=w("sans bagage", "no bag"), style="dashed")
    return g


def architecture_diagram(lang: str = "fr") -> graphviz.Digraph:
    """The trace is the only link between the engine and everything that reads its results."""
    fr = lang == "fr"
    w = lambda f, e: f if fr else e
    g = _base("architecture", "LR", nodesep="0.18", ranksep="0.45", pad="0.1")
    g.attr("node", shape="box", style="rounded,filled", fillcolor=FILL, color=BLUE, fontsize="11", margin="0.12,0.07")
    g.node("config", w("Scénario (YAML)\nparamètres et lois", "Scenario (YAML)"), fillcolor="white", color=LINE)
    g.node("engine", w("Moteur SimPy\nprocessus, ressources", "SimPy engine"))
    g.node("trace", w("Trace\nun événement par ligne", "Trace\none event per row"), color=ORANGE, fillcolor="#fdeee6")
    for key, text in (("kpi", w("Indicateurs et\nintervalles de confiance", "KPIs and CIs")),
                      ("check", w("Vérification\n(automates, invariants)", "Verification")),
                      ("viz", w("Animation et vidéos", "Replay and videos")),
                      ("dash", w("Tableau de bord", "Dashboard"))):
        g.node(key, text)
        g.edge("trace", key)
    g.node("report", w("Rapport", "Report"), fillcolor="white", color=LINE)
    g.edge("config", "engine")
    g.edge("engine", "trace")
    g.edge("kpi", "report")
    g.edge("check", "report")
    return g
