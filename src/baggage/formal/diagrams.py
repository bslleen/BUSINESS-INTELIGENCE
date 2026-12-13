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

def fsm_diagram(fsm: FSM, title: str, rankdir: str = "LR") -> graphviz.Digraph:
    g = _base(fsm.name, rankdir, label=title, labelloc="t", fontsize="14")
    g.node("__start", "", shape="point", width="0.12", color=TEXT)
    for s in fsm.states:
        final = s in fsm.finals
        g.node(s, s.replace("_", " "), shape="box", style="rounded,filled", fillcolor=FILL if not final else "#d7f5ec",
               color=BLUE if not final else AQUA, penwidth="1.4", peripheries="2" if final else "1")
    g.edge("__start", fsm.initial)
    # merge parallel edges (same source/target) into one label
    labels: dict[tuple[str, str], list[str]] = {}
    for t in fsm.transitions:
        labels.setdefault((t.source, t.target), []).append(t.event + (f"\n[{t.guard}]" if t.guard else ""))
    for (a, b), texts in labels.items():
        g.edge(a, b, label="\n".join(texts))
    return g


# --------------------------------------------------------------------------- #
# Petri net and reachability graph
# --------------------------------------------------------------------------- #

def _tokens(n: int) -> str:
    return "" if n == 0 else ("●" * n if n <= 3 else str(n))


def petri_diagram(net: PetriNet, title: str) -> graphviz.Digraph:
    g = _base("petri", "LR", label=title + "\n(cercles bleus : places du flux ; pointillés orange : ressources)"
              if "Réseau" in title else title + "\n(blue: flow places; dashed orange: resources)",
              labelloc="t", fontsize="14", ranksep="0.6", nodesep="0.45")
    m0 = net.initial
    for p in net.places:
        resource = p.startswith("R_")
        name = p.split("_", 1)[1].replace("_", " ")          # "P_pax_waiting" -> "pax waiting"
        tokens = _tokens(m0.get(p, 0))
        g.node(p, f"{name}\n{tokens}" if tokens else name, shape="circle", width="1.05", fixedsize="true",
               color=ORANGE if resource else BLUE, penwidth="1.6", fontsize="9.5",
               style="dashed" if resource else "solid")
    for t, (pre, post) in net.transitions.items():
        g.node(f"t_{t}", t, shape="box", style="filled", fillcolor=TEXT, fontcolor="white", fontsize="10",
               height="0.3", width="0.9", color=TEXT)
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


def marking_label(net: PetriNet, m) -> str:
    d = dict(zip(net.places, m))
    parts = [f"{SHORT[p]}:{n}" if n > 1 else SHORT[p] for p, n in d.items() if p in SHORT and n]
    flags = []
    if d.get("R_carts", 1) == 0:
        flags.append("cart away")
    if d.get("R_belt_free", 1) == 0:
        flags.append("belt full")
    return "\n".join(parts + ([f"({', '.join(flags)})"] if flags else []))


def reachability_diagram(rg: ReachabilityGraph, title: str, final_index: int | None = None) -> graphviz.Digraph:
    g = _base("reachability", "TB", label=title, labelloc="t", fontsize="14", nodesep="0.25", ranksep="0.35")
    g.attr("node", fontsize="9")
    g.attr("edge", fontsize="8")
    for i, m in enumerate(rg.markings):
        start, final = i == 0, i == final_index
        g.node(str(i), f"M{i}\n{marking_label(rg.net, m)}", shape="box", style="rounded,filled",
               fillcolor="#d7f5ec" if final else (FILL if start else "white"),
               color=AQUA if final else (BLUE if start else LINE),
               penwidth="1.8" if (start or final) else "1", peripheries="2" if final else "1")
    for a, t, b in rg.edges:
        g.edge(str(a), str(b), label=t)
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
