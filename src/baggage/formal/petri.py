"""A small Petri net engine (réseaux de Petri) and the baggage-claim net (PLAN.md §4.8).

Ordinary place/transition net: each transition has input arcs (Pre) and
output arcs (Post) with integer weights. A transition is enabled in marking M
when M(p) >= Pre(p, t) for every place p; firing it gives
M' = M - Pre(., t) + Post(., t).

The reachability graph (graphe des marquages accessibles) is built by
breadth-first search from the initial marking M0. On it we check the course's
properties:

* bornitude (boundedness): the maximum number of tokens of each place over
  all reachable markings (k-bounded; safe = 1-bounded);
* blocage (deadlock): markings where no transition is enabled; for a
  terminating process the only acceptable one is the final marking;
* quasi-vivacité / vivacité (quasi-liveness / liveness): every transition can
  fire at least once / from every reachable marking it can still fire later;
* réversibilité (reversibility): M0 can be reached again from every reachable
  marking;
* P-invariants: weighted token sums that every reachable marking keeps.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

Marking = tuple[int, ...]


@dataclass
class PetriNet:
    places: list[str]
    transitions: dict[str, tuple[dict[str, int], dict[str, int]]]   # name -> (Pre, Post)
    initial: dict[str, int]
    place_labels: dict[str, str] = field(default_factory=dict)

    def __post_init__(self):
        for t, (pre, post) in self.transitions.items():
            for p in [*pre, *post]:
                if p not in self.places:
                    raise ValueError(f"transition {t}: unknown place {p}")
        unknown = set(self.initial) - set(self.places)
        if unknown:
            raise ValueError(f"initial marking: unknown places {unknown}")

    # ----- markings ---------------------------------------------------------

    @property
    def m0(self) -> Marking:
        return tuple(self.initial.get(p, 0) for p in self.places)

    def as_dict(self, m: Marking) -> dict[str, int]:
        return {p: n for p, n in zip(self.places, m) if n}

    def enabled(self, m: Marking) -> list[str]:
        idx = {p: i for i, p in enumerate(self.places)}
        return [t for t, (pre, _) in self.transitions.items() if all(m[idx[p]] >= w for p, w in pre.items())]

    def fire(self, m: Marking, t: str) -> Marking:
        if t not in self.enabled(m):
            raise ValueError(f"transition {t} is not enabled in {self.as_dict(m)}")
        pre, post = self.transitions[t]
        new = list(m)
        for i, p in enumerate(self.places):
            new[i] += post.get(p, 0) - pre.get(p, 0)
        return tuple(new)

    # ----- reachability graph ----------------------------------------------

    def reachability_graph(self, max_markings: int = 100_000) -> "ReachabilityGraph":
        index = {self.m0: 0}
        markings = [self.m0]
        edges: list[tuple[int, str, int]] = []
        queue = deque([self.m0])
        while queue:
            m = queue.popleft()
            for t in self.enabled(m):
                m2 = self.fire(m, t)
                if m2 not in index:
                    if len(markings) >= max_markings:
                        raise RuntimeError(f"more than {max_markings} reachable markings (unbounded net?)")
                    index[m2] = len(markings)
                    markings.append(m2)
                    queue.append(m2)
                edges.append((index[m], t, index[m2]))
        return ReachabilityGraph(self, markings, edges)


@dataclass
class ReachabilityGraph:
    net: PetriNet
    markings: list[Marking]
    edges: list[tuple[int, str, int]]

    def successors(self) -> dict[int, list[int]]:
        out = {i: [] for i in range(len(self.markings))}
        for a, _, b in self.edges:
            out[a].append(b)
        return out

    def _reachable_from(self, start: int) -> set[int]:
        succ = self.successors()
        seen, stack = {start}, [start]
        while stack:
            for j in succ[stack.pop()]:
                if j not in seen:
                    seen.add(j)
                    stack.append(j)
        return seen

    def bounds(self) -> dict[str, int]:
        return {p: max(m[i] for m in self.markings) for i, p in enumerate(self.net.places)}

    def dead_markings(self) -> list[int]:
        return [i for i in range(len(self.markings)) if not self.net.enabled(self.markings[i])]

    def quasi_live(self) -> dict[str, bool]:
        fired = {t for _, t, _ in self.edges}
        return {t: t in fired for t in self.net.transitions}

    def live(self) -> dict[str, bool]:
        """L4-liveness: from EVERY reachable marking, t can still fire later."""
        can_fire_from = {}
        for i in range(len(self.markings)):
            reach = self._reachable_from(i)
            can_fire_from[i] = {t for a, t, _ in self.edges if a in reach}
        return {t: all(t in can_fire_from[i] for i in can_fire_from) for t in self.net.transitions}

    def reversible(self) -> bool:
        return all(0 in self._reachable_from(i) for i in range(len(self.markings)))

    def invariant_holds(self, weights: dict[str, int]) -> tuple[bool, int]:
        """Is sum(weights[p] * M(p)) the same in every reachable marking? Returns (holds, value at M0)."""
        idx = {p: i for i, p in enumerate(self.net.places)}
        value = lambda m: sum(w * m[idx[p]] for p, w in weights.items())
        v0 = value(self.markings[0])
        return all(value(m) == v0 for m in self.markings), v0


# --------------------------------------------------------------------------- #
# The baggage-claim net
# --------------------------------------------------------------------------- #

BAGGAGE_PLACE_LABELS = {
    "P_hold": "bags in the hold", "P_cart": "bags on a cart at the stand", "P_transit": "bags in transit",
    "P_hall": "bags in the hall", "P_belt": "bags on the belt", "P_picked": "bags picked (with owner)",
    "P_pax_passport": "passenger at passport", "P_pax_walk": "passenger walking to the belt",
    "P_pax_waiting": "passenger waiting at the belt", "P_exit": "passenger gone",
    "R_agents": "free ramp agents", "R_carts": "free carts", "R_loaders": "free loaders",
    "R_booths": "free booths", "R_belt_free": "free places on the belt",
}


def baggage_claim_net(n_bags: int = 2, agents: int = 1, carts: int = 1, loaders: int = 1, booths: int = 1,
                      belt_capacity: int = 1) -> PetriNet:
    """The core synchronization of the baggage claim, for ONE passenger with n_bags bags.

    Simplifications (to keep the reachability graph small enough to draw):
    one passenger; a cart carries one bag per trip; durations are ignored
    (untimed net). Resources are places whose tokens are taken and given back.
    The key transition is `pick`: it needs a bag on the belt AND its owner
    waiting (synchronization). `exit` needs all n_bags picked (arc weight n_bags).
    """
    places = ["P_hold", "P_cart", "P_transit", "P_hall", "P_belt", "P_picked",
              "P_pax_passport", "P_pax_walk", "P_pax_waiting", "P_exit",
              "R_agents", "R_carts", "R_loaders", "R_booths", "R_belt_free"]
    T = {
        "unload": ({"P_hold": 1, "R_agents": 1}, {"P_cart": 1, "R_agents": 1}),
        "dispatch": ({"P_cart": 1, "R_carts": 1}, {"P_transit": 1}),
        "arrive_hall": ({"P_transit": 1}, {"P_hall": 1, "R_carts": 1}),
        "load_belt": ({"P_hall": 1, "R_loaders": 1, "R_belt_free": 1}, {"P_belt": 1, "R_loaders": 1}),
        "passport_service": ({"P_pax_passport": 1, "R_booths": 1}, {"P_pax_walk": 1, "R_booths": 1}),
        "walk_to_belt": ({"P_pax_walk": 1}, {"P_pax_waiting": 1}),
        "pick": ({"P_belt": 1, "P_pax_waiting": 1}, {"P_picked": 1, "P_pax_waiting": 1, "R_belt_free": 1}),
        "exit": ({"P_pax_waiting": 1, "P_picked": n_bags}, {"P_exit": 1}),
    }
    initial = {"P_hold": n_bags, "P_pax_passport": 1, "R_agents": agents, "R_carts": carts,
               "R_loaders": loaders, "R_booths": booths, "R_belt_free": belt_capacity}
    return PetriNet(places, T, initial, BAGGAGE_PLACE_LABELS)


def final_marking(net: PetriNet, n_bags: int) -> dict[str, int]:
    resources = {p: n for p, n in net.initial.items() if p.startswith("R_")}
    return {"P_exit": 1, **resources}


def analyse(net: PetriNet, n_bags: int, belt_capacity: int) -> dict:
    """Reachability graph + the course's properties for the baggage-claim net."""
    g = net.reachability_graph()
    bounds = g.bounds()
    dead = g.dead_markings()
    final = final_marking(net, n_bags)
    dead_dicts = [net.as_dict(g.markings[i]) for i in dead]
    invariants = {
        "bags: hold + cart + transit + hall + belt + picked + n_bags·exit = n_bags": {
            "P_hold": 1, "P_cart": 1, "P_transit": 1, "P_hall": 1, "P_belt": 1, "P_picked": 1, "P_exit": n_bags},
        "passenger: passport + walk + waiting + exit = 1": {
            "P_pax_passport": 1, "P_pax_walk": 1, "P_pax_waiting": 1, "P_exit": 1},
        "belt: bags on belt + free places = capacity": {"P_belt": 1, "R_belt_free": 1},
        "carts: free carts + bags in transit = carts": {"R_carts": 1, "P_transit": 1},
    }
    inv = {name: g.invariant_holds(w) for name, w in invariants.items()}
    return {
        "graph": g,
        "n_markings": len(g.markings),
        "n_edges": len(g.edges),
        "bounds": bounds,
        "bounded": True,                       # the search terminated: finitely many markings
        "k_bound": max(bounds.values()),
        "belt_within_capacity": bounds["P_belt"] <= belt_capacity,
        "dead_markings": dead_dicts,
        "only_dead_marking_is_final": dead_dicts == [final],
        "quasi_live": g.quasi_live(),
        "live": g.live(),
        "reversible": g.reversible(),
        "invariants": inv,
    }
