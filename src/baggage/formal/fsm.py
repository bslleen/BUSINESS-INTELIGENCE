"""Finite state machines (automates finis) of the model's entities (PLAN.md §4.7),
and a conformity check that replays every row of a trace through them.

A machine is a set of states, an initial state, final states and a transition
table  (state, event) -> next state, where a transition may have a guard
(a condition on the entity's context, e.g. [remaining > 1]) and an action
(e.g. remaining -= 1). An event with no enabled transition from the current
state is ILLEGAL: the trace is rejected.

Machines: passenger, bag, cart, flight, belt loader. Together they cover every
event type the engine writes, so "every trace is accepted" means every single
row of the trace is a legal step of its entity's life cycle.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import pandas as pd

Context = dict


@dataclass(frozen=True)
class Transition:
    source: str
    event: str
    target: str
    guard: str = ""                                   # label shown in diagrams, e.g. "remaining > 1"
    condition: Callable[[Context], bool] | None = None
    action: Callable[[Context], None] | None = None


class IllegalTransition(Exception):
    pass


@dataclass
class FSM:
    name: str
    initial: str
    finals: set[str]
    transitions: list[Transition]
    states: list[str] = field(default_factory=list)

    def __post_init__(self):
        if not self.states:
            seen = [self.initial]
            for t in self.transitions:
                for s in (t.source, t.target):
                    if s not in seen:
                        seen.append(s)
            self.states = seen

    @property
    def events(self) -> list[str]:
        return list(dict.fromkeys(t.event for t in self.transitions))

    def step(self, state: str, event: str, ctx: Context) -> str:
        candidates = [t for t in self.transitions if t.source == state and t.event == event]
        enabled = [t for t in candidates if t.condition is None or t.condition(ctx)]
        if len(enabled) != 1:
            why = "no transition" if not candidates else (
                "guard false" if not enabled else "non-deterministic")
            raise IllegalTransition(f"{self.name}: event '{event}' in state {state} ({why})")
        t = enabled[0]
        if t.action:
            t.action(ctx)
        return t.target

    def run(self, events: list[str], ctx: Context | None = None, require_final: bool = True) -> tuple[bool, str, str]:
        """Replay a sequence of events. Returns (accepted, final state, error message)."""
        ctx = {} if ctx is None else ctx
        state = self.initial
        for i, e in enumerate(events):
            try:
                state = self.step(state, e, ctx)
            except IllegalTransition as exc:
                return False, state, f"step {i + 1}: {exc}"
        if require_final and state not in self.finals:
            return False, state, f"{self.name}: ended in {state}, not a final state {sorted(self.finals)}"
        return True, state, ""


# --------------------------------------------------------------------------- #
# The machines
# --------------------------------------------------------------------------- #

def _pick(ctx):
    ctx["remaining"] -= 1


PASSENGER = FSM(
    name="passenger",
    initial="ON_BOARD",
    finals={"EXITED"},
    transitions=[
        Transition("ON_BOARD", "deplaned", "WALKING_TO_PASSPORT"),
        Transition("WALKING_TO_PASSPORT", "arrive_passport_queue", "IN_QUEUE"),
        Transition("IN_QUEUE", "start_passport", "AT_BOOTH"),
        Transition("AT_BOOTH", "end_passport", "WALKING_TO_CAROUSEL"),
        Transition("WALKING_TO_CAROUSEL", "arrive_carousel", "WAITING_BAGS", "n_bags > 0",
                   lambda c: c["n_bags"] > 0),
        Transition("WALKING_TO_CAROUSEL", "exit", "EXITED", "n_bags = 0", lambda c: c["n_bags"] == 0),
        Transition("WAITING_BAGS", "pick", "WAITING_BAGS", "remaining > 1", lambda c: c["remaining"] > 1, _pick),
        Transition("WAITING_BAGS", "pick", "ALL_BAGS", "remaining = 1", lambda c: c["remaining"] == 1, _pick),
        Transition("ALL_BAGS", "exit", "EXITED"),
    ],
)

BAG = FSM(
    name="bag",
    initial="IN_HOLD",
    finals={"PICKED"},
    transitions=[
        Transition("IN_HOLD", "unloaded", "ON_GROUND"),
        Transition("ON_GROUND", "on_cart", "ON_CART"),
        Transition("ON_CART", "cart_depart", "IN_TRANSIT"),
        Transition("IN_TRANSIT", "arrive_hall", "IN_HALL"),
        Transition("IN_HALL", "on_belt", "ON_BELT"),
        Transition("ON_BELT", "missed", "ON_BELT", "owner present, no grab"),
        Transition("ON_BELT", "picked", "PICKED", "owner present, grab"),
    ],
)

CART = FSM(
    name="cart",
    initial="AT_STAND",
    finals={"AT_STAND", "TO_APRON"},          # the run may end while a cart drives back
    transitions=[
        Transition("AT_STAND", "depart_to_hall", "TO_HALL"),
        Transition("TO_HALL", "arrive_hall", "AT_HALL"),
        Transition("AT_HALL", "unloaded", "EMPTY"),
        Transition("EMPTY", "depart_to_apron", "TO_APRON"),
        Transition("TO_APRON", "arrive_apron", "AT_STAND"),
    ],
)

FLIGHT = FSM(
    name="flight",
    initial="APPROACHING",
    finals={"HOLD_EMPTY"},
    transitions=[
        Transition("APPROACHING", "on_blocks", "ON_STAND"),
        Transition("ON_STAND", "door_open", "UNLOADING"),
        Transition("UNLOADING", "hold_empty", "HOLD_EMPTY"),
    ],
)

LOADER = FSM(
    name="loader",
    initial="WORKING",
    finals={"WORKING", "BLOCKED"},
    transitions=[
        Transition("WORKING", "block_start", "BLOCKED", "belt full"),
        Transition("BLOCKED", "block_end", "WORKING", "a place is free"),
    ],
)

MACHINES = {"pax": PASSENGER, "bag": BAG, "cart": CART, "flight": FLIGHT, "loader": LOADER}


# --------------------------------------------------------------------------- #
# Conformity of a trace
# --------------------------------------------------------------------------- #

def entity_sequences(trace) -> dict[str, dict[str, list[str]]]:
    """Event sequence of every entity, in trace order. A bag's `picked` row is
    also a `pick` event of its owner (the ref of that row)."""
    ev = trace.events.reset_index(drop=True)
    seqs: dict[str, dict[str, list[tuple[int, str]]]] = {k: {} for k in MACHINES}
    for i, (entity, eid, event, ref) in enumerate(zip(ev["entity"], ev["id"], ev["event"], ev["ref"])):
        if entity not in seqs:
            raise IllegalTransition(f"row {i}: unknown entity type {entity!r}")
        seqs[entity].setdefault(eid, []).append((i, event))
        if entity == "bag" and event == "picked":
            seqs["pax"].setdefault(ref, []).append((i, "pick"))
    return {k: {e: [ev for _, ev in sorted(v)] for e, v in d.items()} for k, d in seqs.items()}


def check_trace(trace) -> pd.DataFrame:
    """Replay every entity of a trace through its machine.

    Returns one row per entity type: entities, accepted, rejected, first error.
    A completed run must leave every passenger and bag in a final state; an
    unfinished run (horizon reached) is only checked for illegal steps.
    """
    n_bags = {p["id"]: p["n_bags"] for p in trace.meta["passengers"]}
    seqs = entity_sequences(trace)
    # entities that never produced an event still exist (e.g. a passenger still on board)
    for p in trace.meta["passengers"]:
        seqs["pax"].setdefault(p["id"], [])
    for b in trace.meta["bags"]:
        seqs["bag"].setdefault(b["id"], [])
    completed = trace.completed
    rows = []
    for kind, machine in MACHINES.items():
        accepted, errors = 0, []
        for eid, events in seqs[kind].items():
            ctx = {"n_bags": n_bags[eid], "remaining": n_bags[eid]} if kind == "pax" else {}
            ok, state, err = machine.run(events, ctx, require_final=completed)
            if ok:
                accepted += 1
            else:
                errors.append(f"{eid}: {err}")
        rows.append({"machine": machine.name, "entities": len(seqs[kind]),
                     "events": sum(len(v) for v in seqs[kind].values()),
                     "accepted": accepted, "rejected": len(errors), "first_error": errors[0] if errors else ""})
    return pd.DataFrame(rows)
