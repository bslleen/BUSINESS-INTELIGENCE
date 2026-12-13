"""Verification checks: is the model implemented as specified? (PLAN.md §8)

Verification answers "did we build the model right?" (the code does what the
conceptual model says), validation answers "did we build the right model?"
(the model behaves like the real system / known theory). This module holds
the verification checks that ``baggage validate`` runs and reports:

* the deterministic case: every duration constant, the full timeline computed
  by hand, compared event by event with the simulation;
* invariants on every trace: conservation (every bag picked once, by its
  owner; every passenger exits once, at the time of their last bag), event
  order, belt capacity, and conformity of every row with the state machines.

The same deterministic case is used by tests/test_model.py.
"""

from __future__ import annotations

import pandas as pd

from .formal.fsm import check_trace

# --------------------------------------------------------------------------- #
# The deterministic case
# --------------------------------------------------------------------------- #
#
# 2 passengers, 1 bag each, one of every resource, belt 100 m at 1 m/s (1 lap = 100 s),
# both passengers stand 30 m from the loading point. Hand-computed timeline (s):
#   P0001 deplanes 1 (60/60 s headway) -> passport queue 101 -> booth 101..111 -> carousel 161
#   P0002 deplanes 2 -> queue 102 -> waits for the only booth -> booth 111..121 -> carousel 171
#   hold door 60; one agent unloads B00001 60..70, B00002 70..80; cart leaves at 80
#   (hold empty), reaches the hall at 180. One loader: B00001 on the belt at 185,
#   B00002 at 190. Each bag passes 30 m 30 s after loading: picked at 215 and 220.

DETERMINISTIC = {
    "flights": [{"id": "F1", "aircraft": "A320", "on_blocks_min": 0, "n_pax": 2, "carousel": 1}],
    "passengers": {
        "bags_per_pax": {1: 1.0},
        "priority_share": 0.0,
        "deplane_rate_per_min": 60,
        "walk_to_passport": "const(100)",
        "walk_to_carousel": "const(50)",
        "grab_probability": 1.0,
        "position_on_belt": "const(30)",
    },
    "passport": {"booths": 1, "service": "const(10)"},
    "ramp": {"door_open_delay": "const(60)", "agents": 1, "unload_per_bag": "const(10)",
             "hold_order": "passenger"},
    "carts": {"count": 1, "capacity": 10, "travel_to_hall": "const(100)", "return_trip": "const(80)"},
    "belt_loading": {"loaders": 1, "load_per_bag": "const(5)"},
    "carousels": [{"id": 1, "length_m": 100, "speed_mps": 1.0, "capacity_bags": 120}],
}

# (entity, id, event, hand-computed time in s, how it is obtained)
EXPECTED_TIMELINE = [
    ("pax", "P0001", "deplaned", 1, "on-blocks 0 + 1 x 60/60 s"),
    ("pax", "P0002", "deplaned", 2, "on-blocks 0 + 2 x 60/60 s"),
    ("pax", "P0001", "start_passport", 101, "1 + walk 100"),
    ("pax", "P0002", "start_passport", 111, "queue at 102, booth free at 111"),
    ("pax", "P0001", "arrive_carousel", 161, "booth 101..111 + walk 50"),
    ("pax", "P0002", "arrive_carousel", 171, "booth 111..121 + walk 50"),
    ("flight", "F1", "door_open", 60, "door delay 60"),
    ("bag", "B00001", "unloaded", 70, "60 + 10"),
    ("bag", "B00002", "unloaded", 80, "70 + 10"),
    ("flight", "F1", "hold_empty", 80, "last bag unloaded"),
    ("bag", "B00002", "cart_depart", 80, "hold empty: cart leaves"),
    ("cart", "F1-C1", "arrive_hall", 180, "80 + travel 100"),
    ("bag", "B00001", "on_belt", 185, "180 + load 5"),
    ("bag", "B00002", "on_belt", 190, "185 + load 5"),
    ("bag", "B00001", "picked", 215, "185 + 30 m / 1 m/s (owner there since 161)"),
    ("bag", "B00002", "picked", 220, "190 + 30 m / 1 m/s (owner there since 171)"),
    ("pax", "P0001", "exit", 215, "last bag picked"),
    ("pax", "P0002", "exit", 220, "last bag picked"),
]

# KPI -> (hand-computed value, how)
EXPECTED_KPIS = {
    "carousel wait, mean (s)": (51.5, "(215 - 161 + 220 - 171) / 2"),
    "passport wait, mean (s)": (4.5, "(0 + 9) / 2"),
    "total time, mean (s)": (217.5, "(215 + 220) / 2"),
    "first bag on belt (s)": (185, "B00001 on the belt"),
    "last bag on belt (s)": (190, "B00002 on the belt"),
    "average passport queue": (0.9, "0 waiting 101..102, 1 waiting 102..111: 9 / 10"),
    "average bags on belt": (60 / 35, "1 bag 5 s + 2 bags 25 s + 1 bag 5 s, over 35 s"),
}


def deterministic_config():
    from .config import load_config
    from .experiment import BASELINE_PATH

    return load_config(BASELINE_PATH, overrides=DETERMINISTIC)


def deterministic_case() -> pd.DataFrame:
    """Hand-computed vs simulated, event by event and KPI by KPI."""
    from .kpis import bag_table, level_stats, passenger_table
    from .model import simulate

    trace = simulate(deterministic_config())
    ev = trace.events
    rows = []
    for entity, eid, event, expected, how in EXPECTED_TIMELINE:
        found = ev[(ev["entity"] == entity) & (ev["id"] == eid) & (ev["event"] == event)]["t"].tolist()
        sim = found[0] if len(found) == 1 else float("nan")
        rows.append({"check": f"{eid} {event}", "how (by hand)": how, "expected": expected, "simulated": sim,
                     "ok": len(found) == 1 and abs(sim - expected) < 1e-9})
    # KPI values recomputed exactly (in seconds, unrounded) with the KPI code's own functions
    pax, bags = passenger_table(trace), bag_table(trace)
    queue = ev[(ev["entity"] == "pax") & ev["event"].isin(["arrive_passport_queue", "start_passport"])]
    belt = ev[(ev["entity"] == "bag") & ev["event"].isin(["on_belt", "picked"])]
    sim_kpis = {
        "carousel wait, mean (s)": pax["carousel_wait"].mean(),
        "passport wait, mean (s)": pax["passport_wait"].mean(),
        "total time, mean (s)": pax["total_time"].mean(),
        "first bag on belt (s)": bags["on_belt"].min(),
        "last bag on belt (s)": bags["on_belt"].max(),
        "average passport queue": level_stats(queue["t"], queue["event"].map(
            {"arrive_passport_queue": 1, "start_passport": -1}))["average"],
        "average bags on belt": level_stats(belt["t"], belt["event"].map({"on_belt": 1, "picked": -1}))["average"],
    }
    for name, (expected, how) in EXPECTED_KPIS.items():
        sim = sim_kpis[name]
        rows.append({"check": name, "how (by hand)": how, "expected": expected, "simulated": sim,
                     "ok": abs(sim - expected) < 1e-9})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Invariants of one trace
# --------------------------------------------------------------------------- #

def trace_invariants(trace) -> dict[str, bool]:
    ev = trace.events
    meta_bags = pd.DataFrame(trace.meta["bags"])
    owner = dict(zip(meta_bags["id"], meta_bags["owner"])) if len(meta_bags) else {}
    picked = ev[(ev["entity"] == "bag") & (ev["event"] == "picked")]
    exits = ev[(ev["entity"] == "pax") & (ev["event"] == "exit")]
    n_pax = len(trace.meta["passengers"])

    last_pick = picked.groupby("ref")["t"].max()
    exit_t = exits.set_index("id")["t"]
    on = ev[(ev["entity"] == "bag") & (ev["event"] == "on_belt")]
    carousel_of = dict(zip(on["id"], on["ref"]))
    belt = ev[(ev["entity"] == "bag") & ev["event"].isin(["on_belt", "picked"])]
    capacity = {str(c["id"]): c["capacity_bags"] for c in trace.meta["layout"]["carousels"]}
    within = True
    for cid, part in belt.groupby(belt["id"].map(carousel_of)):
        level = part["event"].map({"on_belt": 1, "picked": -1}).cumsum()
        within &= bool(level.max() <= capacity[cid])

    fsm = check_trace(trace)
    return {
        "every bag picked exactly once": picked["id"].is_unique and set(picked["id"]) == set(owner),
        "every bag picked by its owner": bool((picked["ref"] == picked["id"].map(owner)).all()),
        "every passenger exits exactly once": exits["id"].is_unique and len(exits) == n_pax,
        "exit time = last bag picked": bool((exit_t.loc[last_pick.index] - last_pick).abs().max() < 1e-9)
        if len(last_pick) else True,
        "trace in time order": bool(ev["t"].is_monotonic_increasing),
        "belt never above capacity": within,
        "every row accepted by the state machines": int(fsm["rejected"].sum()) == 0,
    }
