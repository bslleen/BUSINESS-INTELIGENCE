"""Phase 2: the SimPy model.

Two kinds of tests:

1. A fully deterministic configuration (every duration is const, grab
   probability 1) whose whole timeline is computed by hand below. Small
   variants of it test: a passenger arriving after the bag, a missed grab,
   belt-full blocking and the timer dispatch rule.
2. Invariants on the random baseline and on every scenario: conservation,
   event order, belt capacity, no wrong owner, reproducibility.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from baggage.config import load_config
from baggage.distributions import RandomStreams
from baggage.kpis import BAG_EVENTS, PAX_EVENTS, compute_kpis, passenger_table
from baggage.model import Streams, simulate

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "configs" / "baseline.yaml"
SCENARIOS = [BASELINE, *sorted((ROOT / "configs" / "scenarios").glob("*.yaml"))]

# --------------------------------------------------------------------------- #
# Deterministic configuration
# --------------------------------------------------------------------------- #
#
# 2 passengers, 1 bag each, 1 of everything, belt 100 m at 1 m/s (1 lap = 100 s),
# both passengers stand at 30 m from the loading point.
#
# Hand-computed timeline (seconds from on-blocks):
#   P0001  deplanes 1 (60/60 s headway)  -> passport queue 101 -> booth 101..111
#          -> carousel 161
#   P0002  deplanes 2 -> queue 102 -> waits for the only booth -> booth 111..121
#          -> carousel 171
#   hold door opens 60; one agent unloads B00001 60..70 and B00002 70..80
#   (hold_order: passenger). Both go on the cart; the hold is empty at 80, so
#   the cart leaves at 80, arrives in the hall at 180 and drives back (it
#   would reach the stand at 260, after the run has ended at 220).
#   One loader: B00001 180..185 on the belt, B00002 185..190 on the belt.
#   B00001 passes 30 m at 185 + 30 = 215, owner is there -> picked 215.
#   B00002 passes 30 m at 190 + 30 = 220 -> picked 220.
#   Carousel waits: 215 - 161 = 54 s and 220 - 171 = 49 s.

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


def det_config(**changes):
    """The deterministic config, with optional extra overrides (deep-merged)."""
    from baggage.config import deep_merge

    return load_config(BASELINE, overrides=deep_merge(DETERMINISTIC, changes))


def times(trace, entity, id, event):
    rows = trace.events.query("entity == @entity and id == @id and event == @event")
    return list(rows["t"])


def t1(trace, entity, id, event):
    """Time of a single event (asserts it happened exactly once)."""
    found = times(trace, entity, id, event)
    assert len(found) == 1, f"{entity} {id} {event}: {found}"
    return found[0]


class FixedGrabs(RandomStreams):
    """Random streams where bag k's grab draws are a fixed list of U(0,1) values."""

    class _Seq:
        def __init__(self, values):
            self.values = list(values)

        def random(self):
            return self.values.pop(0)

    def __init__(self, seed, grabs_by_bag: dict[int, list[float]]):
        super().__init__(seed)
        self._grabs = grabs_by_bag

    def substream(self, name, index):
        if name == Streams.GRAB:
            return self._Seq(self._grabs[index])
        return super().substream(name, index)


# ------------------------------------------------- deterministic timeline --

def test_deterministic_timeline():
    tr = simulate(det_config())
    assert tr.completed

    assert t1(tr, "pax", "P0001", "deplaned") == 1
    assert t1(tr, "pax", "P0002", "deplaned") == 2
    assert t1(tr, "pax", "P0001", "start_passport") == 101
    assert t1(tr, "pax", "P0002", "arrive_passport_queue") == 102
    assert t1(tr, "pax", "P0002", "start_passport") == 111      # waited 9 s for the booth
    assert t1(tr, "pax", "P0001", "arrive_carousel") == 161
    assert t1(tr, "pax", "P0002", "arrive_carousel") == 171

    assert t1(tr, "flight", "F1", "door_open") == 60
    assert t1(tr, "flight", "F1", "hold_empty") == 80
    assert t1(tr, "bag", "B00001", "unloaded") == 70
    assert t1(tr, "bag", "B00002", "unloaded") == 80
    assert t1(tr, "bag", "B00002", "cart_depart") == 80
    assert t1(tr, "cart", "F1-C1", "arrive_hall") == 180
    assert t1(tr, "cart", "F1-C1", "depart_to_apron") == 180
    # it would be back at 260, but the run ends when the last passenger exits (220)
    assert times(tr, "cart", "F1-C1", "arrive_apron") == []
    assert t1(tr, "bag", "B00001", "on_belt") == 185
    assert t1(tr, "bag", "B00002", "on_belt") == 190

    # passenger already waiting when the bag arrives -> picked at the first pass
    assert t1(tr, "bag", "B00001", "picked") == 215
    assert t1(tr, "bag", "B00002", "picked") == 220
    assert t1(tr, "pax", "P0001", "exit") == 215
    assert t1(tr, "pax", "P0002", "exit") == 220
    assert tr.meta["end_time_s"] == 220


def test_deterministic_kpis_by_hand():
    k = compute_kpis(simulate(det_config()))
    p = k["passengers"]
    # carousel waits 54 s and 49 s -> mean 51.5 s, max 54 s
    assert p["carousel_wait_min"]["mean"] == pytest.approx(51.5 / 60, abs=1e-4)
    assert p["carousel_wait_min"]["max"] == pytest.approx(54 / 60, abs=1e-4)
    # passport waits 0 and 9 s; total times 215 and 220 s
    assert p["passport_wait_min"]["mean"] == pytest.approx(4.5 / 60, abs=1e-4)
    assert p["total_time_min"]["mean"] == pytest.approx(217.5 / 60, abs=1e-4)
    assert p["pct_wait_over_10_min"] == 0
    # bag-wait share = 51.5 / (51.5 + 4.5)
    assert p["bag_wait_share"] == pytest.approx(51.5 / 56, abs=1e-4)

    f = k["flights"]["F1"]
    assert f["first_bag_min"] == pytest.approx(185 / 60, abs=1e-4)
    assert f["last_bag_min"] == pytest.approx(190 / 60, abs=1e-4)
    assert f["first_bag_within_target"] and f["last_bag_within_target"]

    c = k["carousels"]["1"]
    # belt: 1 bag 185..190, 2 bags 190..215, 1 bag 215..220 -> (5 + 50 + 5) / 35
    assert c["peak_bags_on_belt"] == 2
    assert c["avg_bags_on_belt"] == pytest.approx(60 / 35, abs=1e-4)
    assert c["peak_waiting_pax"] == 2
    assert c["belt_full_blocking_min"] == 0
    assert c["missed_grabs"] == 0

    # queue: 0 waiting 101..102, 1 waiting 102..111 -> 9 / 10
    assert k["passport"]["avg_queue_length"] == pytest.approx(0.9)
    assert k["passport"]["max_queue_length"] == 1

    # Common window: on-blocks 0 -> last exit 220 s, one server of each kind.
    # Each resource is busy all through its own active period in this tiny case.
    r = k["resources"]
    expected = {          # busy seconds, own active period
        "agents": (20, 80 - 60),      # unloading 60..80
        "carts": (140, 220 - 80),     # away from the stand 80..220 (still driving back at the end)
        "loaders": (10, 190 - 180),   # handling bags 180..190
        "booths": (20, 121 - 101),    # serving 101..121
    }
    for name, (busy, active) in expected.items():
        assert r[name]["servers"] == 1
        assert r[name]["busy_min"] == pytest.approx(busy / 60, abs=1e-4), name
        assert r[name]["utilization"] == pytest.approx(busy / 220, abs=1e-4), name
        assert r[name]["active_utilization"] == pytest.approx(busy / active, abs=1e-4), name


# ---------------------------------------------------- passenger vs bag order --

def test_passenger_arrives_after_bag_has_been_circulating():
    """Walk 200 s instead of 50: P0001 reaches the belt at 311, P0002 at 321.

    B00001 (on belt 185) passes 30 m at 215 (owner absent), 315 -> picked 315.
    B00002 (on belt 190) passes at 220, 320 (P0002 arrives 321, just too late), 420.
    Passes while the owner is absent are not 'missed' grabs.
    """
    tr = simulate(det_config(passengers={"walk_to_carousel": "const(200)"}))
    assert t1(tr, "pax", "P0001", "arrive_carousel") == 311
    assert t1(tr, "pax", "P0002", "arrive_carousel") == 321
    assert t1(tr, "bag", "B00001", "picked") == 315
    assert t1(tr, "bag", "B00002", "picked") == 420
    assert tr.of("bag", "missed").empty

    pax = passenger_table(tr)
    assert pax.loc["P0001", "carousel_wait"] == 4
    assert pax.loc["P0002", "carousel_wait"] == 99


def test_passenger_arrives_before_bag():
    """Baseline deterministic case: the passenger waits, the bag is picked at its first pass."""
    tr = simulate(det_config())
    arrive = t1(tr, "pax", "P0001", "arrive_carousel")
    on_belt = t1(tr, "bag", "B00001", "on_belt")
    assert arrive < on_belt
    assert t1(tr, "bag", "B00001", "picked") == on_belt + 30   # first pass, no extra lap


# --------------------------------------------------------------- missed grab --

def test_missed_grab_makes_another_lap():
    """grab_probability 0.5. B00001's draws: 0.9 (at 215: miss), 0.1 (one lap
    later, 315: grab). B00002's draws: 0.1 (at 220: grab)."""
    cfg = det_config(passengers={"grab_probability": 0.5})
    tr = simulate(cfg, streams=FixedGrabs(cfg.seed, {1: [0.9, 0.1], 2: [0.1]}))

    assert times(tr, "bag", "B00001", "missed") == [215]
    assert t1(tr, "bag", "B00001", "picked") == 315
    assert t1(tr, "bag", "B00002", "picked") == 220
    assert t1(tr, "pax", "P0001", "exit") == 315

    k = compute_kpis(tr)
    assert k["carousels"]["1"]["missed_grabs"] == 1
    missed = tr.of("bag", "missed").iloc[0]
    assert missed["ref"] == "P0001" and missed["x"] == 30


def test_several_misses_in_a_row():
    cfg = det_config(passengers={"grab_probability": 0.5})
    # B00001 misses at 215 and 315, grabs at 415; B00002 misses at 220, grabs at 320
    tr = simulate(cfg, streams=FixedGrabs(cfg.seed, {1: [0.9, 0.9, 0.1], 2: [0.9, 0.1]}))
    assert times(tr, "bag", "B00001", "missed") == [215, 315]
    assert t1(tr, "bag", "B00001", "picked") == 415
    assert t1(tr, "bag", "B00002", "picked") == 320


# ------------------------------------------------------------- belt blocking --

def test_belt_full_blocks_the_loader():
    """Belt capacity 1. B00001 goes on at 185. The loader finishes B00002 at 190
    but the belt is full: blocked until B00001 is picked at 215. B00002 then
    goes on at 215, passes 30 m at 245 and is picked."""
    tr = simulate(det_config(carousels=[{"id": 1, "length_m": 100, "speed_mps": 1.0, "capacity_bags": 1}]))
    assert times(tr, "loader", "L1-1", "block_start") == [190]
    assert times(tr, "loader", "L1-1", "block_end") == [215]
    assert t1(tr, "bag", "B00002", "on_belt") == 215
    assert t1(tr, "bag", "B00002", "picked") == 245

    k = compute_kpis(tr)
    assert k["carousels"]["1"]["belt_full_blocking_min"] == pytest.approx(25 / 60, abs=1e-4)
    assert k["carousels"]["1"]["loader_blocked_min"] == pytest.approx(25 / 60, abs=1e-4)
    assert k["carousels"]["1"]["peak_bags_on_belt"] == 1


def test_blocking_is_real_time_not_summed_over_loaders():
    """3 passengers, 1 bag each, 2 loaders, belt capacity 1.

    Passport (1 booth, 10 s): P1 101..111, P2 111..121, P3 121..131 -> carousel at 161, 171, 181.
    Bags unloaded 70, 80, 90; the cart leaves at 90 with all 3 and reaches the hall at 190.
    L1 takes B1, L2 takes B2 (both 190..195). At 195 L1 puts B1 on the belt; L2 finds
    the belt full: blocked from 195. L1 handles B3 195..200: blocked from 200.
    B1 picked 225 -> L2 (first in line) puts B2 on at 225; B2 picked 255 -> L1 puts
    B3 on at 255; B3 picked 285.
    Blocked: L2 195..225, L1 200..255 -> real time 195..255 = 60 s; summed 30 + 55 = 85 s.
    """
    tr = simulate(det_config(
        flights=[{"id": "F1", "aircraft": "A320", "on_blocks_min": 0, "n_pax": 3, "carousel": 1}],
        belt_loading={"loaders": 2},
        carousels=[{"id": 1, "length_m": 100, "speed_mps": 1.0, "capacity_bags": 1}],
    ))
    assert times(tr, "loader", "L1-2", "block_start") == [195]
    assert times(tr, "loader", "L1-2", "block_end") == [225]
    assert times(tr, "loader", "L1-1", "block_start") == [200]
    assert times(tr, "loader", "L1-1", "block_end") == [255]
    assert [t1(tr, "bag", b, "picked") for b in ("B00001", "B00002", "B00003")] == [225, 255, 285]

    c = compute_kpis(tr)["carousels"]["1"]
    assert c["belt_full_blocking_min"] == pytest.approx(60 / 60, abs=1e-4)
    assert c["loader_blocked_min"] == pytest.approx(85 / 60, abs=1e-4)


def test_union_length():
    from baggage.kpis import union_length

    assert union_length([]) == 0
    assert union_length([(0, 10)]) == 10
    assert union_length([(5, 15), (0, 10), (20, 25)]) == 20
    assert union_length([(0, 10), (2, 3), (10, 12)]) == 12      # nested and touching


def test_wait_thresholds_5_and_10_min():
    """B00001 misses 3 times (215, 315, 415), picked at 515: P0001 waits 515 - 161 = 354 s.
    P0002 waits 49 s. So 50 % wait more than 5 min, 0 % more than 10 min."""
    cfg = det_config(passengers={"grab_probability": 0.5})
    tr = simulate(cfg, streams=FixedGrabs(cfg.seed, {1: [0.9, 0.9, 0.9, 0.1], 2: [0.1]}))
    p = compute_kpis(tr)["passengers"]
    assert p["pct_wait_over_5_min"] == 50.0
    assert p["pct_wait_over_10_min"] == 0.0
    assert "pct_wait_over_20_min" not in p


def test_priority_split():
    k = compute_kpis(simulate(load_config(BASELINE), seed=3))
    groups = k["passengers"]["by_priority"]
    assert groups["priority"]["n"] + groups["non_priority"]["n"] == k["passengers"]["n"]
    assert groups["priority"]["n"] > 0
    assert groups["priority"]["n_with_bags"] + groups["non_priority"]["n_with_bags"] == k["passengers"]["n_with_bags"]

    none = compute_kpis(simulate(det_config()))["passengers"]["by_priority"]   # priority_share 0
    assert none["priority"]["n"] == 0 and none["priority"]["carousel_wait_mean_min"] is None
    assert none["non_priority"]["carousel_wait_mean_min"] == pytest.approx(51.5 / 60, abs=1e-4)


def test_tiny_belt_with_random_baseline_never_overflows():
    cfg = load_config(BASELINE, overrides={
        "carousels": [{"id": 1, "length_m": 70, "speed_mps": 0.45, "capacity_bags": 5}]})
    tr = simulate(cfg, seed=4)
    assert tr.completed
    assert max_bags_on_belt(tr)["1"] <= 5
    assert compute_kpis(tr)["carousels"]["1"]["belt_full_blocking_min"] > 0


# ------------------------------------------------------------ cart dispatch --

def test_timer_dispatch_sends_partial_cart():
    """Timer 5 s, 1 cart: B00001 on the cart at 70, the cart leaves at 75 with
    1 bag and is back at 75 + 100 + 80 = 255. B00002 (unloaded 80) waits on
    the ground and goes on the cart at 255."""
    tr = simulate(det_config(carts={"dispatch_rule": "timer", "dispatch_after_s": 5}))
    assert t1(tr, "bag", "B00001", "cart_depart") == 75
    assert t1(tr, "bag", "B00002", "on_cart") == 255
    departs = tr.of("cart", "depart_to_hall")
    assert list(departs["t"]) == [75, 255]
    assert list(departs["x"]) == [1, 1]


def test_full_cart_leaves_before_hold_is_empty():
    """Cart capacity 1: the first cart leaves as soon as B00001 is on it."""
    tr = simulate(det_config(carts={"capacity": 1, "count": 2}))
    assert t1(tr, "bag", "B00001", "cart_depart") == 70
    assert t1(tr, "bag", "B00002", "cart_depart") == 80
    assert tr.of("cart", "depart_to_hall")["id"].tolist() == ["F1-C1", "F1-C2"]


def test_priority_first_unloads_priority_bags_first():
    cfg = det_config(passengers={"priority_share": 0.5, "bags_per_pax": {1: 1.0}},
                     flights=[{"id": "F1", "aircraft": "A320", "on_blocks_min": 0, "n_pax": 40, "carousel": 1}],
                     ramp={"priority_first": True})
    tr = simulate(cfg, seed=2)
    unloaded = tr.of("bag", "unloaded").sort_values("t")
    priority = {b["id"]: b["priority"] for b in tr.meta["bags"]}
    flags = [priority[b] for b in unloaded["id"]]
    n_priority = sum(flags)
    assert 0 < n_priority < len(flags)
    assert flags == [True] * n_priority + [False] * (len(flags) - n_priority)


def test_passenger_without_bags_skips_carousel():
    tr = simulate(det_config(passengers={"bags_per_pax": {0: 1.0}}))
    assert tr.completed
    assert tr.of("pax", "arrive_carousel").empty
    assert tr.of("bag").empty
    assert t1(tr, "pax", "P0001", "exit") == 161          # end of passport 111 + walk 50


# --------------------------------------------------------------------------- #
# Invariants on random runs: baseline and every scenario
# --------------------------------------------------------------------------- #

def max_bags_on_belt(trace) -> dict[str, int]:
    ev = trace.events
    on = ev[(ev["entity"] == "bag") & (ev["event"] == "on_belt")]
    carousel_of = dict(zip(on["id"], on["ref"]))
    belt = ev[(ev["entity"] == "bag") & ev["event"].isin(["on_belt", "picked"])]
    result = {}
    for cid in set(carousel_of.values()):
        mine = belt[belt["id"].map(carousel_of) == cid]
        level = mine["event"].map({"on_belt": 1, "picked": -1}).cumsum()
        result[cid] = int(level.max())
    return result


@pytest.fixture(scope="module", params=SCENARIOS, ids=lambda p: p.stem)
def scenario_run(request):
    cfg = load_config(request.param)
    return cfg, simulate(cfg, seed=11)


def test_run_completes(scenario_run):
    _, tr = scenario_run
    assert tr.completed


def test_conservation(scenario_run):
    """Every bag is picked once, by its owner; every passenger exits once."""
    cfg, tr = scenario_run
    meta_bags = pd.DataFrame(tr.meta["bags"]).set_index("id")
    meta_pax = pd.DataFrame(tr.meta["passengers"]).set_index("id")

    assert len(meta_pax) == sum(f.n_pax for f in cfg.flights)
    assert len(meta_bags) == meta_pax["n_bags"].sum()

    picked = tr.of("bag", "picked")
    assert picked["id"].is_unique
    assert set(picked["id"]) == set(meta_bags.index)
    assert (picked["ref"].to_numpy() == meta_bags.loc[picked["id"], "owner"].to_numpy()).all()

    exits = tr.of("pax", "exit")
    assert exits["id"].is_unique
    assert set(exits["id"]) == set(meta_pax.index)

    # each passenger leaves exactly when their last bag is picked
    last_pick = picked.assign(owner=picked["ref"]).groupby("owner")["t"].max()
    exit_t = exits.set_index("id")["t"]
    assert np.allclose(exit_t.loc[last_pick.index], last_pick)


def test_events_in_order_for_every_entity(scenario_run):
    """Timestamps never decrease, and events follow the life cycle of §4.1."""
    _, tr = scenario_run
    ev = tr.events
    assert ev["t"].is_monotonic_increasing          # the trace is chronological

    n_bags = {p["id"]: p["n_bags"] for p in tr.meta["passengers"]}
    for pid, rows in ev[ev["entity"] == "pax"].groupby("id", sort=False):
        expected = PAX_EVENTS if n_bags[pid] > 0 else [e for e in PAX_EVENTS if e != "arrive_carousel"]
        assert rows["event"].tolist() == expected, pid

    for bid, rows in ev[ev["entity"] == "bag"].groupby("id", sort=False):
        life = [e for e in rows["event"] if e != "missed"]
        assert life == BAG_EVENTS, bid
        # misses happen only while on the belt
        events = rows["event"].tolist()
        assert all(events.index("on_belt") < i < events.index("picked")
                   for i, e in enumerate(events) if e == "missed")

    cart_cycle = ["depart_to_hall", "arrive_hall", "unloaded", "depart_to_apron", "arrive_apron"]
    for cid, rows in ev[ev["entity"] == "cart"].groupby("id", sort=False):
        events = rows["event"].tolist()
        # whole cycles, except that the run may end while the last trip is under way
        n_cycles = -(-len(events) // 5)
        assert events == (cart_cycle * n_cycles)[: len(events)], cid


def test_belt_never_exceeds_capacity(scenario_run):
    cfg, tr = scenario_run
    for cid, peak in max_bags_on_belt(tr).items():
        assert peak <= cfg.carousel(int(cid)).capacity_bags


def test_nobody_picks_another_flights_bag(scenario_run):
    _, tr = scenario_run
    owner_flight = {p["id"]: p["flight"] for p in tr.meta["passengers"]}
    picked = tr.of("bag", "picked")
    assert (picked["ref"].map(owner_flight) == picked["flight"]).all()


def test_two_flights_share_one_carousel():
    """s4: both flights' bags are mixed on carousel 1, yet every bag goes to
    its own owner, and both flights really do overlap on the belt."""
    cfg = load_config(ROOT / "configs" / "scenarios" / "s4_two_flights_same_belt.yaml")
    tr = simulate(cfg, seed=5)
    assert tr.completed

    on_belt = tr.of("bag", "on_belt")
    assert set(on_belt["ref"]) == {"1"}
    assert set(on_belt["flight"]) == {"AH1001", "AH2002"}

    owner = {b["id"]: b["owner"] for b in tr.meta["bags"]}
    owner_flight = {p["id"]: p["flight"] for p in tr.meta["passengers"]}
    picked = tr.of("bag", "picked")
    assert (picked["ref"] == picked["id"].map(owner)).all()
    assert (picked["ref"].map(owner_flight) == picked["flight"]).all()

    # the two flights' bags are on the belt at the same time
    spans = tr.of("bag").query("event in ['on_belt', 'picked']").groupby("flight")["t"].agg(["min", "max"])
    assert spans.loc["AH2002", "min"] < spans.loc["AH1001", "max"]


# ----------------------------------------------------------- reproducibility --

def test_same_seed_same_trace():
    cfg = load_config(BASELINE)
    a, b = simulate(cfg, seed=3), simulate(cfg, seed=3)
    pd.testing.assert_frame_equal(a.events, b.events)
    assert a.meta == b.meta


def test_different_seed_different_trace():
    cfg = load_config(BASELINE)
    assert not simulate(cfg, seed=3).events.equals(simulate(cfg, seed=4).events)


def test_common_random_numbers_across_scenarios():
    """Same seed: passenger attributes are identical in the baseline and in s1
    (only the number of agents changes), because they are pre-drawn per stream."""
    base = simulate(load_config(BASELINE), seed=8)
    s1 = simulate(load_config(ROOT / "configs" / "scenarios" / "s1_more_agents.yaml"), seed=8)
    assert base.meta["passengers"] == s1.meta["passengers"]
    assert base.meta["bags"] == s1.meta["bags"]
    # the passenger side before the carousel does not depend on ramp staff
    cols = ["deplaned", "start_passport", "end_passport", "arrive_carousel"]
    pd.testing.assert_frame_equal(passenger_table(base)[cols], passenger_table(s1)[cols])


def test_grab_luck_of_each_bag_is_the_same_in_every_scenario():
    """Bag k has its own grab sequence, so the number of misses before it is
    picked (its 'luck') is the same whatever the staffing, passport capacity,
    carts or second flight, even though passes happen at different times."""
    def misses(path):
        tr = simulate(load_config(path), seed=6)
        bags = [b["id"] for b in tr.meta["bags"] if b["flight"] == "AH1001"]
        counts = tr.of("bag", "missed").groupby("id").size()
        return counts.reindex(bags, fill_value=0)

    base = misses(BASELINE)
    assert base.sum() > 0                        # the test is not vacuous
    scen = ROOT / "configs" / "scenarios"
    for name in ["s1_more_agents", "s2_bigger_carts", "s3_priority_first", "s4_two_flights_same_belt",
                 "s5_two_flights_two_belts", "s6_fast_passport", "s7_slow_passport", "s8_congested_passport"]:
        other = misses(scen / f"{name}.yaml")
        pd.testing.assert_series_equal(base, other, check_names=False, obj=name)


def test_grab_draws_follow_the_bag_not_the_event_order():
    """With per-bag sequences, the same seed gives bag k the same draws even if
    the passes happen in a different order (here: passport order reversed by
    making the passport much slower)."""
    fast = simulate(det_config(passengers={"grab_probability": 0.5}), seed=9)
    slow = simulate(det_config(passengers={"grab_probability": 0.5}, passport={"service": "const(400)"}), seed=9)
    for tr in (fast, slow):
        assert tr.completed
    count = lambda tr, b: len(times(tr, "bag", b, "missed"))
    assert [count(fast, b) for b in ("B00001", "B00002")] == [count(slow, b) for b in ("B00001", "B00002")]


def test_stream_names_are_fixed():
    """Renaming a stream silently changes every result: this list is frozen."""
    assert sorted(Streams.all()) == sorted([
        "pax.n_bags", "pax.priority", "pax.walk_to_passport", "pax.walk_to_carousel",
        "pax.belt_position", "passport.service", "ramp.door_open", "ramp.hold_order",
        "ramp.unload", "carts.to_hall", "carts.return", "belt.load", "belt.grab",
    ])


def test_horizon_stops_an_unfinished_run():
    cfg = load_config(BASELINE, overrides={"sim": {"horizon_min": 5}})
    tr = simulate(cfg)
    assert not tr.completed
    assert tr.meta["end_time_s"] == 300
