"""Phase 4b: state machines, Petri net, Markov chain, diagrams, `baggage formal`."""

from pathlib import Path

import numpy as np
import pytest

from baggage.cli import main
from baggage.config import load_config
from baggage.formal.fsm import BAG, PASSENGER, check_trace
from baggage.formal.markov import compare_closed_form, generator, stationary, time_in_state
from baggage.formal.petri import PetriNet, analyse, baggage_claim_net
from baggage.model import simulate
from baggage.theory import mmc

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "configs" / "baseline.yaml"
SCEN = ROOT / "configs" / "scenarios"


# ------------------------------------------------------------- state machines --

def test_passenger_with_two_bags_is_accepted():
    events = ["deplaned", "arrive_passport_queue", "start_passport", "end_passport", "arrive_carousel",
              "pick", "pick", "exit"]
    ok, state, err = PASSENGER.run(events, {"n_bags": 2, "remaining": 2})
    assert ok and state == "EXITED", err


def test_passenger_without_bags_skips_the_carousel():
    events = ["deplaned", "arrive_passport_queue", "start_passport", "end_passport", "exit"]
    assert PASSENGER.run(events, {"n_bags": 0, "remaining": 0})[0]
    # ... and may not go to the carousel (guard n_bags > 0)
    bad = events[:-1] + ["arrive_carousel"]
    ok, _, err = PASSENGER.run(bad, {"n_bags": 0, "remaining": 0}, require_final=False)
    assert not ok and "guard false" in err


@pytest.mark.parametrize("events, ctx, fragment", [
    (["deplaned", "start_passport"], {"n_bags": 1, "remaining": 1}, "no transition"),          # skipped the queue
    (["deplaned", "arrive_passport_queue", "start_passport", "end_passport", "arrive_carousel", "exit"],
     {"n_bags": 1, "remaining": 1}, "no transition"),                                       # left without the bag
    (["deplaned", "arrive_passport_queue", "start_passport", "end_passport", "arrive_carousel", "pick", "pick"],
     {"n_bags": 1, "remaining": 1}, "no transition"),                                       # one pick too many
])
def test_illegal_passenger_sequences_are_rejected(events, ctx, fragment):
    ok, _, err = PASSENGER.run(events, ctx, require_final=False)
    assert not ok and fragment in err


def test_unfinished_passenger_is_rejected_when_final_state_required():
    ok, state, err = PASSENGER.run(["deplaned"], {"n_bags": 0, "remaining": 0})
    assert not ok and state == "WALKING_TO_PASSPORT" and "not a final state" in err


def test_bag_life_cycle():
    good = ["unloaded", "on_cart", "cart_depart", "arrive_hall", "on_belt", "missed", "missed", "picked"]
    assert BAG.run(good)[0]
    assert not BAG.run(["unloaded", "on_cart", "arrive_hall"], require_final=False)[0]     # skipped the trip
    assert not BAG.run(["unloaded", "on_cart", "cart_depart", "arrive_hall", "picked"], require_final=False)[0]


@pytest.mark.parametrize("path", [BASELINE, *sorted(SCEN.glob("*.yaml"))], ids=lambda p: p.stem)
def test_every_scenario_trace_conforms(path):
    table = check_trace(simulate(load_config(path), seed=3))
    assert table["rejected"].sum() == 0, table[table["rejected"] > 0]["first_error"].tolist()
    assert table.set_index("machine").loc["passenger", "accepted"] == sum(f.n_pax for f in load_config(path).flights)


def test_conformity_catches_a_corrupted_trace():
    trace = simulate(load_config(BASELINE), seed=3)
    ev = trace.events
    i = ev.index[(ev["entity"] == "bag") & (ev["event"] == "on_belt")][0]
    trace.events = ev.drop(index=i)                        # a bag reaches the owner without being loaded
    table = check_trace(trace).set_index("machine")
    assert table.loc["bag", "rejected"] == 1
    assert "picked" in table.loc["bag", "first_error"] or "missed" in table.loc["bag", "first_error"]


# ------------------------------------------------------------------ Petri net --

def test_petri_firing_rule():
    net = PetriNet(["a", "b"], {"t": ({"a": 2}, {"b": 1})}, {"a": 3})
    m = net.m0
    assert net.enabled(m) == ["t"]
    m = net.fire(m, "t")
    assert m == (1, 1) and net.enabled(m) == []
    with pytest.raises(ValueError):
        net.fire(m, "t")


def test_reachability_of_a_tiny_cyclic_net():
    """Two places, a token going back and forth: 2 markings, live and reversible."""
    net = PetriNet(["p", "q"], {"go": ({"p": 1}, {"q": 1}), "back": ({"q": 1}, {"p": 1})}, {"p": 1})
    g = net.reachability_graph()
    assert len(g.markings) == 2 and len(g.edges) == 2
    assert g.reversible() and all(g.live().values()) and g.dead_markings() == []


def test_baggage_net_properties():
    a = analyse(baggage_claim_net(n_bags=2, belt_capacity=1), n_bags=2, belt_capacity=1)
    assert a["n_markings"] == 46
    assert a["belt_within_capacity"] and a["bounds"]["P_belt"] == 1
    assert a["only_dead_marking_is_final"]
    assert all(a["quasi_live"].values()) and not any(a["live"].values())
    assert not a["reversible"]
    assert all(ok for ok, _ in a["invariants"].values())


def test_bigger_belt_lets_two_bags_on_it():
    a = analyse(baggage_claim_net(n_bags=2, belt_capacity=2), n_bags=2, belt_capacity=2)
    assert a["bounds"]["P_belt"] == 2 and a["only_dead_marking_is_final"]


def test_pick_needs_the_owner():
    """Synchronization: with the passenger stuck at passport (no booth), no bag is ever picked."""
    net = baggage_claim_net(booths=0)
    g = net.reachability_graph()
    picked = net.places.index("P_picked")
    assert max(m[picked] for m in g.markings) == 0


# --------------------------------------------------------------- Markov chain --

def test_generator_rows_sum_to_zero():
    Q = generator(0.5, 1.0, 2, 30)
    assert np.allclose(Q.sum(axis=1), 0)
    assert Q[3, 4] == 0.5 and Q[3, 2] == 2.0 and Q[1, 0] == 1.0     # deaths min(k, c) μ


def test_mm1_stationary_is_geometric():
    pi = stationary(generator(0.5, 1.0, 1, 200))
    k = np.arange(20)
    assert np.allclose(pi[:20], 0.5 * 0.5 ** k, atol=1e-12)


def test_ctmc_matches_closed_form():
    d = compare_closed_form(0.8 * 6 / 45, 1 / 45, 6, 400)
    assert d["abs_diff"].max() < 1e-10
    r = mmc(0.8 * 6 / 45, 1 / 45, 6)
    assert (d["k"] * d["pi_ctmc"]).sum() == pytest.approx(r.L, rel=1e-8)


def test_time_in_state_by_hand():
    """Arrivals at 0 and 1, departures at 2 and 4, window [0, 4]:
    1 customer 0..1, 2 customers 1..2, 1 customer 2..4 -> shares 0: 0, 1: 3/4, 2: 1/4."""
    h = time_in_state(np.array([0.0, 1.0]), np.array([2.0, 4.0]), 0.0, 4.0, 3)
    assert np.allclose(h, [0, 0.75, 0.25, 0])


# ------------------------------------------------------------------------ CLI --

def test_formal_command(tmp_path, capsys):
    code = main(["formal", "--reps", "1", "--jobs", "1", "--out", str(tmp_path / "out"),
                 "--figures", str(tmp_path / "figs")])
    assert code == 0
    out = capsys.readouterr().out
    assert "0 rejected entities" in out and "Bornitude" in out and "Markov" in out
    for stem in ("fsm_passenger", "fsm_bag", "fsm_cart", "fsm_flight", "fsm_loader", "petri_net",
                 "petri_reachability", "markov_chain"):
        assert (tmp_path / "figs" / f"{stem}.dot").is_file()
        assert (tmp_path / "figs" / f"{stem}.png").stat().st_size > 0
    assert (tmp_path / "figs" / "markov_pi.png").is_file()
