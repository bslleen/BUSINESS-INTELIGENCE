"""Phase 4: queueing theory, the M/M/c sub-model, Little's law, `baggage validate`."""

import math
from pathlib import Path

import numpy as np
import pytest

from baggage.cli import main
from baggage.config import load_config
from baggage.model import simulate
from baggage.theory import arrival_rate_for, erlang_b, erlang_c, mmc, mmc_state_probabilities
from baggage.validation import little_check, mmc_submodel, mmc_validation

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "configs" / "baseline.yaml"


# ------------------------------------------------------------------ theory --

def test_erlang_b_by_hand():
    # B(1, a) = a / (1 + a);  B(2, 1) = (1/2) / (1 + 1 + 1/2) = 0.2
    assert erlang_b(1, 3.0) == pytest.approx(0.75)
    assert erlang_b(2, 1.0) == pytest.approx(0.2)
    assert erlang_b(0, 5.0) == 1.0


def test_mmc_textbook_example():
    """λ = 2, μ = 1, c = 3: a = 2, ρ = 2/3.
    P0 = 1 / (1 + 2 + 2 + (8/6) * 3) = 1/9;  C = (8/6)·3·(1/9) = 4/9;
    Lq = C ρ / (1 - ρ) = 8/9;  Wq = Lq / λ = 4/9;  W = Wq + 1;  L = λ W."""
    r = mmc(2.0, 1.0, 3)
    assert r.rho == pytest.approx(2 / 3)
    assert r.p0 == pytest.approx(1 / 9)
    assert r.p_wait == pytest.approx(4 / 9)
    assert r.Lq == pytest.approx(8 / 9)
    assert r.Wq == pytest.approx(4 / 9)
    assert r.W == pytest.approx(13 / 9)
    assert r.L == pytest.approx(26 / 9)


@pytest.mark.parametrize("lam, mu", [(0.5, 1.0), (0.9, 1.0), (1 / 60, 1 / 45)])
def test_mm1_closed_forms(lam, mu):
    rho = lam / mu
    r = mmc(lam, mu, 1)
    assert r.p_wait == pytest.approx(rho)                       # M/M/1: P(wait) = ρ
    assert r.Lq == pytest.approx(rho ** 2 / (1 - rho))
    assert r.Wq == pytest.approx(rho / (mu - lam))
    assert r.p0 == pytest.approx(1 - rho)


def test_littles_law_inside_the_formulas():
    r = mmc(arrival_rate_for(0.8, 1 / 45, 6), 1 / 45, 6)
    assert r.Lq == pytest.approx(r.lam * r.Wq)
    assert r.L == pytest.approx(r.lam * r.W)
    assert r.L == pytest.approx(r.Lq + r.a)


def test_state_probabilities_are_consistent():
    lam, mu, c = arrival_rate_for(0.8, 1 / 45, 6), 1 / 45, 6
    pi = mmc_state_probabilities(lam, mu, c, 400)
    r = mmc(lam, mu, c)
    assert pi.sum() == pytest.approx(1.0, abs=1e-9)
    assert pi[0] == pytest.approx(r.p0)
    assert pi[c:].sum() == pytest.approx(r.p_wait, abs=1e-9)        # P(wait) = P(N >= c)
    assert (np.arange(len(pi)) * pi).sum() == pytest.approx(r.L, rel=1e-9)


def test_unstable_queue_is_rejected():
    with pytest.raises(ValueError, match="unstable"):
        mmc(1.0, 0.25, 4)        # ρ = 1
    with pytest.raises(ValueError, match="unstable"):
        erlang_c(2, 3.0)


# --------------------------------------------------------------- sub-model --

def test_submodel_is_reproducible():
    a = mmc_submodel(0.1, 1 / 45, 6, 2000, 200, seed=3)
    b = mmc_submodel(0.1, 1 / 45, 6, 2000, 200, seed=3)
    assert a == b


def test_submodel_matches_erlang_c():
    """Short version of the Phase 4 check: |z| < 4 for every metric (a false alarm
    has probability < 1e-4 per metric if the model is right)."""
    table, _ = mmc_validation([0.7], mu=1 / 45, c=6, reps=12, n_customers=6000, warmup=600)
    assert (table["z"].abs() < 4).all(), table[["metric", "theory", "sim_mean", "z"]]


def test_submodel_with_one_server_is_mm1():
    lam, mu = 0.5, 1.0
    reps = [mmc_submodel(lam, mu, 1, 8000, 800, seed=s)["Wq"] for s in range(1, 11)]
    assert np.mean(reps) == pytest.approx(mmc(lam, mu, 1).Wq, rel=0.12)


def test_submodel_warmup_must_leave_customers():
    with pytest.raises(ValueError):
        mmc_submodel(0.1, 1 / 45, 6, 100, 100, seed=1)


# ------------------------------------------------------------ Little's law --

@pytest.mark.parametrize("scenario", ["baseline.yaml", "scenarios/s4_two_flights_same_belt.yaml"])
def test_littles_law_holds_exactly_on_model_traces(scenario):
    rows = little_check(simulate(load_config(ROOT / "configs" / scenario), seed=5))
    assert {r["area"] for r in rows} == {"passport_queue", "passport_hall", "carousel_area"}
    for r in rows:
        assert r["rel_error"] < 1e-12, r


def test_little_check_by_hand_on_deterministic_run():
    """Deterministic config of test_model: passport queue waits 0 s and 9 s over the
    window 101..111 s: λ = 2/10, W = 4.5 s, L = λW = 0.9 (the KPI found 0.9 by hand)."""
    from tests.test_model import det_config

    rows = {r["area"]: r for r in little_check(simulate(det_config()))}
    q = rows["passport_queue"]
    assert q["L"] == pytest.approx(0.9)
    assert q["lambda_W"] == pytest.approx(0.9)
    assert q["W_min"] == pytest.approx(4.5 / 60)


# --------------------------------------------------------------------- CLI --

def test_validate_command(tmp_path, capsys):
    code = main(["validate", "--reps", "3", "--customers", "1500", "--warmup", "150", "--rho", "0.6",
                 "--jobs", "1", "--out", str(tmp_path / "out"), "--figures", str(tmp_path / "figs")])
    assert code == 0
    out = capsys.readouterr().out
    assert "Erlang C" in out and "Little" in out and "Face validity" in out
    for f in ("validation.md", "mmc_vs_erlang_c.csv", "little_law.csv", "face_validity.csv"):
        assert (tmp_path / "out" / f).is_file()
    for f in ("validation_mmc.png", "validation_little.png"):
        assert (tmp_path / "figs" / f).stat().st_size > 0
