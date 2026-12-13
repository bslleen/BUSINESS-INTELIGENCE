"""Phase 4b: random number generators and their tests."""

import numpy as np
import pytest

from baggage.cli import main
from baggage.rngtests import (
    autocorrelations,
    chi_square_uniformity,
    minstd,
    randu,
    randu_plane_check,
    run_rng_tests,
    runs_test,
    sampling_checks,
    serial_test,
)


def test_lcg_known_values():
    # Park & Miller: from seed 1, 16807, 16807^2 mod (2^31 - 1), ...
    assert minstd(1).integers(3).tolist() == [16807, 282475249, 1622650073]
    # RANDU from seed 1: 65539, 65539^2 mod 2^31, ...
    assert randu(1).integers(3).tolist() == [65539, 393225, 1769499]
    # Park & Miller's published check: the 10 000th value from seed 1 is 1 043 618 065
    assert minstd(1).integers(10_000)[-1] == 1_043_618_065


def test_randu_rejects_even_seed():
    with pytest.raises(ValueError):
        randu(2)


def test_randu_triples_lie_on_planes():
    u = randu(1).uniforms(30_000)
    assert randu_plane_check(u) == 1.0
    assert randu_plane_check(np.random.default_rng(0).random(30_000)) < 0.01


def test_chi_square_detects_non_uniform():
    rng = np.random.default_rng(1)
    assert chi_square_uniformity(rng.random(50_000))[1] > 0.001
    assert chi_square_uniformity(rng.random(50_000) ** 2)[1] < 1e-6


def test_runs_test_detects_alternation():
    u = np.tile([0.2, 0.8], 5000)            # perfectly alternating: far too many runs
    z, p = runs_test(u)
    assert z > 10 and p < 1e-6


def test_autocorrelation_of_a_correlated_sequence():
    rng = np.random.default_rng(2)
    x = rng.random(20_001)
    u = (x[1:] + x[:-1]) / 2                  # moving average: lag-1 correlation 0.5
    assert autocorrelations(u, 1)[0] == pytest.approx(0.5, abs=0.03)


def test_serial_test_sees_randu_but_not_pcg64():
    """With the battery's 16 x 16 x 16 cells the 15 planes leave most cells empty.
    (With coarse 10 x 10 x 10 cells the planes cross most cells and the test is much
    weaker: the grid must be fine compared with the spacing of the planes.)"""
    pcg = np.random.default_rng(3).random(100_000)
    bad = randu(3).uniforms(100_000)
    assert serial_test(pcg, 3, 16)[1] > 0.001
    assert serial_test(bad, 3, 16)[1] < 1e-10
    assert serial_test(bad, 3, 10)[1] > serial_test(bad, 3, 16)[1]


def test_battery_verdicts():
    summary, detail, acf, first = run_rng_tests(n=30_000, reps=12)
    fails = summary[summary["verdict"] == "FAILS"]
    assert list(zip(fails["generator"].str.split(" ").str[0], fails["test"])) == [
        ("RANDU", "Serial test, triples (16 x 16 x 16 cells)")]
    assert len(detail) == 3 * 6 * 12 and len(acf) == 3 * 10


def test_samplers_follow_their_distribution():
    table, _ = sampling_checks(n=20_000)
    assert (table["p_value"] > 0.001).all(), table


def test_rngtest_command(tmp_path, capsys):
    code = main(["rngtest", "--n", "20000", "--reps", "6", "--out", str(tmp_path / "out"),
                 "--figures", str(tmp_path / "figs")])
    assert code == 0
    assert "RANDU" in capsys.readouterr().out
    for f in ("rng_planes.png", "rng_autocorrelation.png", "sampling_check.png"):
        assert (tmp_path / "figs" / f).stat().st_size > 0
