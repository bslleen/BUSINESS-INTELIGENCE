"""Phase 3: replications, CIs, paired comparison, sweeps, `baggage compare` / `sweep`."""

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from baggage.cli import main
from baggage.config import load_config
from baggage.experiment import (
    Replications,
    paired_difference,
    replicate,
    reps_needed,
    seeds_for,
    set_param,
    summarize,
    sweep,
    t_interval,
    with_param,
)
from baggage.kpis import FLAT_METRICS, compute_kpis, flat_kpis
from baggage.model import simulate

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "configs" / "baseline.yaml"
SCEN = ROOT / "configs" / "scenarios"


# ----------------------------------------------------------------- statistics --

def test_t_interval_by_hand():
    ci = t_interval([1, 2, 3, 4, 5])
    hw = stats.t.ppf(0.975, 4) * math.sqrt(2.5) / math.sqrt(5)      # sd = sqrt(2.5)
    assert ci["mean"] == 3 and ci["n"] == 5
    assert ci["half_width"] == pytest.approx(hw)
    assert (ci["ci_low"], ci["ci_high"]) == pytest.approx((3 - hw, 3 + hw))


def test_t_interval_ignores_nan_and_handles_tiny_samples():
    assert t_interval([1, 2, float("nan"), 3])["n"] == 3
    assert math.isnan(t_interval([4.0])["half_width"])
    assert t_interval([])["n"] == 0


def test_reps_needed():
    assert reps_needed(30, 0.04) == 30            # already below 5 %
    assert reps_needed(30, 0.10) == 120           # half-width ~ 1/sqrt(R): 30 * (0.10/0.05)^2
    assert reps_needed(30, float("nan")) == 30


def _fake(values: dict[str, list[float]], seeds=None) -> Replications:
    df = pd.DataFrame(values, index=pd.Index(seeds or list(range(1, len(next(iter(values.values()))) + 1)),
                                             name="seed"))
    return Replications("x", None, df, np.array([]))


def test_summarize_relative_half_width():
    s = summarize(_fake({"carousel_wait_mean": [9, 10, 11, 10]}))
    row = s.loc["carousel_wait_mean"]
    assert row["mean"] == 10
    assert row["rel_half_width"] == pytest.approx(row["half_width"] / 10)
    assert row["reps_needed"] == reps_needed(4, row["rel_half_width"])
    assert not row["enough_reps"]


def test_paired_difference_verdicts():
    base = _fake({"carousel_wait_mean": [5, 6, 7, 8], "util_booths": [50, 50, 50, 50]})
    better = _fake({"carousel_wait_mean": [4, 5.1, 5.9, 7], "util_booths": [60, 61, 59, 60]})
    d = paired_difference(better, base)
    assert d.loc["carousel_wait_mean", "diff_mean"] == pytest.approx(-1.0)
    assert d.loc["carousel_wait_mean", "verdict"] == "significantly better"      # lower is better
    assert d.loc["util_booths", "verdict"] == "significantly higher"            # no direction

    worse = _fake({"carousel_wait_mean": [6, 7.1, 7.9, 9], "util_booths": [50, 51, 49, 50]})
    d = paired_difference(worse, base)
    assert d.loc["carousel_wait_mean", "verdict"] == "significantly worse"
    assert d.loc["util_booths", "verdict"] == "no significant difference"


def test_pairing_is_by_seed():
    """Pairing removes the between-replication noise: an unpaired CI would include 0 here."""
    base = _fake({"carousel_wait_mean": [2, 8, 4, 10]}, seeds=[1, 2, 3, 4])
    scen = _fake({"carousel_wait_mean": [9.9, 3.9, 7.9, 1.9]}, seeds=[4, 3, 2, 1])    # same values - 0.1, shuffled
    d = paired_difference(scen, base)
    assert d.loc["carousel_wait_mean", "diff_mean"] == pytest.approx(-0.1)
    assert d.loc["carousel_wait_mean", "verdict"] == "significantly better"


def test_every_flat_metric_has_a_label():
    k = flat_kpis(compute_kpis(simulate(load_config(BASELINE), seed=1)))
    assert set(k) == set(FLAT_METRICS)


# ----------------------------------------------------------------- parameters --

def test_set_param_paths():
    data = {"ramp": {"agents": 3}, "flights": [{"t": 0}, {"t": 10}], "carousels": [{"v": 1}, {"v": 2}]}
    set_param(data, "ramp.agents", 5)
    set_param(data, "flights[1].t", 3)
    set_param(data, "carousels[*].v", 0.4)
    assert data == {"ramp": {"agents": 5}, "flights": [{"t": 0}, {"t": 3}], "carousels": [{"v": 0.4}, {"v": 0.4}]}
    with pytest.raises(KeyError):
        set_param(data, "ramp.agnets", 1)
    with pytest.raises(IndexError):
        set_param(data, "flights[5].t", 1)


def test_with_param_revalidates():
    cfg = load_config(BASELINE)
    assert with_param(cfg, "passport.booths", 8).passport.booths == 8
    assert cfg.passport.booths == 6                      # the original is untouched
    with pytest.raises(Exception):
        with_param(cfg, "passport.booths", 0)


# --------------------------------------------------------------- replications --

def test_seeds_are_the_same_in_every_scenario():
    assert seeds_for(load_config(BASELINE), 3) == [1, 2, 3]
    assert seeds_for(load_config(SCEN / "s6_fast_passport.yaml"), 3) == [1, 2, 3]


def test_replicate_is_reproducible_and_independent_of_jobs():
    cfg = load_config(BASELINE)
    a = replicate(cfg, 3, jobs=1)
    b = replicate(cfg, 3, jobs=2)
    pd.testing.assert_frame_equal(a.metrics, b.metrics)
    assert list(a.metrics.index) == [1, 2, 3]
    assert np.array_equal(a.carousel_waits, b.carousel_waits)
    # replication r is exactly the single run with seed r
    single = flat_kpis(compute_kpis(simulate(cfg, seed=2)))
    assert a.metrics.loc[2, "carousel_wait_mean"] == single["carousel_wait_mean"]


def test_crn_identical_configs_give_zero_difference():
    cfg = load_config(BASELINE)
    d = paired_difference(replicate(cfg, 3), replicate(cfg, 3))
    assert (d["diff_mean"] == 0).all()
    assert (d["verdict"] == "no significant difference").all()


def test_replicate_needs_two_reps():
    with pytest.raises(ValueError):
        replicate(load_config(BASELINE), 1)


def test_sweep_shape():
    df = sweep(load_config(BASELINE), "ramp.agents", [2, 4], reps=2)
    assert set(df["value"]) == {2, 4}
    assert set(df["metric"]) == set(FLAT_METRICS)
    assert (df["n"] == 2).all()


def test_flight_gap_scenarios_use_3_minutes():
    for name in ("s4_two_flights_same_belt", "s5_two_flights_two_belts"):
        assert load_config(SCEN / f"{name}.yaml").flights[1].on_blocks_min == 3


# ------------------------------------------------------------------------ CLI --

def test_compare_command(tmp_path, capsys):
    scen = [SCEN / f for f in ("s3_priority_first.yaml", "s6_fast_passport.yaml",
                               "s4_two_flights_same_belt.yaml", "s5_two_flights_two_belts.yaml")]
    code = main(["compare", "--scenarios", *map(str, scen), "--baseline", str(BASELINE), "--reps", "2",
                 "--jobs", "1", "--out", str(tmp_path / "out"), "--figures", str(tmp_path / "figs")])
    assert code == 0
    out = capsys.readouterr().out
    assert "Policy scenarios vs baseline" in out and "s5 - s4" in out and "Priority vs non-priority" in out
    summary = pd.read_csv(tmp_path / "out" / "summary.csv")
    assert set(summary["scenario"]) == {"baseline", "s3_priority_first", "s6_fast_passport",
                                        "s4_two_flights_same_belt", "s5_two_flights_two_belts"}
    paired = pd.read_csv(tmp_path / "out" / "paired.csv")
    assert set(paired["comparison"]) == {"s3 - s0", "s6 - s0", "s4 - s0", "s5 - s0", "s5 vs s4"}
    assert set(paired.groupby("comparison")["group"].first().items()) == {
        ("s3 - s0", "policy"), ("s6 - s0", "policy"), ("s4 - s0", "stress"), ("s5 - s0", "stress"),
        ("s5 vs s4", "pair")}
    for f in ("compare_means_policy.png", "compare_means_stress.png", "compare_paired_policy.png",
              "compare_paired_stress.png", "compare_wait_boxplots.png", "priority_split.png"):
        assert (tmp_path / "figs" / f).stat().st_size > 0
    assert "| KPI" in (tmp_path / "out" / "comparison.md").read_text()


def test_verdicts_only_for_policy_and_reference_pair():
    from baggage.comparison import comparison_tables

    names = ["s1_more_agents", "s4_two_flights_same_belt", "s5_two_flights_two_belts"]
    results = {"baseline": replicate(load_config(BASELINE), 2)}
    for n in names:
        results[n] = replicate(load_config(SCEN / f"{n}.yaml"), 2)
    t = comparison_tables(results)
    verdict_marks = ("✓", "✗", "n.s.", "↑", "↓")
    as_text = lambda df: " ".join(df.astype(str).to_numpy().ravel())
    assert any(m in as_text(t["paired_policy"]) for m in verdict_marks)
    assert any(m in as_text(t["paired_pair"]) for m in verdict_marks)
    assert not any(m in as_text(t["paired_stress"]) for m in verdict_marks)
    assert list(t["paired_pair"].index) == ["s5 vs s4"]
    assert list(t["kpis_policy"].columns) == ["s0", "s1"]
    assert list(t["kpis_stress"].columns) == ["s0", "s4", "s5"]


def test_scenarios_declare_their_kind():
    kinds = {p.stem: load_config(p).kind for p in SCEN.glob("*.yaml")}
    assert kinds == {
        "s1_more_agents": "policy", "s2_bigger_carts": "policy", "s3_priority_first": "policy",
        "s6_fast_passport": "policy", "s4_two_flights_same_belt": "stress",
        "s5_two_flights_two_belts": "stress", "s7_slow_passport": "stress", "s8_congested_passport": "stress",
        "s9_three_loaders": "policy",
    }
    assert load_config(BASELINE).kind is None


def test_compare_rejects_scenario_without_kind(tmp_path):
    from baggage.comparison import run_compare

    f = tmp_path / "nokind.yaml"
    f.write_text(f"extends: {BASELINE}\nramp:\n  agents: 4\n")
    with pytest.raises(ValueError, match="kind"):
        run_compare([f], reps=2, jobs=1, out_dir=tmp_path, fig_dir=None, baseline=BASELINE, log=lambda *_: None)


def test_findings_are_generated_from_saved_results(tmp_path, monkeypatch):
    """Small end-to-end run: compare + shortened sweeps -> findings.md with the 5 sections."""
    import baggage.experiment as ex
    from baggage.comparison import run_compare, run_sweeps
    from baggage.findings import write_findings

    for name in ("agents", "cart_capacity", "booths", "flight_gap"):
        monkeypatch.setitem(ex.SWEEP_PRESETS, name, [(p, param, values[:2] if name != "flight_gap" else [0, 15])
                                                     for p, param, values in ex.SWEEP_PRESETS[name]])
    scen = [SCEN / f"{n}.yaml" for n in ("s1_more_agents", "s2_bigger_carts", "s3_priority_first",
                                         "s6_fast_passport", "s4_two_flights_same_belt", "s5_two_flights_two_belts",
                                         "s9_three_loaders")]
    quiet = lambda *_: None
    run_compare(scen, reps=3, jobs=1, out_dir=tmp_path / "compare", fig_dir=None, baseline=BASELINE, log=quiet)
    run_sweeps(["agents", "cart_capacity", "booths", "flight_gap"], reps=3, jobs=1,
               out_dir=tmp_path / "sweeps", fig_dir=None, log=quiet)
    text = write_findings(tmp_path / "compare", tmp_path / "sweeps", tmp_path / "findings.md").read_text()
    for heading in ("### 1. Ramp agents", "### 2. Priority", "### 3. Carts", "### 4. The passport paradox",
                    "### 5. When does a second carousel pay off?", "### 6. The bottleneck is aircraft unloading"):
        assert heading in text
    assert "95 % CI" in text and "-0.00" not in text


def test_sweep_command_custom(tmp_path, capsys):
    code = main(["sweep", "--config", str(BASELINE), "--param", "carousels[*].speed_mps", "--values", "0.3", "0.6",
                 "--reps", "2", "--jobs", "1", "--out", str(tmp_path), "--figures", str(tmp_path)])
    assert code == 0
    assert "0.3" in capsys.readouterr().out
    assert (tmp_path / "sweep_baseline_carousels_speed_mps.png").is_file()
