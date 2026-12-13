"""Phase 2: trace persistence, KPI JSON and the `baggage run` command."""

import json
from pathlib import Path

import pandas as pd
import pytest

from baggage.cli import main
from baggage.config import load_config
from baggage.kpis import compute_kpis
from baggage.model import simulate
from baggage.trace import COLUMNS, Trace

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "configs" / "baseline.yaml"


@pytest.fixture(scope="module")
def trace():
    return simulate(load_config(BASELINE), seed=2)


@pytest.mark.parametrize("suffix", [".parquet", ".json"])
def test_save_load_round_trip(trace, tmp_path, suffix):
    path = trace.save(tmp_path / f"run{suffix}")
    loaded = Trace.load(path)
    assert list(loaded.events.columns) == COLUMNS
    pd.testing.assert_frame_equal(loaded.events, trace.events, check_dtype=False)
    assert loaded.meta == json.loads(json.dumps(trace.meta))


def test_metadata_is_enough_for_the_visualizer(trace):
    meta = trace.meta
    assert meta["seed"] == 2 and meta["scenario"] == "baseline"
    carousel = meta["layout"]["carousels"][0]
    assert {"length_m", "speed_mps", "capacity_bags", "lap_time_s"} <= set(carousel)
    assert {"id", "flight", "n_bags", "priority", "belt_position_m"} <= set(meta["passengers"][0])
    assert {"id", "owner", "flight", "priority"} <= set(meta["bags"][0])
    assert meta["config"]["passport"]["service"] == "exp(45)"


def test_unknown_format(trace, tmp_path):
    with pytest.raises(ValueError, match="unsupported"):
        trace.save(tmp_path / "run.csv")


def test_kpis_are_json_serializable(trace):
    k = compute_kpis(trace)
    json.dumps(k)
    assert k["passengers"]["exited"] == k["passengers"]["n"] == 160
    for r in k["resources"].values():
        assert 0 < r["utilization"] <= r["active_utilization"] <= 1


def test_run_command_writes_trace_and_kpis(tmp_path, capsys):
    code = main(["run", "--config", str(BASELINE), "--seed", "1", "--out", str(tmp_path)])
    assert code == 0
    out = capsys.readouterr().out
    assert "Carousel wait" in out and "AH1001" in out

    trace = Trace.load(tmp_path / "baseline_seed1.parquet")
    kpis = json.loads((tmp_path / "baseline_seed1_kpis.json").read_text())
    assert kpis == compute_kpis(trace)


def test_run_command_json_format(tmp_path):
    assert main(["run", "--config", str(BASELINE), "--out", str(tmp_path), "--format", "json"]) == 0
    assert (tmp_path / "baseline_seed1.json").is_file()
