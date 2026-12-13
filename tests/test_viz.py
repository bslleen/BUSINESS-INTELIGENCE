"""Phase 5: the replay. Geometry and positions are tested without a window;
drawing is tested headless (SDL dummy driver)."""

import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from baggage.config import load_config
from baggage.model import simulate

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "configs" / "baseline.yaml"
S4 = ROOT / "configs" / "scenarios" / "s4_two_flights_same_belt.yaml"


def test_engine_never_imports_pygame():
    """PLAN.md §12: the engine stays free of pygame; the viz reads traces only."""
    code = ("import sys, baggage, baggage.cli, baggage.model, baggage.kpis, baggage.experiment, "
            "baggage.validation, baggage.formal.report, baggage.rngtests\n"
            "from baggage.cli import main\n"
            "main(['run', '--config', sys.argv[1], '--out', sys.argv[2]])\n"
            "assert 'pygame' not in sys.modules and 'viz' not in sys.modules, 'engine imported pygame/viz'")
    out = subprocess.run([sys.executable, "-c", code, str(BASELINE), "/tmp/_baggage_viz_test"],
                         capture_output=True, text=True)
    assert out.returncode == 0, out.stderr


pytest.importorskip("pygame")

from viz.interpolate import Scene  # noqa: E402
from viz.labels import labels  # noqa: E402
from viz.layout import Layout, Polyline, Stadium, smoothstep  # noqa: E402


@pytest.fixture(scope="module")
def scene():
    return Scene(simulate(load_config(BASELINE), seed=1))


# ------------------------------------------------------------------- geometry --

def test_stadium_perimeter_maps_to_belt_length():
    st = Stadium(cx=500, cy=400, r=60, straight=180, belt_length_m=70, speed_mps=0.45)
    assert st.perimeter == pytest.approx(2 * 180 + 2 * math.pi * 60)
    x0, y0, *_ = st.at_belt_position(0)
    x1, y1, *_ = st.at_belt_position(70)                     # one full lap = back at the loading point
    assert (x0, y0) == pytest.approx((x1, y1))
    assert (x0, y0) == pytest.approx(st.loading_point)


def test_stadium_is_continuous():
    st = Stadium(500, 400, 60, 180, 70, 0.45)
    pts = np.array([st.at_distance(d)[:2] for d in np.linspace(0, st.perimeter, 2000)])
    steps = np.hypot(*np.diff(pts, axis=0).T)
    assert steps.max() < 2 * st.perimeter / 2000                # no jumps between the four pieces


def test_polyline_and_easing():
    p = Polyline([(0, 0), (10, 0), (10, 10)])
    assert p.length == 20
    assert p.point_at(0.25) == pytest.approx((5, 0))
    assert p.point_at(0.75) == pytest.approx((10, 5))
    assert smoothstep(0) == 0 and smoothstep(1) == 1 and smoothstep(0.5) == 0.5


def test_queue_slots_are_distinct_and_snake():
    lay = Layout([{"id": "F1", "aircraft": "A320"}], [{"id": 1, "length_m": 70, "speed_mps": 0.45}], 6, 3)
    slots = [lay.queue_slot(k) for k in range(200)]
    assert len(set(slots)) == 200, (lay.slots_per_row, lay.queue_rows)
    row0_end, row1_start = slots[lay.slots_per_row - 1], slots[lay.slots_per_row]
    assert row1_start[0] == pytest.approx(row0_end[0], abs=1)  # the snake turns at the same end


# ------------------------------------------------------------------ positions --

def test_bag_on_belt_is_exactly_where_the_model_says(scene):
    """Just before a bag is picked, its drawn position is its owner's belt position:
    the analytic formula x = ((t - t0) v) mod L is reproduced to the frame."""
    meta = {p["id"]: p for p in scene.trace.meta["passengers"]}
    checked = 0
    for i, bid in enumerate(scene.b_ids):
        t = scene.b_pick[i] - 1e-6
        fr = scene.frame(t)
        owner = meta[scene.p_ids[scene.b_owner[i]]]
        st = scene.layout.stadium[scene.b_carousel[i]]
        x, y, *_ = st.at_belt_position(owner["belt_position_m"])
        drawn = [b for b in fr.bags if b.on_belt and abs(b.x - x) < 0.5 and abs(b.y - y) < 0.5]
        assert drawn, f"{bid} not at its owner's belt position at pick time"
        checked += 1
        if checked == 25:
            break


def test_belt_count_matches_trace(scene):
    ev = scene.trace.events
    for t in (700, 900, 1200):
        fr = scene.frame(t)
        on = ev[(ev["entity"] == "bag") & (ev["event"] == "on_belt") & (ev["t"] <= t)]["id"]
        off = ev[(ev["entity"] == "bag") & (ev["event"] == "picked") & (ev["t"] <= t)]["id"]
        assert fr.belt_load["1"] == len(set(on) - set(off))


def test_every_passenger_is_counted_once(scene):
    for t in (0, 300, 800, 1500, scene.end_time):
        c = scene.frame(t).counters["pax"]
        assert c["in_passport"] + c["walking"] + c["waiting"] + c["exited"] == c["deplaned"] <= len(scene.p_ids)


def test_queue_order_follows_arrival(scene):
    t = 700.0
    fr = scene.frame(t)
    queued = sorted((p for p in fr.pax if p.kind == "queue"), key=lambda p: scene.p_q[p.index])
    slots = [scene.layout.queue_slot(k) for k in range(len(queued))]
    assert np.allclose([(p.x, p.y) for p in queued], slots)


def test_frames_are_a_function_of_time(scene):
    """Seek/rewind safety: the same t gives the same frame, whatever came before."""
    a = scene.frame(850)
    scene.frame(1700)
    b = scene.frame(850)
    assert [(p.x, p.y, p.kind) for p in a.pax] == [(p.x, p.y, p.kind) for p in b.pax]
    assert [(q.x, q.y) for q in a.bags] == [(q.x, q.y) for q in b.bags]


def test_labels_follow_lang(scene):
    assert scene.lang == "fr"
    assert labels("fr")["passport"] == "Contrôle des passeports"
    assert labels("fr")["belt"].format(n=1) == "Tapis 1"
    assert labels("en")["apron"] == "Apron"
    assert labels("xx") == labels("fr")


# ------------------------------------------------------------------ headless --

def test_headless_screenshot_and_benchmark(tmp_path):
    trace = simulate(load_config(S4), seed=1)
    path = trace.save(tmp_path / "s4.parquet")
    env = {**os.environ, "SDL_VIDEODRIVER": "dummy"}
    out = subprocess.run([sys.executable, "-m", "baggage.cli", "viz", "--trace", str(path), "--screenshot", "900",
                          "--out", str(tmp_path / "shot")], capture_output=True, text=True, env=env, cwd=ROOT)
    assert out.returncode == 0, out.stderr
    assert (tmp_path / "shot_t00900.png").stat().st_size > 10_000
    out = subprocess.run([sys.executable, "-m", "baggage.cli", "viz", "--trace", str(path), "--benchmark", "60"],
                         capture_output=True, text=True, env=env, cwd=ROOT)
    assert out.returncode == 0, out.stderr
    fps = float(out.stdout.split("(")[1].split(" FPS")[0])
    assert fps > 60, out.stdout
