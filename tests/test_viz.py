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
    lay = Layout([{"id": "F1", "aircraft": "A320"}], [{"id": 1, "length_m": 70, "speed_mps": 0.45}], 6, 3, crowd=200)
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
    assert labels("fr")["p2"] == "Contrôle passeports"
    assert set(labels("fr")) == set(labels("en"))
    assert labels("fr")["belt"].format(n=1) == "Tapis 1"
    assert labels("en")["airside"] == "AIRSIDE"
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


# ------------------------------------------------------------------ Phase 6 --

def test_chart_series_match_the_frames(scene):
    """The HUD mini-charts use exact counts: at grid times they equal the frame counters."""
    for t in (600.0, 850.0, 1200.0):
        k = int(t // scene.SERIES_STEP_S)
        assert scene.series_t[k] == t
        fr = scene.frame(t)
        assert scene.series["waiting"][k] == fr.counters["pax"]["waiting"]
        assert scene.series["belt"][k] == fr.counters["bags"]["on_belt"]
        assert scene.series["queue"][k] == sum(1 for p in fr.pax if p.kind == "queue")


def test_timeline_of_a_passenger(scene):
    i = scene.p_idx["P0024"]
    rows = scene.timeline(i)
    times = [t for t, _, _ in rows]
    assert times == sorted(times)
    assert rows[0][1] == "débarque" and rows[-1][1] == "sortie"
    picked = [r for r in rows if "récupéré" in r[1]]
    assert len(picked) == scene.p_nbags[i] == 2
    assert any("manqué" in r[2] for r in picked)                    # P0024 misses one pass
    assert rows[-1][0] == pytest.approx(max(t for t, w, _ in picked))   # leaves with the last bag


def test_every_bag_knows_its_owner(scene):
    fr = scene.frame(1100)
    for b in fr.bags:
        assert scene.b_owner[b.index] == b.owner


def _app(trace_path):
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    from viz.app import App

    return App(trace_path, headless=True)


@pytest.fixture(scope="module")
def s4_app(tmp_path_factory):
    path = simulate(load_config(S4), seed=1).save(tmp_path_factory.mktemp("s4") / "s4.parquet")
    return _app(path)


def test_click_selects_the_nearest_passenger(s4_app):
    app = s4_app
    app.seek(1500)
    fr = app.draw(None)
    target = next(p for p in fr.pax if p.kind == "wait")
    assert app.click((target.x + 3, target.y - 2)) == target.index
    assert app.click((5, 5)) is None                                 # empty space clears the selection


def test_flight_keys_toggle(s4_app):
    app = s4_app
    app.toggle_flight(1)
    assert app.flight_hl == 1
    app.toggle_flight(1)
    assert app.flight_hl is None
    app.toggle_flight(3)                                             # no 4th flight: ignored
    assert app.flight_hl is None


def test_tooltip_never_covers_a_belt(s4_app):
    import pygame

    r = s4_app.renderer
    for st in r.scene.layout.stadium.values():
        belt = pygame.Rect(st.cx - st.half_w, st.cy - st.half_h, 2 * st.half_w, 2 * st.half_h)
        most_rows = max(len(r.scene.timeline(i)) for i in range(len(r.scene.p_ids)))
        assert not pygame.Rect(*r._tooltip_place(), r.TIP_W, 54 + r.TIP_LINE * most_rows).colliderect(belt)


def test_everything_on_draws(s4_app):
    app = s4_app
    assert not (app.heatmap or app.charts or app.help)               # nothing but the airport by default
    app.heatmap, app.charts, app.help, app.flight_hl, app.debug = True, True, True, 0, True
    app.selected = app.scene.p_idx["P0024"]
    for t in (0, 900, 1500, app.scene.end_time):
        app.seek(t)
        app.draw(None)
    app.heatmap = app.charts = app.help = app.debug = False
    app.flight_hl = app.selected = None


# ---------------------------------------------------- readable in five seconds --

def _layouts():
    from viz.layout import FULL, HALVES

    for name, rect in (("baseline", FULL), ("baseline", HALVES[0]), ("s4_two_flights_same_belt", HALVES[0]),
                       ("s5_two_flights_two_belts", HALVES[1])):
        path = BASELINE if name == "baseline" else S4.parent / f"{name}.yaml"
        yield Scene(simulate(load_config(path), seed=1), rect)


@pytest.fixture(scope="module")
def scenes():
    return list(_layouts())


def test_bags_come_through_the_wall_onto_position_zero(scenes):
    for sc in scenes:
        lay = sc.layout
        for cid, st in lay.stadium.items():
            (x0, y0), end = lay.feeder(cid)
            assert y0 < lay.wall_top < lay.wall_bottom < end[1]       # from the airside, into the hall
            assert end == pytest.approx(st.at_belt_position(0)[:2])


def test_a_bag_never_jumps(scenes):
    """From the ramp to its owner, a bag moves in small steps: people can follow it."""
    sc = scenes[0]
    for i in (3, 40, 100):
        ts = np.arange(sc.b_belt[i] - 11, sc.b_pick[i] + 20, 0.5)
        at = [next((b.x, b.y) for b in sc.frame(t).bags if b.index == i) for t in ts]
        assert np.hypot(*np.diff(at, axis=0).T).max() < 40


def test_picked_bag_slides_from_the_belt_to_its_owner(scenes):
    from viz.interpolate import PICK_S

    sc = scenes[0]
    i = 10
    t = sc.b_pick[i]
    before = next(b for b in sc.frame(t - 1e-3).bags if b.index == i)
    gap = []
    for dt in (0.01, PICK_S / 2, PICK_S - 0.01):
        fr = sc.frame(t + dt)
        bag, me = next(b for b in fr.bags if b.index == i), next(p for p in fr.pax if p.index == sc.b_owner[i])
        if dt == 0.01:
            assert math.dist((bag.x, bag.y), (before.x, before.y)) < 2
        gap.append(math.dist((bag.x, bag.y), (me.x, me.y)))
    assert gap[-1] < 50


def test_everyone_waits_in_the_hall_and_off_the_belt(scenes):
    for sc in scenes:
        hall = sc.layout.zones["hall"]
        for t in (800, 1500):
            for p in sc.frame(t).pax:
                if p.kind == "wait":
                    assert hall.x < p.x < hall.right and hall.y < p.y < hall.bottom
                    for st in sc.layout.stadium.values():
                        dx = max(abs(p.x - st.cx) - st.straight / 2, 0)
                        dy = max(abs(p.y - st.cy) - st.side / 2, 0)
                        assert math.hypot(dx, dy) > st.r


def test_waiting_passengers_stand_at_the_edge_of_the_belt(scenes):
    """One or two rows: nobody who waits stands elsewhere in the hall."""
    for sc in scenes:
        lay = sc.layout
        for t in (800, 1500):
            for p in sc.frame(t).pax:
                if p.kind == "wait" and not any(abs(p.x - e) < lay.belt_w for e in lay.entrance_x.values()):
                    gap = min(math.hypot(max(abs(p.x - st.cx) - st.straight / 2, 0), max(abs(p.y - st.cy) - st.side / 2, 0)) - st.r
                              for st in lay.stadium.values())
                    assert gap < lay.ring[-1] + 2


def test_bags_are_orange_or_yellow_and_bigger_than_the_slats(scenes):
    from viz.render import FLIGHT
    from viz.sprites import Sprites

    for r, g, b in FLIGHT[:2]:
        assert r > 240 and g > b + 100
    assert scenes[0].layout.k == 1
    assert Sprites(1.0).suitcase(FLIGHT[0], False, 0.0, False, False).get_height() > 2 * 15      # the slats are 15 px apart


def test_steps_have_two_numbered_series():
    from viz.labels import labels

    fr = labels("fr")
    assert [fr[f"b{n}"] for n in range(1, 5)] == ["Avion", "Déchargement", "Transport", "Tapis"]
    assert [fr[f"p{n}"] for n in range(1, 5)] == ["Débarquement", "Contrôle passeports", "Attente au tapis", "Sortie"]
    assert fr["n_wait"] == "attente moyenne jusqu'ici"


def test_step_labels_never_overlap(scenes):
    pygame = pytest.importorskip("pygame")
    from viz.render import SIZE, Renderer

    pygame.init()
    pygame.display.set_mode(SIZE)
    for sc in scenes:
        rects = [r for _, r in Renderer(sc)._steps]
        assert all(r.collidelist(rects[:n]) < 0 for n, r in enumerate(rects)), rects


def test_captions_tell_the_story_for_three_seconds(scenes):
    from viz.hud import caption_at, key_moments

    sc = scenes[0]
    story = key_moments(sc, labels("fr"))
    t_peak, n = sc.peak_wait()
    assert [text for _, text in story] == ["L'avion est arrivé", "Les premiers bagages arrivent sur le tapis",
                                           f"Pic d'attente : {n} passagers au tapis", "Dernier bagage récupéré"]
    assert sc.frame(t_peak).counters["pax"]["waiting"] == n          # the number shown is the true maximum
    assert all(sc.frame(t).counters["pax"]["waiting"] <= n for t in range(0, int(sc.end_time), 20))
    assert caption_at(story, t_peak + 89, 30) == story[2][1]         # 3 s at x30 = 90 simulated s
    assert caption_at(story, t_peak + 91, 30) is None


def test_average_wait_of_the_bar_ends_at_the_kpi(scenes):
    from baggage.kpis import compute_kpis, flat_kpis

    sc = scenes[0]
    assert sc.mean_wait(sc.end_time + 1) == pytest.approx(flat_kpis(compute_kpis(sc.trace))["carousel_wait_mean"], abs=0.01)


def test_only_passengers_who_wait_are_blue_to_red(s4_app):
    from viz.render import PAX, PAX_DONE, WAIT_SCALE, wait_color

    assert wait_color(0) == WAIT_SCALE[0] and wait_color(1200) == wait_color(9999) == WAIT_SCALE[2]
    for p in s4_app.scene.frame(1500).pax:
        col = s4_app.renderer.pax_color(p)
        assert (col in (PAX, PAX_DONE)) == (p.kind != "wait")


def test_window_fits_the_screen():
    from viz.app import window_size
    from viz.controls import CANVAS

    for desktop in ((1512, 982), (1280, 720), (1920, 1080), (3440, 1440), (1080, 1920)):
        w, h = window_size(desktop, CANVAS)
        assert w <= 0.9 * desktop[0] and h <= 0.82 * desktop[1]      # room to grab the title bar and the edges
        assert w / h == pytest.approx(CANVAS[0] / CANVAS[1], rel=0.01)


def _mouse(app, *steps):
    """Send real mouse events; positions are given on the 1920 x 1190 canvas."""
    import pygame

    from viz.app import picture_area

    k, x, y = picture_area(app.window.get_size(), app.canvas.get_size())
    kinds = {"down": pygame.MOUSEBUTTONDOWN, "move": pygame.MOUSEMOTION, "up": pygame.MOUSEBUTTONUP}
    pygame.event.clear()
    for kind, pos in steps:
        extra = {"rel": (0, 0), "buttons": (1, 0, 0)} if kind == "move" else {"button": 1}
        pygame.event.post(pygame.event.Event(kinds[kind], pos=(round(pos[0] * k + x), round(pos[1] * k + y)), **extra))
    app.run(max_frames=1)
    app.intro_left = 0.0


@pytest.fixture
def window():
    """The simulation window as `baggage viz` opens it, paused."""
    from viz.app import App

    os.environ["SDL_VIDEODRIVER"] = "dummy"
    app = App(headless=True)
    app.paused = True
    app.run(max_frames=1)
    return app


@pytest.mark.parametrize("size", [(1209, 749), (900, 506), (1100, 800), (1600, 500)])
@pytest.mark.parametrize("panel", [False, True])
def test_clicking_a_passenger_selects_them(window, size, panel):
    """Whatever the size of the window, with the panel open or closed."""
    import pygame

    app = window
    app.window = pygame.display.set_mode(size)
    app.controls.open = panel
    app.seek(850)
    app.run(max_frames=1)
    target = next(p for p in app.last_frame.pax if p.kind == "wait")
    r = app.controls.picture
    _mouse(app, ("down", (r.x + target.x * r.w / 1920, r.y + target.y * r.h / 1080)), ("up", (0, 0)))
    assert app.selected == target.index


def test_the_bar_plays_seeks_and_changes_speed(window):
    app = window
    _mouse(app, ("down", (100, 1135)), ("up", (100, 1135)))
    assert not app.paused
    app.paused = True
    _mouse(app, ("down", (404, 1135)), ("move", (654, 1135)), ("up", (654, 1135)))     # drag to the middle of the timeline
    assert app.t == pytest.approx(app.view.end_time / 2, rel=0.01)
    speed = app.speed
    _mouse(app, ("down", (1200, 1135)), ("up", (1200, 1135)))
    assert app.speed > speed
    _mouse(app, ("down", (1045, 1135)), ("up", (1045, 1135)))
    assert app.speed == speed


def test_choosing_a_scenario_with_the_mouse(window):
    app = window
    app.seek(700)
    _mouse(app, ("down", (1800, 1135)), ("up", (1800, 1135)))          # Réglages
    assert app.controls.open
    _mouse(app, ("down", (1600, 86)), ("up", (1600, 86)))              # the list
    _mouse(app, ("down", (1600, 122 + 6 + 62 * 5 + 20)), ("up", (0, 0)))
    assert app.experiment.name == "s5_two_flights_two_belts"
    assert len(app.scene.flights) == 2 and len(app.scene.layout.stadium) == 2
    assert app.t == 700 and not app.controls.listing                   # same moment of the run


def _row(app, path):
    """Height of a setting in the panel."""
    rows = app.experiment.settings
    gap = min(62, 800 // len(rows))
    return 162 + gap * [s.path for s in rows].index(path) + gap // 2


def test_changing_a_setting_runs_the_engine_again(window):
    app = window
    app.controls.open = True
    app.run(max_frames=1)
    y = _row(app, "ramp.agents")
    _mouse(app, ("down", (1764, y)), ("up", (1764, y)))                # +
    assert app.experiment.config.ramp.agents == 4 and app.experiment.modified
    # exactly what `baggage run` gives for the same configuration
    from baggage.experiment import with_param

    expected = simulate(with_param(load_config(BASELINE), "ramp.agents", 4))
    assert app.trace.events.equals(expected.events)
    assert app.results["carousel_wait_mean"] < app.results_ref["carousel_wait_mean"]


def test_a_slider_runs_once_when_released(window, monkeypatch):
    app = window
    app.controls.open = True
    app.run(max_frames=1)
    runs = []
    run = app.experiment.run
    monkeypatch.setattr(app.experiment, "run", lambda: runs.append(1) or run())
    y = _row(app, "passport.booths")
    _mouse(app, ("down", (1650, y)), *[("move", (x, y)) for x in range(1655, 1760, 10)])
    assert not runs and app.controls._pending
    _mouse(app, ("up", (1760, y)))
    assert len(runs) == 1 and app.experiment.config.passport.booths == 12
    app.reset()
    assert app.experiment.config.passport.booths == 6 and not app.experiment.modified


def test_compare_with_the_baseline(window):
    app = window
    app.choose("s6_fast_passport")
    app.toggle_compare()
    app.draw(None)
    a, b = app.view.scenes
    assert a.trace.meta["scenario"] == "baseline" and b.trace.meta["scenario"] == "s6_fast_passport"
    assert a.trace.meta["seed"] == b.trace.meta["seed"]                # paired: same random draw
    app.toggle_compare()
    app.draw(None)


def test_every_setting_works_at_both_ends(window):
    """No value of the panel may break the engine or the drawing, even with two flights."""
    app = window
    app.controls.open = True
    for name in ("s4_two_flights_same_belt", "s5_two_flights_two_belts"):
        for end in ("lo", "hi"):
            app.choose(name)
            for s in app.experiment.settings:
                app.change(s, getattr(s, end))
            app.seek(1200)
            for _ in range(2):
                app.draw(None)
                app.show()
                app.toggle_compare()
    app.choose("s7_slow_passport")
    by = {s.path: s for s in app.experiment.settings}
    app.change(by["passport.booths"], 1)
    app.change(by["passport.service"], 120)
    assert not app.completed                                           # 3 h are not enough: said in the panel
    app.show()


def test_opening_a_saved_trace_shows_its_settings(tmp_path):
    from baggage.experiment import with_param

    cfg = with_param(load_config(BASELINE), "carts.count", 5)
    app = _app(simulate(cfg, seed=9).save(tmp_path / "t.parquet"))
    assert app.experiment.config.carts.count == 5 and app.experiment.config.seed == 9
    assert app.experiment.modified and app.experiment.run().events.equals(app.trace.events)
