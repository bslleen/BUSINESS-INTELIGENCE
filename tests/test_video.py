"""Phase 7: split screen and video export (headless)."""

import os
import re
import subprocess
from pathlib import Path

import pytest

from baggage.comparison import run_compare
from baggage.config import load_config
from baggage.kpis import compute_kpis, flat_kpis
from baggage.model import simulate

pytest.importorskip("pygame")
imageio_ffmpeg = pytest.importorskip("imageio_ffmpeg")
os.environ["SDL_VIDEODRIVER"] = "dummy"

import pygame  # noqa: E402

from viz import cards  # noqa: E402
from viz.app import CompareApp, main as viz_main  # noqa: E402
from viz.interpolate import Scene  # noqa: E402
from viz.projector import MIN_TEXT, SIZE, BigFonts, number  # noqa: E402
from viz.video import export  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "configs" / "baseline.yaml"
S6 = ROOT / "configs" / "scenarios" / "s6_fast_passport.yaml"


@pytest.fixture(scope="module")
def traces(tmp_path_factory):
    d = tmp_path_factory.mktemp("traces")
    return [simulate(load_config(c), seed=1).save(d / f"{c.stem}.parquet") for c in (BASELINE, S6)]


@pytest.fixture(scope="module")
def app(traces):
    return CompareApp(*traces, headless=True)


def test_text_under_24_px_is_refused():
    pygame.init()
    with pytest.raises(ValueError, match="24"):
        BigFonts().get(MIN_TEXT - 1)


@pytest.mark.parametrize("config", [BASELINE, S6])
def test_live_wait_ends_at_the_kpi(config):
    trace = simulate(load_config(config), seed=1)
    scene = Scene(trace)
    values = [scene.wait_per_passenger(t) for t in range(0, int(scene.end_time), 60)]
    assert values[0] == 0 and values == sorted(values)                # accumulated: never goes down
    assert scene.wait_per_passenger(scene.end_time + 1) == pytest.approx(
        flat_kpis(compute_kpis(trace))["carousel_wait_mean"], abs=0.01)


def test_both_halves_share_one_clock_and_kpis_match_the_frames(app):
    for t in (700.0, 1100.0):
        live = app.view.live(t)
        for k, scene in enumerate(app.view.scenes):
            c = scene.frame(t).counters
            assert live["crowd"][k] == c["pax"]["waiting"]
            assert live["belt"][k] == c["bags"]["on_belt"]
    assert app.view.end_time == max(s.end_time for s in app.view.scenes)


def test_compare_keys(app):
    app.seek(0)
    assert app.key(pygame.K_RIGHT) and app.t == 30
    assert app.key(pygame.K_SPACE) and app.paused
    app.key(pygame.K_SPACE)
    assert not app.key(pygame.K_ESCAPE)
    app.run(max_frames=3)


def test_compare_screenshot_and_options(traces, tmp_path):
    a, b = map(str, traces)
    assert viz_main(["--compare", a, b, "--screenshot", "900", "--out", str(tmp_path / "c")]) == 0
    assert pygame.image.load(tmp_path / "c_t00900.png").get_size() == SIZE
    with pytest.raises(SystemExit):
        viz_main(["--compare", a, b, "--heatmap"])


def test_the_map_is_explained_at_the_start_of_the_replay(app):
    plain, explained = pygame.Surface(SIZE), pygame.Surface(SIZE)
    app.view.draw(plain, 60, 30)
    app.view.draw(explained, 60, 30, intro_alpha=1.0)
    assert pygame.image.tobytes(plain, "RGB") != pygame.image.tobytes(explained, "RGB")


def test_question_mark_is_never_alone_on_a_line():
    pygame.init()
    for story in cards.STORIES.values():
        for text in (story.title, story.question, story.scenario, story.answer):
            for width in (500, 900, 1600):
                assert all(len(line) > 2 for line in cards.wrap(BigFonts(), cards.french(text), 58, width, True))


def test_french_numbers():
    assert number(-1.884, "fr", 2, sign=True) == "−1,88"
    assert number(0.41, "fr", 2, sign=True) == "+0,41"
    assert number(-0.01, "fr", 1) == "0,0"


def test_end_card_refuses_numbers_missing_from_findings():
    row = cards.Row("x", "carousel_wait_mean", "b", "a")
    text = "- wait: **-1.88 min** (95 % CI -2.04 min to -1.72 min)"
    cards.check_against_findings([(row, (-1.881, -2.041, -1.719))], text)
    with pytest.raises(ValueError, match="baggage findings"):
        cards.check_against_findings([(row, (-1.50, -2.04, -1.72))], text)


def test_second_carousel_rule_comes_from_findings():
    story = cards.STORIES[(cards.S4, cards.S5)]
    assert "à 6 min" in cards.answer_text(story, "when the two flights land 6 min apart or less.")
    with pytest.raises(ValueError):
        cards.answer_text(story, "no rule")


def test_unknown_pair_has_a_generic_story():
    assert cards.story_for([{"scenario": "baseline"}, {"scenario": "s1_more_agents"}]).rows[0].versus == "baseline"


def test_export_is_a_1080p_30fps_mp4_of_the_requested_length(traces, tmp_path, monkeypatch):
    run_compare([S6], reps=3, jobs=1, out_dir=tmp_path, fig_dir=None, baseline=BASELINE, log=lambda *_: None)
    (tmp_path / "findings.md").write_text("")
    monkeypatch.setattr("viz.cards.check_against_findings", lambda *_: None)     # 3 replications: other numbers
    out = tmp_path / "v.mp4"
    info = export(traces, out, duration=20, compare_dir=tmp_path, log=lambda *_: None)
    assert info["length_s"] == pytest.approx(20, abs=0.1)
    probe = subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-i", str(out)], capture_output=True, text=True).stderr
    assert "h264" in probe and "1920x1080" in probe and re.search(r"\b30 fps", probe) and "00:00:20.0" in probe


def test_representative_run_and_its_note(tmp_path):
    import pandas as pd

    from baggage.experiment import representative_seed
    from baggage.findings import load_compare

    waits = {"baseline": [3.0, 3.0, 3.0], cards.S6: [3.1, 3.5, 3.6]}              # differences 0.1, 0.5, 0.6: mean 0.4
    pd.DataFrame([{"scenario": k, "seed": i + 1, "carousel_wait_mean": w, "passport_wait_mean": 1.0}
                  for k, v in waits.items() for i, w in enumerate(v)]).to_csv(tmp_path / "replications.csv", index=False)
    runs = load_compare(tmp_path)
    r = representative_seed(runs[cards.S6], runs["baseline"])
    assert r["seed"] == 2 and r["diff"] == pytest.approx(0.5) and r["mean_diff"] == pytest.approx(0.4)
    story = cards.STORIES[("baseline", cards.S6)]
    assert "run n° 2, représentatif de la moyenne des 3 runs" in cards.run_note(story, tmp_path, 2)
    assert "diffèrent" in cards.run_note(story, tmp_path, 1)
