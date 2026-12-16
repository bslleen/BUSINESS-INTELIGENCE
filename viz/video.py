"""Headless MP4 export (1920 x 1080, 30 fps): title card, replay, end card.

    baggage video --trace T.parquet --out outputs/videos/demo_baseline.mp4
    baggage video --compare A.parquet B.parquet --out outputs/videos/compare.mp4

The speed is chosen so that the whole video lasts --duration seconds, unless
--speed is given. Frames are drawn at exact simulated times, whatever the
drawing speed, then piped to the ffmpeg binary shipped with imageio-ffmpeg.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

FPS = 30
TITLE_S, END_S, FADE_S = 6.0, 12.0, 0.5
TAIL_S = 82.0                  # simulated time after the last exit (the last passenger walks out: 79 s)


def make_view(traces):
    """SingleView or CompareView with the French names of the scenarios as headers."""
    from .cards import headers
    from .interpolate import Scene
    from .layout import HALVES
    from .projector import CompareView, SingleView

    names = headers([t.meta for t in traces])
    scenes = [Scene(traces[0])] if len(traces) == 1 else [Scene(t, rect) for t, rect in zip(traces, HALVES)]
    return SingleView(scenes[0], names[0]) if len(scenes) == 1 else CompareView(*scenes, *names)


def export(trace_paths: list[Path], out: Path, duration: float = 80, speed: float | None = None,
           compare_dir: Path = Path("outputs/compare"), findings_path: Path | None = None, log=print) -> dict:
    """Render the video; returns its length, speed and the times of its main moments (s in the video)."""
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    import imageio_ffmpeg
    import pygame

    from baggage.trace import Trace

    from .cards import card_values, check_against_findings, end_card, run_note, story_for, title_card
    from .hud import INTRO_S
    from .projector import SIZE

    pygame.init()
    pygame.display.set_mode((16, 16))                 # some pygame calls need a display mode
    traces = [Trace.load(p) for p in trace_paths]
    story = story_for([t.meta for t in traces])
    findings = (findings_path or compare_dir / "findings.md").read_text(encoding="utf-8")
    values = card_values(story, compare_dir)
    check_against_findings(values, findings)
    reps = sum(1 for line in (compare_dir / "replications.csv").open() if line.startswith(f"{story.rows[0].scenario},"))

    seeds = {t.meta["seed"] for t in traces}
    if len(seeds) > 1:
        raise ValueError("the two traces use different seeds; a paired comparison needs the same one")
    note = run_note(story, compare_dir, seeds.pop())

    view = make_view(traces)
    sim_s = view.end_time + TAIL_S
    if speed is None:
        if duration <= TITLE_S + END_S + 1:
            raise ValueError(f"--duration must be more than {TITLE_S + END_S + 1:.0f} s (cards included)")
        speed = sim_s / (duration - TITLE_S - END_S)
    n_sim = round(sim_s / speed * FPS)
    n_title, n_end, n_fade = round(TITLE_S * FPS), round(END_S * FPS), round(FADE_S * FPS)

    frame = pygame.Surface(SIZE)

    def sim_frame(k):
        seen = k / FPS                                # the map is explained during the first 5 s of the replay
        view.draw(frame, min(k * speed / FPS, sim_s), speed, dt=speed / FPS,
                  intro_alpha=min(max((INTRO_S - seen) / FADE_S, 0.0), 1.0))
        return frame

    def blend(a, b, u):
        mixed, top = a.copy(), b.copy()
        top.set_alpha(int(255 * u))
        mixed.blit(top, (0, 0))
        return mixed

    title = title_card(story)
    end = end_card(story, values, findings, note, reps)
    first = sim_frame(0).copy()

    def frames():
        for k in range(n_title):
            left = n_title - k
            yield title if left > n_fade else blend(title, first, 1 - left / n_fade)
        for k in range(n_sim):
            yield sim_frame(k)
        last = frame.copy()
        for k in range(n_end):
            yield end if k >= n_fade else blend(last, end, k / n_fade)

    out.parent.mkdir(parents=True, exist_ok=True)
    total = n_title + n_sim + n_end
    writer = imageio_ffmpeg.write_frames(
        str(out), SIZE, fps=FPS, codec="libx264", pix_fmt_in="rgb24", pix_fmt_out="yuv420p", macro_block_size=1,
        quality=None, output_params=["-crf", "18", "-preset", "medium", "-movflags", "+faststart"])
    writer.send(None)
    try:
        for k, surf in enumerate(frames()):
            writer.send(pygame.image.tobytes(surf, "RGB"))
            if k % (FPS * 20) == 0:
                log(f"  {k}/{total} frames")
    finally:
        writer.close()

    peak = max((s.peak_wait() for s in view.scenes), key=lambda p: p[1])[0]
    return {"length_s": total / FPS, "speed": speed, "bytes": out.stat().st_size,
            "moments": {"title": TITLE_S / 2, "intro": TITLE_S + 2.5, "peak": TITLE_S + peak / speed,
                        "end": TITLE_S + n_sim / FPS - 0.2, "end_card": total / FPS - 2}}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="baggage video", description="Export a replay to MP4 (1080p, 30 fps).")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--trace", help="one trace file written by `baggage run`")
    src.add_argument("--compare", nargs=2, metavar=("A", "B"), help="two traces, side by side on one clock")
    ap.add_argument("--out", required=True, help="output .mp4")
    ap.add_argument("--duration", type=float, default=80, help="length of the whole video in s (default 80)")
    ap.add_argument("--speed", type=float, help="simulated s per video s (overrides --duration)")
    ap.add_argument("--compare-dir", default="outputs/compare", help="results of `baggage compare` + `findings`")
    args = ap.parse_args(argv)
    if args.speed is not None and args.speed <= 0:
        ap.error("--speed must be positive")
    paths = [Path(p) for p in (args.compare or [args.trace])]
    try:
        r = export(paths, Path(args.out), args.duration, args.speed, Path(args.compare_dir))
    except (OSError, ValueError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"{args.out}: {r['length_s']:.1f} s, {r['bytes'] / 1e6:.1f} MB, speed x{r['speed']:.1f}")
    print("moments (s): " + ", ".join(f"{k} {v:.1f}" for k, v in r["moments"].items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
