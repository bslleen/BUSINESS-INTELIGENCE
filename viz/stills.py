"""Replay images of the report and the README: screenshots and the animated GIF.

    baggage stills        # needs the seed-1 traces of `baggage run` (baseline, s4, s5, s6)
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

BASE, S4 = "baseline_seed1", "s4_two_flights_same_belt_seed1"
S5, S6 = "s5_two_flights_two_belts_seed1", "s6_fast_passport_seed1"

# figure name -> (trace, simulated time in s, extra state of the app)
SHOTS = {
    "viz_intro": (BASE, 60, {"intro": True}),
    "viz_bags_arriving": (BASE, 640, {}),
    "viz_peak_crowd": (BASE, 850, {}),
    "viz_end": (BASE, 1815, {}),
    "viz_polish_baseline_peak": (BASE, 850, {"heatmap": True}),
    "viz_polish_clicked": (BASE, 1100, {"select": "P0024"}),
    "viz_polish_s4": (S4, 1500, {}),
}

GIF_SIZE, GIF_FPS, GIF_S, GIF_INTRO_S = (880, 495), 12, 16.0, 3.0


def screenshots(traces: Path, out: Path) -> list[Path]:
    from .app import App, CompareApp

    files = []
    for name, (trace, t, state) in SHOTS.items():
        app = App(traces / f"{trace}.parquet", headless=True)
        app.heatmap = state.get("heatmap", False)
        app.charts, app.help = state.get("charts", False), state.get("intro", False)
        if "select" in state:
            app.selected = app.scene.p_idx[state["select"]]
        app.seek(t)
        app.draw(None)
        files.append(app.screenshot(out / f"{name}.png"))
    for name, a, b, t in (("viz_compare_s0_s6", BASE, S6, 850), ("viz_compare_s4_s5", S4, S5, 1500)):
        compare = CompareApp(traces / f"{a}.parquet", traces / f"{b}.parquet", headless=True)
        compare.view.moments = ((), ())                # on paper, the titles of A and B must stay visible
        compare.seek(t)
        compare.draw()
        files.append(compare.screenshot(out / f"{name}.png"))
    files.append(big_still(traces / f"{BASE}.parquet", 850, out / "viz_baseline_big.png"))
    return files


def big_still(trace: Path, t: float, out: Path) -> Path:
    """One 1080p frame with the large text of the videos, readable once printed."""
    import pygame

    from baggage.trace import Trace

    from .projector import SIZE
    from .video import make_view

    frame = pygame.Surface(SIZE)
    make_view([Trace.load(trace)]).draw(frame, t, 30, dt=None)
    pygame.image.save(frame, str(out))
    return out


def gif(trace: Path, out: Path) -> Path:
    """The whole baseline run in GIF_S seconds, with one palette computed over all frames."""
    import imageio_ffmpeg
    import pygame

    from baggage.trace import Trace

    from .projector import SIZE
    from .video import make_view

    view = make_view([Trace.load(trace)])
    frame = pygame.Surface(SIZE)
    n = round(GIF_S * GIF_FPS)
    step = view.end_time / n
    palette = "split[a][b];[a]palettegen=max_colors=160:stats_mode=full[p];[b][p]paletteuse=dither=none:diff_mode=rectangle"
    writer = imageio_ffmpeg.write_frames(str(out), GIF_SIZE, fps=GIF_FPS, codec="gif", pix_fmt_in="rgb24",
                                         pix_fmt_out="pal8", macro_block_size=1, quality=None,
                                         output_params=["-filter_complex", palette, "-loop", "0"])
    writer.send(None)
    try:
        for k in range(n):
            view.draw(frame, (k + 1) * step, step * GIF_FPS, dt=step, intro_alpha=float(k < GIF_INTRO_S * GIF_FPS))
            writer.send(pygame.image.tobytes(pygame.transform.smoothscale(frame, GIF_SIZE), "RGB"))
    finally:
        writer.close()
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="baggage stills", description="Replay screenshots and the README GIF.")
    ap.add_argument("--traces", default="outputs", help="folder of the seed-1 traces (default outputs)")
    ap.add_argument("--out", default="report/figures", help="output folder (default report/figures)")
    args = ap.parse_args(argv)
    os.environ["SDL_VIDEODRIVER"] = "dummy"
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    traces, out = Path(args.traces), Path(args.out)
    missing = [t for t in (BASE, S4, S5, S6) if not (traces / f"{t}.parquet").is_file()]
    if missing:
        print(f"error: missing in {traces}/: {', '.join(missing)}; run `baggage run` first", file=sys.stderr)
        return 1
    files = [*screenshots(traces, out), gif(traces / f"{BASE}.parquet", out / "demo_baseline.gif")]
    print("files:\n  " + "\n  ".join(f"{f}  ({f.stat().st_size / 1e6:.1f} MB)" for f in files))
    return 0
