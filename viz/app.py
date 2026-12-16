"""Replay window: `baggage viz --trace outputs/baseline_seed1.parquet`.

Controls (PLAN.md §6.5):
    Space  pause / play          ← / →  seek −/+ 30 s of simulated time
    ↑ / ↓  faster / slower       G      debug overlay (real FPS, grid)
    S      screenshot to outputs/ R      restart
    1-4    highlight one flight (same key again: all flights)
    C      show / hide the curves of the last 30 minutes
    H      show / hide the crowd density around the belts
    I      show / hide the explanation of the map (shown for the first 5 s)
    click  a passenger: highlight them and their bags, show their timeline

Split screen: `baggage viz --compare A.parquet B.parquet` (Space, arrows, S, R, Esc).

Headless modes (no window, SDL dummy driver):
    --screenshot T [T ...]  render the given simulated times (s) to PNG and exit
    --benchmark N           draw N frames as fast as possible and print the frame rate
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

SPEEDS = [1, 5, 10, 30, 60, 120]
SEEK_S = 30.0


def _init_pygame(headless: bool):
    if headless:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    import pygame

    pygame.init()
    return pygame


class App:
    def __init__(self, trace_path: Path, headless: bool = False, speed: float = 30):
        self.pg = _init_pygame(headless)
        from baggage.trace import Trace

        from .projector import SIZE
        from .video import make_view

        self.trace_path = Path(trace_path)
        flags = 0 if headless else self.pg.SCALED | self.pg.RESIZABLE
        self.screen = self.pg.display.set_mode(SIZE, flags, vsync=0 if headless else 1)
        self.view = make_view([Trace.load(self.trace_path)])
        self.scene, self.renderer, self.hud = self.view.scene, self.view.renderer, self.view.hud
        self.pg.display.set_caption(f"{self.view.L['title']} · {self.trace_path.name}")
        self.t = 0.0
        self.speed = speed
        self.paused = False
        self.debug = False
        self.clock = self.pg.time.Clock()
        self.frame_ms = 0.0
        self.flight_hl: int | None = None
        self.selected: int | None = None
        self.heatmap = self.charts = self.help = False      # nothing more than the airport by default
        self.intro_left = 0.0                               # real seconds of introduction left
        self.last_frame = None

    def draw(self, dt: float | None):
        t0 = time.perf_counter()
        r, v = self.renderer, self.view
        r.flight_hl, r.selected, r.heatmap, v.charts = self.flight_hl, self.selected, self.heatmap, self.charts
        fr = v.draw(self.screen, self.t, self.speed, self.paused, dt, 1.0 if self.help else min(self.intro_left / 0.6, 1.0))
        if self.help or self.intro_left > 0:
            from .render import tag

            tag(self.screen, v.fonts, v.L["keys"], (12, self.screen.get_height() - 12), 24,
                anchor="bottomleft", bold=False)
        self.last_frame = fr
        if self.debug:
            self.hud.draw_debug(self.screen, fr, self.clock.get_fps(), self.frame_ms)
        self.frame_ms = (time.perf_counter() - t0) * 1000
        return fr

    def click(self, pos) -> int | None:
        """Select the passenger nearest to the click (within 24 px), or clear the selection."""
        fr = self.last_frame
        best, best_d = None, 24.0
        for p in (fr.pax if fr else []):
            d = ((p.x - pos[0]) ** 2 + (p.y - pos[1]) ** 2) ** 0.5
            if d < best_d:
                best, best_d = p.index, d
        self.selected = best
        return best

    def toggle_flight(self, k: int):
        if k < len(self.scene.flights):
            self.flight_hl = None if self.flight_hl == k else k

    def seek(self, t: float):
        self.t = min(max(t, 0.0), self.scene.end_time + 60)
        self.scene.reset_smoothing()

    def screenshot(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.pg.image.save(self.screen, str(path))
        return path

    def run(self, max_frames: int | None = None):
        """The interactive loop, capped at 60 FPS. ``max_frames`` stops it (used for headless checks)."""
        from .hud import INTRO_S

        pg = self.pg
        running = True
        frames = 0
        self.intro_left = INTRO_S
        while running and (max_frames is None or frames < max_frames):
            frames += 1
            dt_real = self.clock.tick_busy_loop(60) / 1000.0   # precise pacing (tick() sleeps too long on macOS)
            self.intro_left = max(self.intro_left - dt_real, 0.0)
            for e in pg.event.get():
                if e.type == pg.QUIT or (e.type == pg.KEYDOWN and e.key == pg.K_ESCAPE):
                    running = False
                elif e.type == pg.KEYDOWN:
                    if e.key == pg.K_SPACE:
                        self.paused = not self.paused
                    elif e.key == pg.K_RIGHT:
                        self.seek(self.t + SEEK_S)
                    elif e.key == pg.K_LEFT:
                        self.seek(self.t - SEEK_S)
                    elif e.key == pg.K_UP:
                        self.speed = next((s for s in SPEEDS if s > self.speed), SPEEDS[-1])
                    elif e.key == pg.K_DOWN:
                        self.speed = next((s for s in reversed(SPEEDS) if s < self.speed), SPEEDS[0])
                    elif e.key == pg.K_g:
                        self.debug = not self.debug
                    elif e.key == pg.K_r:
                        self.seek(0.0)
                    elif e.key in (pg.K_1, pg.K_2, pg.K_3, pg.K_4):
                        self.toggle_flight(e.key - pg.K_1)
                    elif e.key == pg.K_h:
                        self.heatmap = not self.heatmap
                    elif e.key == pg.K_c:
                        self.charts = not self.charts
                    elif e.key == pg.K_i:
                        self.help, self.intro_left = not (self.help or self.intro_left > 0), 0.0
                    elif e.key == pg.K_s:
                        name = f"{self.trace_path.stem}_t{int(self.t):05d}.png"
                        print("screenshot:", self.screenshot(Path("outputs") / name))
                elif e.type == pg.MOUSEBUTTONDOWN and e.button == 1:
                    self.click(e.pos)
            if not self.paused:
                self.t = min(self.t + dt_real * self.speed, self.scene.end_time + 60)
            self.draw(None if self.paused else dt_real * self.speed)
            pg.display.flip()
        if max_frames is None:
            pg.quit()

    def benchmark(self, n_frames: int, speed: float = 30) -> dict:
        """Draw n_frames covering the busiest part of the run; report the achievable frame rate."""
        times = []
        span = self.scene.end_time
        for k in range(n_frames):
            self.t = span * (0.15 + 0.7 * k / max(n_frames - 1, 1))
            t0 = time.perf_counter()
            self.draw(1 / 60 * speed)
            self.pg.display.flip()
            times.append(time.perf_counter() - t0)
        times.sort()
        mean = sum(times) / len(times)
        p95 = times[int(0.95 * (len(times) - 1))]
        return {"frames": n_frames, "mean_ms": mean * 1000, "p95_ms": p95 * 1000, "max_ms": times[-1] * 1000,
                "fps_mean": 1 / mean, "fps_p95": 1 / p95}


class CompareApp:
    """Two traces on one shared clock. The 1920 x 1080 picture is scaled to the window."""

    def __init__(self, path_a: Path, path_b: Path, headless: bool = False, speed: float = 30):
        self.pg = _init_pygame(headless)
        from baggage.trace import Trace

        from .projector import SIZE
        from .video import make_view

        flags = 0 if headless else self.pg.RESIZABLE
        self.window = self.pg.display.set_mode((1440, 810), flags, vsync=0 if headless else 1)
        self.pg.display.set_caption(f"{Path(path_a).stem} / {Path(path_b).stem}")
        self.view = make_view([Trace.load(path_a), Trace.load(path_b)])
        self.canvas = self.pg.Surface(SIZE)
        self.stem = f"{Path(path_a).stem}_vs_{Path(path_b).stem}"
        self.t, self.speed, self.paused = 0.0, speed, False

    def seek(self, t: float):
        self.t = min(max(t, 0.0), self.view.end_time + 60)
        for scene in self.view.scenes:
            scene.reset_smoothing()

    def draw(self, dt: float | None = None):
        self.view.draw(self.canvas, self.t, self.speed, self.paused, dt)

    def screenshot(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.pg.image.save(self.canvas, str(path))
        return path

    def key(self, key) -> bool:
        """Handle one key; False means quit."""
        pg = self.pg
        if key == pg.K_ESCAPE:
            return False
        if key == pg.K_SPACE:
            self.paused = not self.paused
        elif key in (pg.K_RIGHT, pg.K_LEFT):
            self.seek(self.t + (SEEK_S if key == pg.K_RIGHT else -SEEK_S))
        elif key == pg.K_UP:
            self.speed = next((s for s in SPEEDS if s > self.speed), SPEEDS[-1])
        elif key == pg.K_DOWN:
            self.speed = next((s for s in reversed(SPEEDS) if s < self.speed), SPEEDS[0])
        elif key == pg.K_r:
            self.seek(0.0)
        elif key == pg.K_s:
            print("screenshot:", self.screenshot(Path("outputs") / f"{self.stem}_t{int(self.t):05d}.png"))
        return True

    def run(self, max_frames: int | None = None) -> float:
        """The interactive loop, capped at 60 FPS; returns the last measured frame rate."""
        pg, clock, running, frames = self.pg, self.pg.time.Clock(), True, 0
        while running and (max_frames is None or frames < max_frames):
            frames += 1
            dt = clock.tick_busy_loop(60) / 1000.0 * self.speed
            for e in pg.event.get():
                if e.type == pg.QUIT or (e.type == pg.KEYDOWN and not self.key(e.key)):
                    running = False
            if not self.paused:
                self.t = min(self.t + dt, self.view.end_time + 60)
            self.draw(None if self.paused else dt)
            ww, wh = self.window.get_size()
            k = min(ww / self.canvas.get_width(), wh / self.canvas.get_height())
            img = pg.transform.smoothscale(self.canvas, (max(int(self.canvas.get_width() * k), 1),
                                                         max(int(self.canvas.get_height() * k), 1)))
            self.window.fill((0, 0, 0))
            self.window.blit(img, ((ww - img.get_width()) // 2, (wh - img.get_height()) // 2))
            pg.display.flip()
        return clock.get_fps()


def _main_compare(args) -> int:
    app = CompareApp(*map(Path, args.compare), headless=bool(args.screenshot or args.run_frames), speed=args.speed)
    app.seek(args.start)
    if args.screenshot:
        for t in args.screenshot:
            app.seek(t)
            app.draw()
            print("screenshot:", app.screenshot(Path(f"{args.out}_t{int(t):05d}.png")))
        return 0
    fps = app.run(max_frames=args.run_frames)
    if args.run_frames:
        print(f"real loop: {fps:.1f} FPS over {args.run_frames} frames (cap 60)")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="baggage viz", description="Animated replay of a trace (pygame).")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--trace", help="trace file (.parquet or .json) written by `baggage run`")
    src.add_argument("--compare", nargs=2, metavar=("A", "B"), help="two traces, split screen on one shared clock")
    ap.add_argument("--speed", type=float, default=30, help="initial speed (simulated s per real s)")
    ap.add_argument("--screenshot", type=float, nargs="+", metavar="T", help="render these times (s) and exit")
    ap.add_argument("--out", default="outputs/viz", help="screenshot file prefix (default outputs/viz)")
    ap.add_argument("--benchmark", type=int, metavar="N", help="draw N frames headless and print the frame rate")
    ap.add_argument("--debug", action="store_true", help="start with the debug overlay on")
    ap.add_argument("--start", type=float, default=0.0, help="start at this simulated time (s)")
    ap.add_argument("--run-frames", type=int, metavar="N", help=argparse.SUPPRESS)  # headless loop test
    ap.add_argument("--select", metavar="PAX_ID", help="start with this passenger selected (e.g. P0042)")
    ap.add_argument("--flight", type=int, metavar="N", help="start with flight N (1-4) highlighted")
    ap.add_argument("--heatmap", action="store_true", help="start with the crowd heatmap on")
    ap.add_argument("--charts", action="store_true", help="start with the curves on")
    ap.add_argument("--intro", action="store_true", help="keep the explanation of the map on (key I)")
    args = ap.parse_args(argv)

    if args.compare:
        unsupported = [o for o, v in (("--benchmark", args.benchmark), ("--select", args.select), ("--debug", args.debug),
                                      ("--flight", args.flight), ("--heatmap", args.heatmap),
                                      ("--charts", args.charts), ("--intro", args.intro)) if v]
        if unsupported:
            ap.error(f"{', '.join(unsupported)}: not available with --compare")
        return _main_compare(args)

    headless = bool(args.screenshot or args.benchmark or args.run_frames)
    app = App(Path(args.trace), headless=headless, speed=args.speed)
    app.debug = args.debug
    app.heatmap, app.charts, app.help = args.heatmap, args.charts, args.intro
    if args.flight:
        app.toggle_flight(args.flight - 1)
    if args.select:
        if args.select not in app.scene.p_idx:
            ap.error(f"unknown passenger {args.select}")
        app.selected = app.scene.p_idx[args.select]
    app.seek(args.start)
    if args.run_frames:
        app.run(max_frames=args.run_frames)
        print(f"real loop: {app.clock.get_fps():.1f} FPS over {args.run_frames} frames (cap 60)")
        print("screenshot:", app.screenshot(Path(f"{args.out}_loop.png")))
        return 0
    if args.benchmark:
        r = app.benchmark(args.benchmark)
        print(f"{r['frames']} frames: mean {r['mean_ms']:.2f} ms ({r['fps_mean']:.0f} FPS possible), "
              f"p95 {r['p95_ms']:.2f} ms ({r['fps_p95']:.0f} FPS), max {r['max_ms']:.2f} ms")
        return 0
    if args.screenshot:
        for t in args.screenshot:
            app.seek(t)
            app.draw(None)
            print("screenshot:", app.screenshot(Path(f"{args.out}_t{int(t):05d}.png")))
        return 0
    app.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
