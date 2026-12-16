"""Simulation window: `baggage viz` (or `baggage viz --trace outputs/baseline_seed1.parquet`).

Everything can be done with the mouse (viz/controls.py): play, timeline, speed, scenario,
settings. A change runs the engine again and the window goes on at the same time of the run.

Keys (PLAN.md §6.5):
    Tab    open / close the settings           V      compare with the baseline, side by side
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
import warnings
from pathlib import Path

SPEEDS = [1, 5, 10, 30, 60, 120]
SEEK_S = 30.0
TAIL_S = 82.0                  # after the last exit, time to see the last passenger walk out


def _init_pygame(headless: bool):
    if headless:
        os.environ["SDL_VIDEODRIVER"] = "dummy"
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    import pygame

    pygame.init()
    return pygame


def window_size(desktop: tuple[int, int], picture: tuple[int, int] = (1920, 1080)) -> tuple[int, int]:
    """Largest window that leaves room for the menu bar, the title bar and the Dock."""
    k = min(desktop[0] * 0.9 / picture[0], desktop[1] * 0.82 / picture[1], 1.0)
    return int(picture[0] * k), int(picture[1] * k)


def picture_area(window: tuple[int, int], picture: tuple[int, int]) -> tuple[float, int, int]:
    """Scale and top-left corner of the picture, centred in the window."""
    k = min(window[0] / picture[0], window[1] / picture[1])
    return k, int(window[0] - picture[0] * k) // 2, int(window[1] - picture[1] * k) // 2


def to_picture(pos, window: tuple[int, int], picture: tuple[int, int]) -> tuple[float, float]:
    """Point of the picture under a point of the window (mouse)."""
    k, x, y = picture_area(window, picture)
    return (pos[0] - x) / k, (pos[1] - y) / k


def _open_window(pg, headless: bool, picture: tuple[int, int] = (1920, 1080)):
    """A window that fits the screen, can be moved and resized, and has the keyboard."""
    if headless:
        return pg.display.set_mode((1440, 810))
    from pygame._sdl2.video import Window

    window = pg.display.set_mode(window_size(pg.display.get_desktop_sizes()[0], picture), pg.RESIZABLE, vsync=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        win = Window.from_display_module()
    win.position = pg.WINDOWPOS_CENTERED
    win.focus()
    return window


def _show(pg, window, picture, inset=None, area=None):
    """Scale the picture to the window. ``inset`` is scaled apart, into ``area`` of the picture (sharper)."""
    k, x, y = picture_area(window.get_size(), picture.get_size())
    window.fill((0, 0, 0))
    window.blit(pg.transform.smoothscale(picture, [max(int(v * k), 1) for v in picture.get_size()]), (x, y))
    if inset:
        x0, y0 = round(x + area.x * k), round(y + area.y * k)
        size = (round(x + area.right * k) - x0, round(y + area.bottom * k) - y0)
        window.blit(pg.transform.smoothscale(inset, size), (x0, y0))
    pg.display.flip()


class App:
    def __init__(self, trace_path: Path | None = None, headless: bool = False, speed: float = 30):
        self.pg = _init_pygame(headless)
        from baggage.trace import Trace

        from .controls import CANVAS, Controls
        from .projector import SIZE
        from .settings import Experiment

        self.window = _open_window(self.pg, headless, CANVAS)
        self.screen = self.pg.Surface(SIZE).convert()         # the picture
        self.canvas = self.pg.Surface(CANVAS).convert()       # the window: picture, bar and panel
        self.speed = speed
        self.t = 0.0
        self.paused = self.debug = self.comparing = False
        self.clock = self.pg.time.Clock()
        self.frame_ms = 0.0
        self.flight_hl: int | None = None
        self.selected: int | None = None
        self.heatmap = self.charts = self.help = False        # nothing more than the airport by default
        self.intro_left = 0.0                                 # real seconds of introduction left
        if trace_path:
            trace = Trace.load(Path(trace_path))
            self.experiment = Experiment.from_trace(trace)
        else:
            self.experiment = Experiment()
            trace = self.experiment.run()
        self.lang = self.experiment.config.lang
        self.load(trace)
        self.controls = Controls(self)

    # ------------------------------------------------------------------ scenario and settings

    def load(self, trace):
        """Show this run, at the same simulated time as the one before."""
        from .interpolate import Scene
        from .layout import HALVES
        from .projector import CompareView, SingleView
        from .settings import Experiment, results

        exp = self.experiment
        self.trace, self.completed = trace, trace.completed
        self.results, self.results_ref = results(trace), results(exp.reference())
        title = exp.title(self.lang)
        if self.comparing:
            a, b = (Scene(x, rect) for x, rect in zip((exp.reference(), trace), HALVES))
            base = Experiment().title(self.lang)
            self.view = CompareView(a, b, base, title)
            self.scene, self.renderer, self.hud = b, None, None
        else:
            self.view = SingleView(Scene(trace), title)
            self.scene, self.renderer, self.hud = self.view.scene, self.view.renderer, self.view.hud
        self.stem = f"{trace.meta['scenario']}_seed{trace.meta['seed']}"
        self.pg.display.set_caption(f"{self.view.L['title']} · {title}")
        self.selected = self.last_frame = None
        if self.flight_hl is not None and self.flight_hl >= len(self.scene.flights):
            self.flight_hl = None
        self.seek(self.t)

    def _rerun(self):
        if self.t >= self.view.end_time:                      # the run was over: show the new one from the start
            self.t = 0.0
        self.load(self.experiment.run())

    def change(self, setting, value: float):
        if self.experiment.set(setting, value):
            self._rerun()

    def choose(self, name: str):
        self.experiment.choose(name)
        self._rerun()

    def reset(self):
        self.experiment.reset()
        self._rerun()

    def toggle_compare(self):
        self.comparing = not self.comparing
        self.load(self.trace)

    # ------------------------------------------------------------------ what the buttons do

    def toggle_pause(self):
        if self.t >= self.view.end_time + TAIL_S:             # play again
            self.seek(0.0)
            self.paused = False
        else:
            self.paused = not self.paused

    def toggle_charts(self):
        self.charts = not self.charts

    def toggle_heatmap(self):
        self.heatmap = not self.heatmap

    def toggle_help(self):
        self.help, self.intro_left = not (self.help or self.intro_left > 0), 0.0

    def faster(self, way: int):
        speeds = SPEEDS if way > 0 else SPEEDS[::-1]
        self.speed = next((s for s in speeds if (s - self.speed) * way > 0), speeds[-1])

    def draw(self, dt: float | None):
        t0 = time.perf_counter()
        r, v = self.renderer, self.view
        if r:
            r.flight_hl, r.selected, r.heatmap, v.charts = self.flight_hl, self.selected, self.heatmap, self.charts
        else:
            for half in v.renderers:
                half.flight_hl = self.flight_hl
        fr = v.draw(self.screen, self.t, self.speed, self.paused, dt, 1.0 if self.help else min(self.intro_left / 0.6, 1.0))
        if r and (self.help or self.intro_left > 0):
            from .render import tag

            tag(self.screen, v.fonts, v.L["keys"], (self.screen.get_width() - 12, 196), 24,
                anchor="topright", bold=False)            # on the empty asphalt: it hides no explanation
        self.last_frame = fr
        if self.debug and r:
            self.hud.draw_debug(self.screen, fr, self.clock.get_fps(), self.frame_ms, self.controls.mouse)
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
        self.t = min(max(t, 0.0), self.view.end_time + TAIL_S)
        for scene in self.view.scenes:
            scene.reset_smoothing()

    def screenshot(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.pg.image.save(self.screen, str(path))
        return path

    def show(self):
        self.controls.draw(self.canvas)
        _show(self.pg, self.window, self.canvas, self.screen, self.controls.picture)

    def key(self, key):
        pg = self.pg
        actions = {pg.K_SPACE: self.toggle_pause, pg.K_r: lambda: self.seek(0.0), pg.K_TAB: self.controls.toggle,
                   pg.K_RIGHT: lambda: self.seek(self.t + SEEK_S), pg.K_LEFT: lambda: self.seek(self.t - SEEK_S),
                   pg.K_UP: lambda: self.faster(1), pg.K_DOWN: lambda: self.faster(-1), pg.K_v: self.toggle_compare,
                   pg.K_h: self.toggle_heatmap, pg.K_c: self.toggle_charts, pg.K_i: self.toggle_help}
        if key in actions:
            actions[key]()
        elif key == pg.K_g:
            self.debug = not self.debug
        elif key in (pg.K_1, pg.K_2, pg.K_3, pg.K_4):
            self.toggle_flight(key - pg.K_1)
        elif key == pg.K_s:
            print("screenshot:", self.screenshot(Path("outputs") / f"{self.stem}_t{int(self.t):05d}.png"))

    def run(self, max_frames: int | None = None):
        """The interactive loop, capped at 60 FPS. ``max_frames`` stops it (used for headless checks)."""
        from .hud import INTRO_S

        pg = self.pg
        running, hand = True, False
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
                    self.key(e.key)
                elif e.type in (pg.MOUSEBUTTONDOWN, pg.MOUSEBUTTONUP, pg.MOUSEMOTION):
                    pos = to_picture(e.pos, self.window.get_size(), self.canvas.get_size())
                    if e.type == pg.MOUSEMOTION:
                        self.controls.move(pos)
                    elif e.button == 1 and e.type == pg.MOUSEBUTTONDOWN:
                        self.controls.press(pos)
                    elif e.button == 1:
                        self.controls.release()
            if not self.paused:
                self.t = min(self.t + dt_real * self.speed, self.view.end_time + TAIL_S)
                if self.t >= self.view.end_time + TAIL_S:
                    self.paused = True                         # the button shows « Lecture »: play again
            self.draw(None if self.paused else dt_real * self.speed)
            self.show()
            if self.controls.over_button != hand and pg.display.get_driver() != "dummy":              # a hand over anything that can be clicked
                hand = not hand
                pg.mouse.set_cursor(pg.SYSTEM_CURSOR_HAND if hand else pg.SYSTEM_CURSOR_ARROW)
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
            self.show()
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

        self.window = _open_window(self.pg, headless)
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
            _show(pg, self.window, self.canvas)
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
    ap = argparse.ArgumentParser(prog="baggage viz", description="Simulation window: scenario, settings, replay.")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--trace", help="trace file written by `baggage run` (default: simulate the baseline)")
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
    app = App(args.trace, headless=headless, speed=args.speed)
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
