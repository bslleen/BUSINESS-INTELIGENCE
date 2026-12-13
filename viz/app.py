"""Replay window: `baggage viz --trace outputs/baseline_seed1.parquet`.

Controls (PLAN.md §6.5, Phase 5 subset):
    Space  pause / play          ← / →  seek −/+ 30 s of simulated time
    ↑ / ↓  faster / slower       G      debug overlay (real FPS, grid)
    S      screenshot to outputs/ R      restart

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

        from .hud import Hud
        from .interpolate import Scene
        from .labels import labels
        from .render import Renderer

        self.trace_path = Path(trace_path)
        self.scene = Scene(Trace.load(self.trace_path))
        flags = 0 if headless else self.pg.SCALED | self.pg.RESIZABLE
        self.screen = self.pg.display.set_mode((1600, 900), flags, vsync=0 if headless else 1)
        self.pg.display.set_caption(f"{labels(self.scene.lang)['title']} · {self.trace_path.name}")
        self.renderer = Renderer(self.scene)
        self.hud = Hud(self.scene, self.renderer.fonts, labels(self.scene.lang))
        self.t = 0.0
        self.speed = speed
        self.paused = False
        self.debug = False
        self.clock = self.pg.time.Clock()
        self.frame_ms = 0.0

    def draw(self, dt: float | None):
        t0 = time.perf_counter()
        fr = self.scene.frame(self.t, dt)
        self.renderer.draw(self.screen, fr)
        self.hud.draw(self.screen, fr, self.speed, self.paused)
        if self.debug:
            self.hud.draw_debug(self.screen, fr, self.clock.get_fps(), self.frame_ms)
        self.frame_ms = (time.perf_counter() - t0) * 1000
        return fr

    def seek(self, t: float):
        self.t = min(max(t, 0.0), self.scene.end_time + 60)
        self.scene.reset_smoothing()

    def screenshot(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.pg.image.save(self.screen, str(path))
        return path

    def run(self, max_frames: int | None = None):
        """The interactive loop, capped at 60 FPS. ``max_frames`` stops it (used for headless checks)."""
        pg = self.pg
        running = True
        frames = 0
        while running and (max_frames is None or frames < max_frames):
            frames += 1
            dt_real = self.clock.tick_busy_loop(60) / 1000.0   # precise pacing (tick() sleeps too long on macOS)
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
                    elif e.key == pg.K_s:
                        name = f"{self.trace_path.stem}_t{int(self.t):05d}.png"
                        print("screenshot:", self.screenshot(Path("outputs") / name))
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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="baggage viz", description="Animated replay of a trace (pygame).")
    ap.add_argument("--trace", required=True, help="trace file (.parquet or .json) written by `baggage run`")
    ap.add_argument("--speed", type=float, default=30, help="initial speed (simulated s per real s)")
    ap.add_argument("--screenshot", type=float, nargs="+", metavar="T", help="render these times (s) and exit")
    ap.add_argument("--out", default="outputs/viz", help="screenshot file prefix (default outputs/viz)")
    ap.add_argument("--benchmark", type=int, metavar="N", help="draw N frames headless and print the frame rate")
    ap.add_argument("--debug", action="store_true", help="start with the debug overlay on")
    ap.add_argument("--start", type=float, default=0.0, help="start at this simulated time (s)")
    ap.add_argument("--run-frames", type=int, metavar="N", help=argparse.SUPPRESS)  # headless loop test
    args = ap.parse_args(argv)

    headless = bool(args.screenshot or args.benchmark or args.run_frames)
    app = App(Path(args.trace), headless=headless, speed=args.speed)
    app.debug = args.debug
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
