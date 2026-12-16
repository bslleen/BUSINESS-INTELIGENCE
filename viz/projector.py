"""The two pictures (1920 x 1080), shared by the window, the screenshots and the videos.

    SingleView    bar (clock, caption, counters) | the whole airport
    CompareView   airport A | airport B, on one clock | clock and live differences B − A

No text is under 24 px (``Fonts`` refuses it): 18 px or more once the picture
is shown in a window 1440 px wide.
"""

from __future__ import annotations

import pygame

from .hud import (Hud, caption_at, caption_or_title, intro, key_moments, number, short_clock)
from .interpolate import Scene
from .labels import labels
from .layout import HALVES
from .render import (AMBER, BG, BORDER, ACCENT, FLIGHT, GREEN, MIN_TEXT, RED, SIZE, SOFT, TEXT, TITLE, Fonts, Renderer,
                     blit_text, fit_text, tag)

__all__ = ["SIZE", "MIN_TEXT", "BigFonts", "number", "fit_text", "SOFT", "SingleView", "CompareView"]

BigFonts = Fonts
WAIT_NOTICEABLE_MIN = 0.25     # 15 s, the practical threshold of PLAN.md §7


class SingleView:
    """One scenario: the airport under a bar with the clock and three counters."""

    def __init__(self, scene: Scene, title: str):
        self.scene, self.title, self.end_time = scene, title, scene.end_time
        self.scenes = (scene,)
        self.L, self.fonts = labels(scene.lang), Fonts()
        self.renderer = Renderer(scene, self.fonts)
        self.hud = Hud(scene, self.fonts, self.L, title)
        self.charts = False

    def draw(self, surf, t: float, speed: float, paused: bool = False, dt: float | None = None, intro_alpha: float = 0.0):
        fr = self.scene.frame(t, dt)
        self.renderer.draw(surf, fr)
        if self.charts:
            self.hud.charts.draw(surf, fr)
        if self.renderer.flight_hl is not None:
            fi = self.renderer.flight_hl
            tag(surf, self.fonts, self.L["highlight"].format(flight=self.scene.flights[fi]["id"]),
                (SIZE[0] / 2, Hud.H + 30), 28, (20, 16, 12), FLIGHT[fi % 4])
        if intro_alpha > 0:
            intro(surf, self.fonts, self.scene, self.L, intro_alpha)
        self.hud.draw(surf, fr, speed, paused)
        return fr


class CompareView:
    """Two scenarios on one shared clock; the strip below shows B − A, live."""

    STRIP_Y = 920

    def __init__(self, a: Scene, b: Scene, title_a: str, title_b: str):
        self.scenes, self.titles = (a, b), (title_a, title_b)
        self.lang, self.L, self.fonts = a.lang, labels(a.lang), Fonts()
        self.end_time = max(a.end_time, b.end_time)
        self.renderers = tuple(Renderer(s, self.fonts) for s in self.scenes)
        self.moments = tuple(key_moments(s, self.L) for s in self.scenes)

    def live(self, t: float) -> dict[str, tuple]:
        """(value A, value B) of each KPI at time t, from the traces."""
        out = {"wait": tuple(s.wait_per_passenger(t) for s in self.scenes)}
        for key, starts, ends in (("crowd", "p_car", "p_exit"), ("belt", "b_belt", "b_pick")):
            out[key] = tuple(int(((getattr(s, starts) <= t) & (t < getattr(s, ends))).sum()) for s in self.scenes)
        return out

    def draw(self, surf, t: float, speed: float, paused: bool = False, dt: float | None = None, intro_alpha: float = 0.0):
        surf.fill(BG)
        for n, (scene, r) in enumerate(zip(self.scenes, self.renderers)):
            R = HALVES[n]
            r.draw(surf, scene.frame(t, dt))
            if intro_alpha > 0:
                intro(surf, self.fonts, scene, self.L, intro_alpha)
            pygame.draw.rect(surf, ACCENT, (R.x + 12, 8, 50, 50), border_radius=10)
            blit_text(surf, self.fonts, "AB"[n], (R.x + 37, 34), 36, TEXT, True, "center")
            caption_or_title(surf, self.fonts, pygame.Rect(R.x + 76, 8, R.w - 88, 50), caption_at(self.moments[n], t, speed),
                             self.titles[n], 34)
        self._strip(surf, t, speed, paused)

    def _strip(self, surf, t, speed, paused):
        f, L, y = self.fonts, self.L, self.STRIP_Y
        bar = pygame.Rect(0, y, SIZE[0], 5)
        pygame.draw.rect(surf, BORDER, bar)
        bar.width = int(SIZE[0] * min(max(t, 0) / max(self.end_time, 1), 1))
        pygame.draw.rect(surf, ACCENT, bar)
        blit_text(surf, f, short_clock(t), (40, y + 20), 78, TEXT, True)
        blit_text(surf, f, L["clock_sub"], (44, y + 106), 26, SOFT)
        blit_text(surf, f, L["paused"] if paused else f"×{speed:.0f}", (268, y + 106), 26, AMBER if paused else TITLE, paused, "topright")
        live = self.live(t)
        w = 520
        for n, (key, label, digits, unit) in enumerate((("crowd", "n_pax", 0, ""), ("belt", "n_bags", 0, ""),
                                                        ("wait", "n_wait_total", 1, " min"))):
            self._kpi(surf, 350 + n * w, y + 14, w, key, L[label], *live[key], digits, unit)

    def _kpi(self, surf, x, y, w, key, label, a, b, digits, unit):
        f, cx = self.fonts, x + w / 2
        pygame.draw.line(surf, BORDER, (x, y + 8), (x, y + 132), 2)
        blit_text(surf, f, label, (cx, y), 28, SOFT, anchor="midtop")
        d = round(round(b, digits) - round(a, digits), digits)     # the three displayed numbers always add up
        # bags on the belt are neither good nor bad; a wait under 15 s apart is not noticeable
        neutral = key == "belt" or d == 0 or (key == "wait" and abs(b - a) < WAIT_NOTICEABLE_MIN)
        col = TEXT if neutral else GREEN if d < 0 else RED
        for name, v, px in (("A", a, x + 78), ("B", b, x + w - 78)):
            blit_text(surf, f, number(v, self.lang, digits), (px, y + 34), 60, TEXT, True, "midtop")
            blit_text(surf, f, name, (px, y + 100), 26, TITLE, True, "midtop")
        fit_text(surf, f, number(d, self.lang, digits, sign=d != 0) + unit, (cx, y + 44), 46, col, w - 250, True, "midtop")
        blit_text(surf, f, "B − A", (cx, y + 100), 26, TITLE, anchor="midtop")
