"""Mouse controls around the picture: the bar below it (play, timeline, speed) and the
settings panel (scenario, sliders, results).

The whole window is drawn on a canvas of 1920 x 1190. Panel closed, the picture has its
full size; panel open, it is reduced to the top left so that nothing hides it.
Each widget registers the area it answers to while it is drawn (``_hot``).
"""

from __future__ import annotations

from typing import Callable

import pygame

from .hud import number, short_clock
from .render import (AMBER, BG, BORDER, FLIGHT, GOLD, GREEN, INK, MUTED, PANEL, RED, SOFT, TEXT, blit_text, fit_text)
from .settings import RESULTS, scenario_label, scenario_names

CANVAS = (1920, 1190)
PICTURE = pygame.Rect(0, 0, 1920, 1080)
SMALL = pygame.Rect(0, 0, 1280, 720)                # the picture when the panel is open
SIDE = pygame.Rect(1280, 0, 640, 1080)
RESULT = pygame.Rect(0, 720, 1280, 360)
BAR = pygame.Rect(0, 1080, 1920, 110)
BUTTON = (44, 58, 86)

WORDS = {
    "fr": {"play": "Lecture", "pause": "Pause", "start": "Début", "settings": "Réglages", "close": "Fermer", "speed": "Vitesse",
           "charts": "Courbes", "crowd": "Foule", "help": "Aide", "compare": "Comparer", "scenario": "Scénario",
           "reset": "Remettre les valeurs du scénario", "results": "Résultat de la simulation", "ref": "Référence",
           "now": "Ce réglage", "diff": "Écart", "hint": "Chaque changement relance la simulation.",
           "one": "Un seul tirage au hasard : changez-le pour vérifier que l'écart reste.",
           "cut": "Arrêtée après {n} min : tous les passagers n'ont pas pu sortir."},
    "en": {"play": "Play", "pause": "Pause", "start": "Start", "settings": "Settings", "close": "Close", "speed": "Speed",
           "charts": "Charts", "crowd": "Crowd", "help": "Help", "compare": "Compare", "scenario": "Scenario",
           "reset": "Back to the scenario's values", "results": "Simulation result", "ref": "Baseline",
           "now": "This setting", "diff": "Change", "hint": "Every change runs the simulation again.",
           "one": "One random draw only: change it to check that the difference stays.",
           "cut": "Stopped after {n} min: some passengers could not leave."},
}


class Controls:
    def __init__(self, app):
        self.app, self.fonts = app, app.view.fonts
        self.open = self.listing = False            # the panel; the list of scenarios
        self.mouse = (-1.0, -1.0)
        self._areas: list[tuple[pygame.Rect, Callable, bool]] = []
        self._drag: Callable | None = None
        self._pending: tuple | None = None          # (setting, value) while a slider is held

    @property
    def W(self) -> dict:
        return WORDS.get(self.app.lang, WORDS["fr"])

    @property
    def picture(self) -> pygame.Rect:
        return SMALL if self.open else PICTURE

    # ------------------------------------------------------------------ mouse

    def _hot(self, rect, action: Callable, drag: bool = False) -> bool:
        """Register an area; True when the mouse is over it."""
        self._areas.append((pygame.Rect(rect), action, drag))
        return self._drag is None and pygame.Rect(rect).collidepoint(self.mouse)

    def press(self, pos):
        for rect, action, drag in reversed(self._areas):
            if rect.collidepoint(pos):
                if drag:
                    self._drag = action
                action(pos)
                return
        self.listing = False
        p = self.picture
        if p.collidepoint(pos):                      # a passenger of the picture
            self.app.click(((pos[0] - p.x) * PICTURE.w / p.w, (pos[1] - p.y) * PICTURE.h / p.h))

    def move(self, pos):
        self.mouse = pos
        if self._drag:
            self._drag(pos)

    def release(self):
        self._drag = None
        if self._pending:                            # the simulation runs once, when the slider is let go
            (s, v), self._pending = self._pending, None
            self.app.change(s, v)

    @property
    def over_button(self) -> bool:
        return self._drag is not None or any(r.collidepoint(self.mouse) for r, _, _ in self._areas)

    # ------------------------------------------------------------------ widgets

    def _button(self, surf, rect, text: str, action: Callable, on: bool = False, fill=BUTTON, color=TEXT, size=26):
        rect = pygame.Rect(rect)
        hover = self._hot(rect, lambda pos: action())
        col = (FLIGHT[0] if on else fill)
        if hover:
            col = tuple(min(c + 24, 255) for c in col)
        pygame.draw.rect(surf, col, rect, border_radius=12)
        if text:
            fit_text(surf, self.fonts, text, rect.center, size, color, rect.w - 14, True, "center")
        return rect

    def _slider(self, surf, x, y, w, u: float, color, thick=8, knob=12):
        pygame.draw.rect(surf, BORDER, (x, y - thick / 2, w, thick), border_radius=4)
        pygame.draw.rect(surf, color, (x, y - thick / 2, w * u, thick), border_radius=4)
        pygame.draw.circle(surf, TEXT, (x + w * u, y), knob)

    # ------------------------------------------------------------------ drawing

    def draw(self, surf):
        self._areas = []
        surf.fill(BG)
        if self.open:
            self._panel(surf)
            self._results(surf)
        self._bar(surf)

    def _bar(self, surf):
        app, W, f, y = self.app, self.W, self.fonts, BAR.y + 22
        pygame.draw.rect(surf, PANEL, BAR)
        pygame.draw.line(surf, BORDER, BAR.topleft, BAR.topright, 2)
        r = self._button(surf, (20, y, 166, 66), "", app.toggle_pause, fill=FLIGHT[0])
        cx, cy = r.x + 30, r.centery
        if app.paused:
            pygame.draw.polygon(surf, TEXT, [(cx - 9, cy - 14), (cx - 9, cy + 14), (cx + 14, cy)])
        else:
            for dx in (-9, 4):
                pygame.draw.rect(surf, TEXT, (cx + dx, cy - 13, 8, 26))
        blit_text(surf, f, W["play"] if app.paused else W["pause"], (cx + 24, cy), 26, TEXT, True, "midleft")
        self._button(surf, (198, y, 106, 66), W["start"], lambda: app.seek(0.0))

        # timeline: click or drag anywhere on it
        x, w, end = 404, 500, app.view.end_time
        blit_text(surf, f, short_clock(app.t), (x - 14, cy), 26, TEXT, True, "midright")
        blit_text(surf, f, short_clock(end), (x + w + 16, cy), 26, SOFT, anchor="midleft")
        self._hot((x - 14, y, w + 28, 66), lambda pos, x=x, w=w: app.seek((pos[0] - x) / w * end), drag=True)
        self._slider(surf, x, cy, w, min(app.t / max(end, 1), 1.0), FLIGHT[0], 12, 15)

        x = 1018
        self._button(surf, (x, y, 54, 66), "−", lambda: app.faster(-1), size=36)
        blit_text(surf, f, f"×{app.speed:.0f}", (x + 106, cy - 13), 30, TEXT, True, "center")
        blit_text(surf, f, W["speed"], (x + 106, cy + 18), 24, SOFT, anchor="center")
        self._button(surf, (x + 158, y, 54, 66), "+", lambda: app.faster(1), size=36)

        x = 1250
        for key, w, on, action in (("compare", 136, app.comparing, app.toggle_compare), ("charts", 112, app.charts, app.toggle_charts),
                                   ("crowd", 90, app.heatmap, app.toggle_heatmap), ("help", 78, app.help, app.toggle_help)):
            off = app.comparing and key in ("charts", "crowd")       # one-airport views only
            if off:
                pygame.draw.rect(surf, (28, 38, 60), (x, y, w, 66), border_radius=12)
                blit_text(surf, f, W[key], (x + w / 2, cy), 24, MUTED, anchor="center")
            else:
                self._button(surf, (x, y, w, 66), W[key], action, on, size=24)
            x += w + 10
        self._button(surf, (x + 4, y, CANVAS[0] - x - 22, 66), W["close"] if self.open else W["settings"], self.toggle,
                     fill=GOLD, color=INK, size=28)

    def toggle(self):
        self.open, self.listing = not self.open, False

    def _panel(self, surf):
        app, W, f, exp = self.app, self.W, self.fonts, self.app.experiment
        pygame.draw.rect(surf, PANEL, SIDE)
        pygame.draw.line(surf, BORDER, SIDE.topleft, SIDE.bottomleft, 2)
        x0, x1 = SIDE.x + 24, SIDE.right - 24
        blit_text(surf, f, W["scenario"], (x0, 14), 30, TEXT, True)
        box = pygame.Rect(x0, 56, x1 - x0, 60)

        rows = exp.settings
        y, gap = 162, min(62, 800 // len(rows))
        blit_text(surf, f, W["hint"], (x0, 124), 24, SOFT)
        for s in rows:
            self._setting(surf, s, x0, x1, y + gap // 2)
            y += gap
        if exp.modified:
            self._button(surf, (x0, 1006, x1 - x0, 56), W["reset"], app.reset)

        self._button(surf, box, "", self._toggle_list)
        fit_text(surf, f, scenario_label(exp.name, app.lang), (box.x + 18, box.centery), 28, TEXT, box.w - 80, True, "midleft")
        a, cy = box.right - 32, box.centery
        pygame.draw.polygon(surf, GOLD, [(a - 12, cy - 6), (a + 12, cy - 6), (a, cy + 9)])
        if self.listing:
            self._areas = [z for z in self._areas if not SIDE.contains(z[0]) or z[0] == box]
            names = scenario_names()
            h = 62
            pygame.draw.rect(surf, BG, (box.x, box.bottom + 6, box.w, h * len(names) + 12), border_radius=12)
            pygame.draw.rect(surf, GOLD, (box.x, box.bottom + 6, box.w, h * len(names) + 12), 2, border_radius=12)
            for n, name in enumerate(names):
                r = pygame.Rect(box.x + 6, box.bottom + 12 + n * h, box.w - 12, h - 4)
                self._button(surf, r, "", lambda name=name: self._pick(name), on=name == exp.name, fill=BG)
                fit_text(surf, f, scenario_label(name, app.lang), (r.x + 14, r.centery), 28, TEXT, r.w - 28, name == exp.name, "midleft")

    def _toggle_list(self):
        self.listing = not self.listing

    def _pick(self, name: str):
        self.listing = False
        self.app.choose(name)

    def _setting(self, surf, s, x0, x1, y):
        app, f = self.app, self.fonts
        value = s.read(app.experiment.config)
        if self._pending and self._pending[0].path == s.path:
            value = self._pending[1]
        changed = app.experiment.changed(s) or self._pending is not None and self._pending[0].path == s.path
        col = GOLD if changed else TEXT
        fit_text(surf, f, s.en if app.lang == "en" else s.fr, (x0, y), 26, SOFT, 252, anchor="midleft")
        left, right = x0 + 262, x1 - 152
        self._button(surf, (left, y - 20, 40, 40), "−", lambda: app.change(s, value - s.step), size=28)
        self._button(surf, (right, y - 20, 40, 40), "+", lambda: app.change(s, value + s.step), size=28)
        x, w = left + 56, right - left - 72

        def hold(pos):
            self._pending = (s, s.snap(s.lo + (pos[0] - x) / w * (s.hi - s.lo)))

        self._hot((x - 12, y - 20, w + 24, 40), hold, drag=True)
        u = min(max((value - s.lo) / (s.hi - s.lo), 0), 1)
        self._slider(surf, x, y, w, u, col if changed else FLIGHT[0])
        fit_text(surf, f, s.text(value, app.lang), (x1, y), 28, col, 106, True, "midright")

    def _results(self, surf):
        app, W, f = self.app, self.W, self.fonts
        pygame.draw.line(surf, BORDER, RESULT.topleft, RESULT.topright, 2)
        x, y = RESULT.x + 28, RESULT.y + 14
        blit_text(surf, f, W["results"], (x, y), 30, TEXT, True)
        cols = (RESULT.x + 720, RESULT.x + 960, RESULT.right - 40)
        for cx, key in zip(cols, ("ref", "now", "diff")):
            blit_text(surf, f, W[key], (cx, y + 4), 26, SOFT, anchor="topright")
        y += 52
        ref, now = app.results_ref, app.results
        for key, (fr, en, unit, digits, small) in RESULTS.items():
            a, b = ref[key], now[key]
            blit_text(surf, f, en if app.lang == "en" else fr, (x, y), 28, SOFT)
            for cx, v in zip(cols, (a, b)):
                blit_text(surf, f, "–" if v is None else number(v, app.lang, digits) + unit, (cx, y), 28, TEXT, True, "topright")
            if a is not None and b is not None:
                d = round(b, digits) - round(a, digits)
                col = TEXT if abs(b - a) < small else GREEN if d < 0 else RED
                blit_text(surf, f, number(d, app.lang, digits, sign=round(d, digits) != 0) + unit, (cols[2], y), 28, col, True, "topright")
            y += 46
        if app.completed:
            blit_text(surf, f, W["one"], (x, y + 6), 24, SOFT)
        else:
            blit_text(surf, f, W["cut"].format(n=round(app.experiment.config.sim.horizon_min)), (x, y + 6), 26, AMBER, True)
