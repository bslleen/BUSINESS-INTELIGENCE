"""Projector view (1920 x 1080): one scenario full width, or two side by side.

Used by the MP4 export and by `baggage viz --compare`. It reuses the map of the
replay window, pixel for pixel, but replaces its small labels by fewer, larger
ones. ``BigFonts`` refuses any size under 24 px, so no text of a video can be
smaller than that.

    SingleView    map (apron -> hall) | clock, charts, first / last bag
    CompareView   passport + hall of A | clock, KPI differences | the same for B
"""

from __future__ import annotations

import pygame

from .hud import WINDOW_S, fmt_clock
from .interpolate import Frame, Scene
from .labels import labels
from .render import (AMBER, BG, BORDER, FLIGHT, GOLD, GREEN, MUTED, PANEL, PAX_QUEUE, PAX_WALK, RED, TEXT, TITLE,
                     Fonts, Renderer, aa_circle, blit_text, hexblend)

SIZE = (1920, 1080)
MIN_TEXT = 24
SOFT = (176, 190, 210)         # secondary text: lighter than the window's, for projectors
MAP_Y = 96                     # top of the map(s)
LEGEND_Y = 992
WAIT_NOTICEABLE_MIN = 0.25     # 15 s, the practical threshold of PLAN.md §7


class BigFonts(Fonts):
    def get(self, size: int, bold: bool = False):
        if size < MIN_TEXT:
            raise ValueError(f"text of {size} px on the projector view (minimum {MIN_TEXT} px)")
        key = (size, bold)
        if key not in self._cache:            # Arial has a real bold file; Helvetica Neue's bold is synthetic (jagged)
            self._cache[key] = pygame.font.SysFont("arial,liberationsans,dejavusans", size, bold=bold)
        return self._cache[key]


def number(x: float, lang: str, digits: int = 1, sign: bool = False) -> str:
    """French decimal comma, true minus sign, no '-0.0'."""
    txt = f"{round(x, digits) + 0.0:{'+' if sign else ''}.{digits}f}".replace("-", "−")
    return txt.replace(".", ",") if lang == "fr" else txt


def fit_text(surf, fonts, text, pos, size, color, max_w, bold=False, anchor="topleft"):
    """Draw text, reducing its size (never below 24 px) until it fits max_w."""
    while size > MIN_TEXT and fonts.render(text, size, color, bold).get_width() > max_w:
        size -= 1
    return blit_text(surf, fonts, text, pos, size, color, bold, anchor)


class BigRenderer(Renderer):
    """The map of the replay window with projector-size labels and slightly larger dots."""

    PAX_R = 5
    BAG_SIZE = (10, 7)
    BOOTH = (96, 114, 150)

    def _make_fonts(self):
        return BigFonts()

    def _zone_title(self, surf, title, r):
        # the service road is too narrow for a 24 px title; the carts speak for themselves
        if title != self.L["road"]:
            blit_text(surf, self.fonts, title, (r.x + 16, r.y + 8), 26, TITLE, bold=True)

    def _static_labels(self, surf):
        L, lay, f = self.L, self.scene.layout, self.fonts
        for fl in self.scene.flights:
            st = lay.stand[fl["id"]]
            (cx, cy), s = st["center"], st["scale"]
            blit_text(surf, f, f"{fl['id']} · {fl['aircraft']}", (cx, cy - 140 * s - 4), 24, SOFT, anchor="midbottom")
        ex, ey = lay.exit_door
        blit_text(surf, f, L["exit"], (ex - 12, ey - 62), 24, (134, 239, 172), bold=True, anchor="bottomright")
        dx, dy = lay.dock
        blit_text(surf, f, L["carts"], (dx - 8, dy + 28), 24, SOFT)
        for cid, st in lay.stadium.items():
            blit_text(surf, f, L["belt"].format(n=cid), (st.cx, st.cy - 34), 26, TEXT, bold=True, anchor="center")

    def _arrival_label(self, surf, fl, cx, cy, mins):
        blit_text(surf, self.fonts, self.L["arrives_in"].format(t=number(mins, self.scene.lang)), (cx, cy), 24, SOFT,
                  anchor="center")

    def _hold_label(self, surf, left, cx, cy, s):
        blit_text(surf, self.fonts, self.L["hold_n"].format(n=left), (cx, cy + 146 * s), 24, TEXT, anchor="midtop")

    def _cart_label(self, surf, c):
        if c.moving:                                  # parked carts are too close together for 24 px numbers
            blit_text(surf, self.fonts, str(c.load), (c.x - 4, c.y - 38), 24, TEXT, bold=True, anchor="center")

    def _pile_labels(self, surf, fr: Frame):
        for cid, n in fr.hall_waiting.items():
            if n:
                x, y = self.scene.layout.hall_pile(cid, 0)        # right end of the pile, clear of the belt
                blit_text(surf, self.fonts, self.L["pile_n"].format(n=n), (x + 6, y + 10), 24, SOFT, anchor="topright")

    def _belt_label(self, surf, st, n, cap):
        full = n >= cap
        blit_text(surf, self.fonts, f"{n}/{cap}", (st.cx, st.cy + 22), 24, RED if full else TEXT, bold=full,
                  anchor="center")
        if full:
            blit_text(surf, self.fonts, self.L["full"], (st.cx, st.cy + 50), 24, RED, bold=True, anchor="center")


class _View:
    """Shared by both views: background, clock, progress bar, legend."""

    size = SIZE
    end_time: float

    def __init__(self, lang: str):
        self.lang, self.L, self.fonts = lang, labels(lang), BigFonts()

    def _clock(self, surf, x, y, w, t, speed, paused):
        """Centred clock, speed and progress bar; returns the y below them."""
        blit_text(surf, self.fonts, fmt_clock(t), (x + w / 2, y), 54, TEXT, bold=True, anchor="midtop")
        txt = self.L["paused"] if paused else f"{self.L['speed']} ×{speed:.0f}"
        blit_text(surf, self.fonts, txt, (x + w / 2, y + 66), 26, AMBER if paused else SOFT, anchor="midtop")
        bar = pygame.Rect(x, y + 106, w, 6)
        pygame.draw.rect(surf, BORDER, bar, border_radius=3)
        bar.width = int(w * min(max(t, 0) / max(self.end_time, 1), 1))
        pygame.draw.rect(surf, FLIGHT[0], bar, border_radius=3)
        return y + 128

    def _legend(self, surf, flights):
        f, L = self.fonts, self.L
        y = LEGEND_Y + 36
        items = [(lambda x: aa_circle(surf, x + 8, y, 8, PAX_WALK), 16, L["lgb_walking"]),
                 (lambda x: aa_circle(surf, x + 8, y, 8, PAX_QUEUE), 16, L["lgb_queue"]),
                 (lambda x: self._gradient(surf, x, y), 120, L["lgb_waiting"]),
                 (lambda x: aa_circle(surf, x + 8, y, 8, GREEN), 16, L["lgb_leaving"])]
        for k, fl in enumerate(flights):
            col = FLIGHT[k % 4]
            items.append((lambda x, col=col: pygame.draw.rect(surf, col, (x, y - 7, 20, 14), border_radius=2), 20,
                          L["lgb_bag"].format(flight=fl["id"])))
        items.append((lambda x: pygame.draw.rect(surf, GOLD, (x, y - 8, 22, 16), 3), 22, L["lgb_priority"]))
        items.append((lambda x: aa_circle(surf, x + 6, y, 6, GOLD), 12, L["lgb_staff"]))
        widths = [w + 10 + f.render(text, 24, SOFT).get_width() for _, w, text in items]
        gap = min(48, (self.size[0] - 32 - sum(widths)) / (len(items) - 1))
        x = (self.size[0] - sum(widths) - gap * (len(items) - 1)) / 2
        for (draw, w, text), width in zip(items, widths):
            draw(int(x))
            blit_text(surf, f, text, (x + w + 10, y), 24, SOFT, anchor="midleft")
            x += width + gap

    @staticmethod
    def _gradient(surf, x, y):
        for k in range(120):
            pygame.draw.line(surf, hexblend(AMBER, RED, k / 119), (x + k, y - 7), (x + k, y + 7))


class SingleView(_View):
    """One scenario: the whole map on the left, large figures on the right."""

    MAP = pygame.Rect(16, 16, 1280, 868)
    CHARTS = [("queue", "chart_queue", PAX_QUEUE), ("waiting", "chart_waiting", AMBER), ("belt", "chart_belt", FLIGHT[0])]

    def __init__(self, scene: Scene, title: str):
        super().__init__(scene.lang)
        self.scene, self.title, self.end_time = scene, title, scene.end_time
        self.renderer = BigRenderer(scene)
        self._buf = pygame.Surface((1600, 900))
        self.first_last = scene.first_last_bag()
        self.ymax = {k: max(int(scene.series[k].max()), 1) for k, _, _ in self.CHARTS}

    def draw(self, surf, t: float, speed: float, paused: bool = False, dt: float | None = None):
        f, L = self.fonts, self.L
        fr = self.scene.frame(t, dt)
        surf.fill(BG)
        self.renderer.draw(self._buf, fr)
        surf.blit(self._buf, (16, MAP_Y), self.MAP)
        fit_text(surf, f, self.title, (20, 48), 40, TEXT, 1270, bold=True, anchor="midleft")

        panel = pygame.Rect(1312, 16, 592, MAP_Y + self.MAP.h - 16)
        pygame.draw.rect(surf, PANEL, panel, border_radius=12)
        pygame.draw.rect(surf, BORDER, panel, 1, border_radius=12)
        x, w = panel.x + 28, panel.w - 56
        y = self._clock(surf, x, panel.y + 16, w, t, speed, paused) + 12

        now = {"waiting": fr.counters["pax"]["waiting"], "belt": fr.counters["bags"]["on_belt"],
               "queue": sum(1 for p in fr.pax if p.kind == "queue")}
        for key, label, color in self.CHARTS:
            y = self._chart(surf, x, y, w, 128, key, L[label], color, t, now[key])

        pygame.draw.line(surf, BORDER, (x, y), (x + w, y))
        y += 14
        targets = self.scene.trace.meta["config"]["targets"]
        for fi, fl in enumerate(self.scene.flights):
            on = self.scene.f_on_blocks[fi]
            for label, tt, target in ((L["first_bag"], self.first_last[fi][0], targets["first_bag_min"]),
                                      (L["last_bag"], self.first_last[fi][1], targets["last_bag_min"])):
                name = label if len(self.scene.flights) == 1 else f"{label} {fl['id']}"
                blit_text(surf, f, name[0].upper() + name[1:], (x, y), 26, SOFT)
                if t >= tt:
                    mins = (tt - on) / 60
                    blit_text(surf, f, f"{number(mins, self.lang)} min", (x + w, y), 28,
                              GREEN if mins <= target else RED, bold=True, anchor="topright")
                else:
                    blit_text(surf, f, "—", (x + w, y), 28, MUTED, anchor="topright")
                y += 38
        blit_text(surf, f, L["exited_big"], (x, y), 26, SOFT)
        blit_text(surf, f, f"{fr.counters['pax']['exited']} / {len(self.scene.p_ids)}", (x + w, y), 28, TEXT,
                  bold=True, anchor="topright")
        self._legend(surf, self.scene.flights)

    def _chart(self, surf, x, y, w, h, key, label, color, t, current):
        blit_text(surf, self.fonts, label, (x, y + 6), 26, SOFT)
        blit_text(surf, self.fonts, str(current), (x + w, y - 2), 38, color, bold=True, anchor="topright")
        y += 46
        pygame.draw.line(surf, BORDER, (x, y + h), (x + w, y + h), 2)
        g, v = self.scene.series_t, self.scene.series[key]
        lo = max(0.0, t - WINDOW_S)
        sel = (g >= lo) & (g <= t)
        pts = [(x + (tt - lo) / WINDOW_S * w, y + h - min(val / self.ymax[key], 1) * h)
               for tt, val in [*zip(g[sel], v[sel]), (t, current)]]
        if len(pts) >= 2:
            pygame.draw.polygon(surf, hexblend(PANEL, color, 0.28), [(pts[0][0], y + h), *pts, (pts[-1][0], y + h)])
            pygame.draw.lines(surf, color, False, pts, 4)
        return y + h + 16


class CompareView(_View):
    """Two scenarios on one shared clock; the middle column shows B − A, live."""

    MAP = pygame.Rect(556, 16, 740, 868)              # passport + hall: where the passengers are
    X = (12, 1168)
    MID = pygame.Rect(764, 16, 392, 948)

    def __init__(self, a: Scene, b: Scene, title_a: str, title_b: str):
        super().__init__(a.lang)
        self.scenes, self.titles = (a, b), (title_a, title_b)
        self.end_time = max(a.end_time, b.end_time)
        self.renderers = (BigRenderer(a), BigRenderer(b))
        self._buf = pygame.Surface((1600, 900))

    def live(self, t: float) -> dict[str, tuple]:
        """(value A, value B) of each KPI at time t, from the traces."""
        out = {"wait": tuple(s.wait_per_passenger(t) for s in self.scenes)}
        for key, starts, ends in (("crowd", "p_car", "p_exit"), ("belt", "b_belt", "b_pick")):
            out[key] = tuple(int(((getattr(s, starts) <= t) & (t < getattr(s, ends))).sum()) for s in self.scenes)
        return out

    def draw(self, surf, t: float, speed: float, paused: bool = False, dt: float | None = None):
        surf.fill(BG)
        for k, (scene, r) in enumerate(zip(self.scenes, self.renderers)):
            r.draw(self._buf, scene.frame(t, dt))
            surf.blit(self._buf, (self.X[k], MAP_Y), self.MAP)
            fit_text(surf, self.fonts, f"{'AB'[k]} · {self.titles[k]}", (self.X[k] + self.MAP.w / 2, 50), 38, TEXT,
                     self.MAP.w, bold=True, anchor="center")
        self._middle(surf, t, speed, paused)
        self._legend(surf, max((s.flights for s in self.scenes), key=len))

    def _middle(self, surf, t, speed, paused):
        f, L, m = self.fonts, self.L, self.MID
        pygame.draw.rect(surf, PANEL, m, border_radius=12)
        pygame.draw.rect(surf, BORDER, m, 1, border_radius=12)
        x, w = m.x + 20, m.w - 40
        y = self._clock(surf, x, m.y + 16, w, t, speed, paused) + 16
        blit_text(surf, f, L["diff"], (m.centerx, y), 28, TITLE, bold=True, anchor="midtop")
        y += 56
        live = self.live(t)
        for key, l1, l2, digits, unit in (("wait", "kpi_wait", "kpi_wait2", 2, " min"),
                                          ("crowd", "kpi_crowd", "kpi_crowd2", 0, ""),
                                          ("belt", "kpi_belt", "kpi_belt2", 0, "")):
            self._kpi(surf, x, y, w, key, L[l1], L[l2], *live[key], digits, unit)
            y += 246

    def _kpi(self, surf, x, y, w, key, l1, l2, a, b, digits, unit):
        f, cx = self.fonts, x + w / 2
        pygame.draw.line(surf, BORDER, (x, y - 10), (x + w, y - 10))
        blit_text(surf, f, l1, (cx, y), 28, TEXT, bold=True, anchor="midtop")
        blit_text(surf, f, l2, (cx, y + 34), 24, SOFT, anchor="midtop")
        txt = lambda v: number(v, self.lang, digits)
        d = round(round(b, digits) - round(a, digits), digits)     # the three displayed numbers always add up
        diff = number(d, self.lang, digits, sign=d != 0) + unit
        # bags on the belt are neither good nor bad; a wait under 15 s apart is not noticeable
        neutral = key == "belt" or d == 0 or (key == "wait" and abs(b - a) < WAIT_NOTICEABLE_MIN)
        col = TEXT if neutral else GREEN if d < 0 else RED
        fit_text(surf, f, diff, (cx, y + 74), 60, col, w, bold=True, anchor="midtop")
        blit_text(surf, f, f"A : {txt(a)}", (x + 8, y + 158), 32, SOFT)
        blit_text(surf, f, f"B : {txt(b)}", (x + w - 8, y + 158), 32, SOFT, anchor="topright")
