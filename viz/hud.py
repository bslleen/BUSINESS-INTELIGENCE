"""Side panel: clock, mini-charts (last 30 sim-minutes), counters, flights, legend
with the wait colour scale, controls; plus the debug overlay (G)."""

from __future__ import annotations

import numpy as np
import pygame

from baggage.names import scenario_label

from .interpolate import Frame, Scene
from .labels import one_decimal
from .render import (AMBER, BORDER, FLIGHT, GOLD, GREEN, HEAT, MUTED, PANEL, PAX_QUEUE, PAX_WALK, RED, TEXT,
                     TITLE, aa_circle, blit_text, hexblend, small_caps)

WINDOW_S = 30 * 60


def fmt_clock(t: float) -> str:
    t = max(int(t), 0)
    return f"T+{t // 3600:02d}:{t % 3600 // 60:02d}:{t % 60:02d}"


class Hud:
    CHARTS = [("waiting", "chart_waiting", AMBER), ("belt", "chart_belt", FLIGHT[0]), ("queue", "chart_queue", PAX_QUEUE)]

    def __init__(self, scene: Scene, fonts, labels: dict):
        self.scene, self.fonts, self.L = scene, fonts, labels
        self.rect = scene.layout.zones["hud"]
        self.first_last = scene.first_last_bag()
        self.targets = scene.trace.meta["config"]["targets"]
        # fixed y scale per chart (max over the whole run), so the charts do not rescale while playing
        self.ymax = {k: max(int(scene.series[k].max()), 1) for k, _, _ in self.CHARTS}

    @staticmethod
    def window_start(t: float) -> float:
        """The charts show 30 minutes: from T+0 until then, then the last 30 minutes."""
        return max(0.0, t - WINDOW_S)

    # ------------------------------------------------------------------ pieces

    def _chart(self, surf, x, y, w, h, key, label, color, t, current):
        f = self.fonts
        blit_text(surf, f, self.L[label], (x, y), 12, TITLE)
        blit_text(surf, f, str(current), (x + w, y - 1), 13, TEXT, bold=True, anchor="topright")
        y += 17
        area = pygame.Rect(x, y, w, h)
        pygame.draw.line(surf, BORDER, area.bottomleft, area.bottomright, 1)
        sc = self.scene
        g, v = sc.series_t, sc.series[key]
        lo = self.window_start(t)
        sel = (g >= max(lo, 0)) & (g <= t)
        xs, ys = list(g[sel]), list(v[sel])
        xs.append(t)
        ys.append(current)
        if len(xs) >= 2:
            ymax = self.ymax[key]
            pts = [(x + (tt - lo) / WINDOW_S * w, y + h - min(val / ymax, 1.0) * h) for tt, val in zip(xs, ys)]
            poly = [(pts[0][0], y + h), *pts, (pts[-1][0], y + h)]
            pygame.draw.polygon(surf, hexblend(PANEL, color, 0.28), poly)
            pygame.draw.lines(surf, color, False, pts, 2)
            blit_text(surf, f, f"max {ymax}", (x + 2, y - 1), 10, MUTED)
        return y + h + 9

    def _legend_item(self, surf, x, y, kind, col, text):
        cx, cy = x + 8, y + 8
        if kind == "c":
            aa_circle(surf, cx, cy, 4, col)
        elif kind == "b":
            pygame.draw.rect(surf, col, pygame.Rect(cx - 4, cy - 3, 8, 6))
        elif kind == "p":
            pygame.draw.rect(surf, FLIGHT[1], pygame.Rect(cx - 4, cy - 3, 8, 6))
            pygame.draw.rect(surf, GOLD, pygame.Rect(cx - 5, cy - 4, 10, 8), 1)
        elif kind == "s":
            aa_circle(surf, cx, cy, 3 if col == GOLD else 4, col)
        elif kind == "h":
            for r, u in ((7, 0.25), (5, 0.5), (3, 0.9)):
                pygame.draw.circle(surf, hexblend(PANEL, HEAT, u), (cx, cy), r)
        blit_text(surf, self.fonts, text, (x + 26, y), 12, TITLE)

    def _wait_scale(self, surf, x, y, w):
        """Colour scale of the waiting passengers: amber (0 min) to red (20 min and more)."""
        f = self.fonts
        blit_text(surf, f, self.L["wait_scale"], (x, y), 12, TITLE)
        y += 17
        bar_w = w - 8
        for k in range(bar_w):
            pygame.draw.line(surf, hexblend(AMBER, RED, k / (bar_w - 1)), (x + k, y), (x + k, y + 8))
        for minutes in (0, 5, 10, 15, 20):
            tx = x + minutes / 20 * (bar_w - 1)
            pygame.draw.line(surf, MUTED, (tx, y + 9), (tx, y + 12), 1)
            label = f"{minutes}" + (" min" if minutes == 20 else "")
            blit_text(surf, f, label, (tx, y + 13), 10, MUTED, anchor="midtop" if minutes not in (0, 20)
                      else ("topleft" if minutes == 0 else "topright"))
        return y + 30

    # ------------------------------------------------------------------ panel

    def draw(self, surf, fr: Frame, speed: float, paused: bool, flight_hl: int | None = None,
             heatmap: bool = False):
        L, f = self.L, self.fonts
        x0, y = self.rect.x + 16, self.rect.y + 12
        w = self.rect.w - 32
        blit_text(surf, f, L["title"], (x0, y), 17, TEXT, bold=True)
        y += 22
        meta = self.scene.trace.meta
        blit_text(surf, f, f"{scenario_label(meta['scenario'], meta['config']['lang'])} · {L['seed']} {meta['seed']}", (x0, y), 11, MUTED)
        y += 22

        blit_text(surf, f, fmt_clock(fr.t), (x0, y), 24, TEXT, bold=True)
        speed_txt = f"×{speed:g}"
        blit_text(surf, f, L["paused"] if paused else speed_txt, (x0 + w, y + 6), 13,
                  AMBER if paused else TITLE, bold=paused, anchor="topright")
        y += 30
        bar = pygame.Rect(x0, y, w, 3)
        pygame.draw.rect(surf, BORDER, bar, border_radius=2)
        done = bar.copy()
        done.width = int(w * min(fr.t / max(self.scene.end_time, 1), 1))
        pygame.draw.rect(surf, FLIGHT[0], done, border_radius=2)
        y += 14

        # ---- mini-charts, last 30 simulated minutes
        small_caps(surf, f, L["chart_window"], (x0, y))
        y += 18
        pc, bc = fr.counters["pax"], fr.counters["bags"]
        current = {"waiting": pc["waiting"], "belt": bc["on_belt"],
                   "queue": sum(1 for p in fr.pax if p.kind == "queue")}
        for key, label, color in self.CHARTS:
            y = self._chart(surf, x0, y, w, 30, key, label, color, fr.t, current[key])
        lo = self.window_start(fr.t)
        blit_text(surf, f, fmt_clock(lo)[2:], (x0, y - 6), 10, MUTED)
        blit_text(surf, f, fmt_clock(lo + WINDOW_S)[2:], (x0 + w, y - 6), 10, MUTED, anchor="topright")
        y += 12

        # ---- counters, two columns
        col2 = x0 + w // 2 + 8
        small_caps(surf, f, L["passengers"], (x0, y))
        small_caps(surf, f, L["bags"], (col2, y))
        y += 17
        left = [(L[k], pc[k]) for k in ("deplaned", "in_passport", "walking", "waiting", "exited")]
        right = [(L[k], bc[k]) for k in ("in_hold", "on_carts", "on_belt", "picked")]
        for r in range(5):
            if r < len(left):
                blit_text(surf, f, left[r][0], (x0, y), 11, MUTED)
                blit_text(surf, f, str(left[r][1]), (col2 - 14, y), 11, TEXT, bold=True, anchor="topright")
            if r < len(right):
                blit_text(surf, f, right[r][0].split(" /")[0], (col2, y), 11, MUTED)
                blit_text(surf, f, str(right[r][1]), (x0 + w, y), 11, TEXT, bold=True, anchor="topright")
            y += 15
        y += 8

        # ---- flights
        small_caps(surf, f, L["flights"], (x0, y))
        y += 17
        for fi, fl in enumerate(self.scene.flights):
            dim = flight_hl is not None and fi != flight_hl
            aa_circle(surf, x0 + 5, y + 7, 5, hexblend(PANEL, FLIGHT[fi % 4], 0.3 if dim else 1))
            blit_text(surf, f, f"{fi + 1}  {fl['id']} · {fl['aircraft']} · {fl['n_pax']} pax", (x0 + 16, y), 12,
                      MUTED if dim else TEXT)
            y += 16
            first, last = self.first_last[fi]
            on = self.scene.f_on_blocks[fi]
            for label, tt, target in ((L["first_bag"], first, self.targets["first_bag_min"]),
                                      (L["last_bag"], last, self.targets["last_bag_min"])):
                if fr.t >= tt:
                    mins = (tt - on) / 60
                    col = GREEN if mins <= target else RED
                    txt = f"{one_decimal(mins, self.scene.lang)} min (≤ {target:g})"
                else:
                    col, txt = MUTED, "—"
                blit_text(surf, f, label, (x0 + 16, y), 11, MUTED)
                blit_text(surf, f, txt, (x0 + w, y), 11, col, anchor="topright")
                y += 14
            y += 4
        y += 4

        # ---- legend
        small_caps(surf, f, L["legend"], (x0, y))
        y += 18
        y = self._wait_scale(surf, x0, y, w)
        items = [("c", PAX_WALK, L["lg_walking"]), ("c", PAX_QUEUE, L["lg_queue"]), ("c", GREEN, L["lg_leaving"]),
                 ("b", FLIGHT[0], L["lg_bag"]), ("p", GOLD, L["lg_priority"]), ("s", GOLD, L["lg_staff"]),
                 ("s", RED, L["lg_blocked"])]
        if heatmap:
            items.append(("h", HEAT, L["heat"]))
        for kind, col, text in items:
            self._legend_item(surf, x0, y, kind, col, text)
            y += 17

        # ---- controls, two columns at the bottom
        keys = L["keys"]
        rows = (len(keys) + 1) // 2
        yb = self.rect.bottom - 10 - 14 * rows
        pygame.draw.line(surf, BORDER, (x0, yb - 6), (x0 + w, yb - 6), 1)
        for k, text in enumerate(keys):
            cx = x0 if k % 2 == 0 else x0 + w // 2 + 14
            blit_text(surf, f, text, (cx, yb + 14 * (k // 2)), 10, MUTED)

        # ---- flight highlight banner (top of the screen, over the passport zone)
        if flight_hl is not None:
            fl = self.scene.flights[flight_hl]
            txt = L["highlight"].format(flight=fl["id"], n=flight_hl + 1)
            img = f.render(txt, 13, TEXT, True)
            hall = self.scene.layout.zones["hall"]
            r = img.get_rect(topright=(hall.right - 18, hall.y + 10))     # end of the hall's title row
            pygame.draw.rect(surf, hexblend(PANEL, FLIGHT[flight_hl % 4], 0.45), r.inflate(20, 8), border_radius=6)
            surf.blit(img, r)

    def draw_debug(self, surf, fr: Frame, fps: float, frame_ms: float):
        f = self.fonts
        lines = [f"{self.L['fps']}: {fps:5.1f}   ({frame_ms:4.1f} ms / frame)",
                 f"t = {fr.t:8.1f} s   pax drawn {len(fr.pax)}   bags {len(fr.bags)}   carts {len(fr.carts)}",
                 f"mouse {pygame.mouse.get_pos()}"]
        box = pygame.Rect(24, 856 - 18 * len(lines), 520, 18 * len(lines) + 12)
        s = pygame.Surface(box.size, pygame.SRCALPHA)
        s.fill((0, 0, 0, 170))
        surf.blit(s, box.topleft)
        for k, line in enumerate(lines):
            blit_text(surf, f, line, (box.x + 10, box.y + 6 + 18 * k), 13, (190, 242, 100))
        for x in range(0, surf.get_width(), 100):
            pygame.draw.line(surf, (60, 60, 90), (x, 0), (x, surf.get_height()), 1)
        for y in range(0, surf.get_height(), 100):
            pygame.draw.line(surf, (60, 60, 90), (0, y), (surf.get_width(), y), 1)
