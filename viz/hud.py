"""What is written over the map: the clock and counters, the caption of each key
moment, the introduction of the first seconds, the optional charts (C) and the
debug overlay (G)."""

from __future__ import annotations

import pygame

from .interpolate import Frame, Scene
from .render import (AMBER, BG, BORDER, FLIGHT, GOLD, INK, PANEL, SOFT, TEXT, TITLE, arrow, blit_text, fit_text, tag)
from .sprites import mix

WINDOW_S = 30 * 60
CAPTION_S = 3.0                # seconds on screen
INTRO_S = 5.0


def fmt_clock(t: float) -> str:
    t = max(int(t), 0)
    return f"T+{t // 3600:02d}:{t % 3600 // 60:02d}:{t % 60:02d}"


def short_clock(t: float) -> str:
    """12:34, minutes and seconds after the arrival of the aircraft."""
    t = max(int(t), 0)
    return f"{t // 60:02d}:{t % 60:02d}"


def number(x: float, lang: str, digits: int = 1, sign: bool = False) -> str:
    """French decimal comma, true minus sign, no '-0.0'."""
    txt = f"{round(x, digits) + 0.0:{'+' if sign else ''}.{digits}f}".replace("-", "−")
    return txt.replace(".", ",") if lang == "fr" else txt


def key_moments(scene: Scene, L: dict) -> list[tuple[float, str]]:
    """(time, sentence) of the story, from the trace."""
    out = []
    for fl, t in zip(scene.flights, scene.f_on_blocks):
        out.append((float(t), L["ev_landed"] if len(scene.flights) == 1 else L["ev_landed_n"].format(flight=fl["id"])))
    first = min(t for t, _ in scene.first_last_bag())
    if first < float("inf"):
        out.append((first, L["ev_first"]))
        t, n = scene.peak_wait()
        out.append((t, L["ev_peak" if len(scene.carousels) == 1 else "ev_peak_n"].format(n=n)))
        picked = scene.b_pick[scene.b_pick < float("inf")]
        if len(picked):
            out.append((float(picked.max()), L["ev_last"]))
    return sorted(out)


def caption_at(moments, t: float, speed: float) -> str | None:
    """The sentence of the latest moment, during CAPTION_S seconds of real time."""
    now = [text for tt, text in moments if tt <= t < tt + CAPTION_S * max(speed, 1)]
    return now[-1] if now else None


def caption_or_title(surf, fonts, rect: pygame.Rect, caption: str | None, title: str, size: int):
    """The title of the scene, replaced by a bright band while a caption is on."""
    if caption:
        pygame.draw.rect(surf, GOLD, rect, border_radius=10)
        fit_text(surf, fonts, caption, rect.center, size, INK, rect.w - 24, True, "center")
    else:
        fit_text(surf, fonts, title, rect.center, size, SOFT, rect.w - 10, True, "center")


def callout(surf, fonts, text, at, target, size=30):
    """A label and an arrow to what it names."""
    r = tag(surf, fonts, text, at, size, INK, GOLD, pad=(18, 10))
    x = min(max(target[0], r.left + 20), r.right - 20)
    start = (x, r.bottom + 2) if target[1] > r.bottom else (x, r.top - 2) if target[1] < r.top else \
        (r.right + 2, r.centery) if target[0] > r.right else (r.left - 2, r.centery)
    arrow(surf, BG, start, target, 13, 32)
    arrow(surf, GOLD, start, target, 7, 25)


def intro(surf, fonts, scene: Scene, L: dict, alpha: float = 1.0):
    """The map explained in a few words, for someone who has never seen it."""
    lay = scene.layout
    R, k = lay.rect, lay.k
    layer = pygame.Surface(surf.get_size(), pygame.SRCALPHA)
    pygame.draw.rect(layer, (8, 12, 22, 105), pygame.Rect(*R.tuple()))
    cid = next(iter(lay.stadium))
    st, hall = lay.stadium[cid], lay.zones["hall"]
    size = 34 if not lay.compact else 26
    e = lay.entrance_x[cid]
    callout(layer, fonts, L["in_bags"], (e + (200 if not lay.compact else 60) * k, lay.wall_top - 150 * k), (e, lay.wall_bottom + 18 * k), size)
    callout(layer, fonts, L["in_wait"], (st.cx - (90 if not lay.compact else 0), st.cy + (10 if not lay.compact else 4)),
            (st.cx - (90 if not lay.compact else 0), st.cy + st.half_h + 34 * k), size)
    if not lay.compact:
        plane = lay.stand[scene.flights[0]["id"]]
        px = plane["nose"] + plane["length"] * 0.5
        callout(layer, fonts, L["in_plane"], (px + 40, R.y + 320), (px, plane["cy"] + 34), size)
        callout(layer, fonts, L["in_pass"], (250, hall.y + 190), (lay.booth_desk[0][0] - 10, lay.booth_desk[len(lay.booth_desk) // 2][1]), size)
        ex, ey = lay.exit_door
        callout(layer, fonts, L["in_exit"], (ex - 300, ey - 10), (ex - 66, ey - 10), size)
    if alpha < 1:
        layer.set_alpha(int(255 * alpha))
    surf.blit(layer, (0, 0))


class Charts:
    """The three curves of the last 30 simulated minutes (hidden by default)."""

    ROWS = [("queue", "chart_queue", (96, 165, 250)), ("waiting", "chart_waiting", AMBER), ("belt", "chart_belt", (190, 130, 240))]

    def __init__(self, scene: Scene, fonts, L: dict):
        self.scene, self.fonts, self.L = scene, fonts, L
        # fixed y scale per chart (max over the whole run), so the charts do not rescale while playing
        self.ymax = {k: max(int(scene.series[k].max()), 1) for k, _, _ in self.ROWS}

    @staticmethod
    def window_start(t: float) -> float:
        """The charts show 30 minutes: from T+0 until then, then the last 30 minutes."""
        return max(0.0, t - WINDOW_S)

    def draw(self, surf, fr: Frame):
        z = self.scene.layout.zones["airside"]
        box = pygame.Rect(z.right - 600, z.y + 12, 584, 352)
        plate = pygame.Surface(box.size, pygame.SRCALPHA)
        pygame.draw.rect(plate, (*PANEL, 242), plate.get_rect(), border_radius=12)
        surf.blit(plate, box)
        now = {"waiting": fr.counters["pax"]["waiting"], "belt": fr.counters["bags"]["on_belt"],
               "queue": sum(1 for p in fr.pax if p.kind == "queue")}
        x, w, h, y = box.x + 20, box.w - 40, 62, box.y + 10
        g, lo = self.scene.series_t, self.window_start(fr.t)
        sel = (g >= lo) & (g <= fr.t)
        for key, label, color in self.ROWS:
            blit_text(surf, self.fonts, self.L[label], (x, y + 4), 24, SOFT)
            blit_text(surf, self.fonts, str(now[key]), (x + w, y), 32, color, True, "topright")
            y += 40
            pts = [(x + (tt - lo) / WINDOW_S * w, y + h - min(v / self.ymax[key], 1) * h)
                   for tt, v in [*zip(g[sel], self.scene.series[key][sel]), (fr.t, now[key])]]
            if len(pts) >= 2:
                pygame.draw.polygon(surf, mix(PANEL, color, 0.28), [(pts[0][0], y + h), *pts, (pts[-1][0], y + h)])
                pygame.draw.lines(surf, color, False, pts, 3)
            pygame.draw.line(surf, BORDER, (x, y + h), (x + w, y + h), 2)
            y += h + 10


class Hud:
    """The top bar of the single view: clock, caption, three large counters."""

    H = 104

    def __init__(self, scene: Scene, fonts, L: dict, title: str):
        self.scene, self.fonts, self.L, self.title = scene, fonts, L, title
        self.moments = key_moments(scene, L)
        self.charts = Charts(scene, fonts, L)

    def draw(self, surf, fr: Frame, speed: float, paused: bool):
        f, L, W = self.fonts, self.L, surf.get_width()
        pygame.draw.rect(surf, BG, (0, 0, W, self.H))
        blit_text(surf, f, short_clock(fr.t), (28, 6), 62, TEXT, True)
        blit_text(surf, f, L["clock_sub"], (30, 70), 24, SOFT)
        blit_text(surf, f, L["paused"] if paused else f"×{speed:.0f}", (222, 28), 28, AMBER if paused else TITLE, paused)

        pax, bags = fr.counters["pax"]["waiting"], fr.counters["bags"]["on_belt"]
        longest = max((p.wait_s for p in fr.pax if p.kind == "wait"), default=0)
        wait = f"{number(self.scene.mean_wait(fr.t), self.scene.lang)} min"
        x = W - 24
        for value, label, w, icon in ((wait, L["n_wait"], 230, None), (str(bags), L["n_bags"], 270, "bag"),
                                      (str(pax), L["n_pax"], 260, longest)):
            cx = x - w / 2
            blit_text(surf, f, value, (cx, 4), 58, TEXT, True, "midtop")
            blit_text(surf, f, label, (cx, 70), 24, SOFT, anchor="midtop")
            pygame.draw.line(surf, BORDER, (x - w - 8, 16), (x - w - 8, self.H - 16), 2)
            x -= w + 16
        caption_or_title(surf, f, pygame.Rect(330, 18, x - 330 - 20, 66), caption_at(self.moments, fr.t, speed), self.title, 38)
        bar = pygame.Rect(0, self.H - 5, W, 5)
        pygame.draw.rect(surf, BORDER, bar)
        bar.width = int(W * min(max(fr.t, 0) / max(self.scene.end_time, 1), 1))
        pygame.draw.rect(surf, FLIGHT[0], bar)

    def draw_debug(self, surf, fr: Frame, fps: float, frame_ms: float, mouse: tuple):
        f = self.fonts
        for x in range(0, surf.get_width(), 100):
            pygame.draw.line(surf, (60, 60, 90), (x, 0), (x, surf.get_height()), 1)
        for y in range(0, surf.get_height(), 100):
            pygame.draw.line(surf, (60, 60, 90), (0, y), (surf.get_width(), y), 1)
        lines = [f"{self.L['fps']} {fps:5.1f}   ({frame_ms:4.1f} ms)   t = {fr.t:8.1f} s",
                 f"pax {len(fr.pax)}   bags {len(fr.bags)}   carts {len(fr.carts)}   mouse {mouse[0]:.0f}, {mouse[1]:.0f}"]
        for j, line in enumerate(lines):
            tag(surf, f, line, (16, surf.get_height() - 84 + 38 * j), 24, (190, 242, 100), (0, 0, 0), "topleft", False)
