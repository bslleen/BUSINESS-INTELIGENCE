"""Drawing (pygame) of one airport: the map behind, then everything that moves.

The map is drawn once (twice too large, then reduced, for smooth edges). People,
bags and vehicles are cached icons (viz/sprites.py) placed where
viz/interpolate.py says. One colour rule: a passenger who waits for a bag goes
from yellow to red, one who has it is green, everyone else is grey.
"""

from __future__ import annotations

import math

import numpy as np
import pygame
from scipy.ndimage import gaussian_filter

from .interpolate import Frame, Scene
from .labels import labels
from .sprites import Sprites, mix

# Dark panels around the map (also used by the cards)
BG = (15, 23, 42)
PANEL = (20, 29, 50)
BORDER = (51, 65, 92)
TITLE = (148, 163, 184)
TEXT = (241, 245, 249)
SOFT = (190, 202, 220)
MUTED = (120, 136, 160)
AMBER = (245, 158, 11)
RED = (239, 68, 68)
GREEN = (34, 197, 94)
GOLD = (250, 204, 21)

# The airport
FLIGHT = [(37, 118, 230), (147, 51, 180), (13, 148, 136), (146, 84, 40)]
ASPHALT, ROAD, PAINT = (62, 68, 79), (84, 91, 104), (214, 219, 226)
WALL, WALL_EDGE = (30, 36, 48), (12, 16, 24)
FLOOR, TILE, PASSPORT_FLOOR = (240, 238, 231), (229, 226, 217), (222, 231, 241)
INK = (30, 41, 59)
STEEL, SLAT, SLAT_LINE = (176, 184, 196), (52, 58, 68), (92, 100, 113)
BAG_ROUTE, PAX_ROUTE = (249, 115, 22), (14, 116, 190)
PAX = (100, 112, 132)
PAX_DONE = (22, 150, 70)
WAIT_SCALE = [(250, 200, 30), (245, 130, 20), (215, 25, 35)]    # 0, 10, 20 min and more
WAIT_FULL_S = 1200.0
HEAT = (220, 60, 20)           # one hue, intensity = density
DIM = 0.22                     # share of colour kept by the other flights when one is highlighted

SIZE = (1920, 1080)
MIN_TEXT = 24                  # px on the 1920 x 1080 picture: 18 px or more in a window 1440 px wide


def wait_color(seconds: float, steps: int = 24):
    u = round(min(max(seconds / WAIT_FULL_S, 0.0), 1.0) * steps) / steps * 2
    return mix(WAIT_SCALE[0], WAIT_SCALE[1], u) if u <= 1 else mix(WAIT_SCALE[1], WAIT_SCALE[2], u - 1)


class Fonts:
    """Text of the picture. Refuses anything under 24 px."""

    def __init__(self):
        self._cache, self._text = {}, {}

    def get(self, size: int, bold: bool = False) -> pygame.font.Font:
        if size < MIN_TEXT:
            raise ValueError(f"text of {size} px on the picture (minimum {MIN_TEXT} px)")
        key = (size, bold)
        if key not in self._cache:            # Arial has a real bold file; Helvetica Neue's bold is synthetic (jagged)
            self._cache[key] = pygame.font.SysFont("arial,liberationsans,dejavusans", size, bold=bold)
        return self._cache[key]

    def render(self, text: str, size: int, color, bold: bool = False) -> pygame.Surface:
        key = (text, size, color, bold)
        if key not in self._text:
            if len(self._text) > 4000:
                self._text.clear()
            self._text[key] = self.get(size, bold).render(text, True, color)
        return self._text[key]


def blit_text(surf, fonts, text, pos, size=MIN_TEXT, color=TEXT, bold=False, anchor="topleft"):
    img = fonts.render(text, size, color, bold)
    rect = img.get_rect(**{anchor: (int(pos[0]), int(pos[1]))})
    surf.blit(img, rect)
    return rect


def fit_text(surf, fonts, text, pos, size, color, max_w, bold=False, anchor="topleft"):
    """Draw text, reducing its size (never below 24 px) until it fits max_w."""
    while size > MIN_TEXT and fonts.render(text, size, color, bold).get_width() > max_w:
        size -= 1
    return blit_text(surf, fonts, text, pos, size, color, bold, anchor)


def tag(surf, fonts, text, pos, size=MIN_TEXT, color=TEXT, fill=(15, 23, 42), anchor="center", bold=True, pad=(12, 5),
        alpha=255, edge=None):
    """Text on a rounded plate: readable over anything."""
    img = fonts.render(text, size, color, bold)
    w, h = img.get_width() + 2 * pad[0], img.get_height() + 2 * pad[1]
    r = pygame.Rect(0, 0, w, h)
    setattr(r, anchor, (int(pos[0]), int(pos[1])))
    plate = pygame.Surface((w, h), pygame.SRCALPHA)
    pygame.draw.rect(plate, (*fill, alpha), plate.get_rect(), border_radius=min(10, h // 2))
    if edge:
        pygame.draw.rect(plate, edge, plate.get_rect(), 2, border_radius=min(10, h // 2))
    plate.blit(img, pad)
    surf.blit(plate, r)
    return r


def step_title(surf, fonts, n: int, text: str, pos, color=TEXT, disc=GOLD, size=30, anchor="left"):
    """A numbered zone title: ① Avion."""
    img = fonts.render(text, size, color, True)
    d = size + 10
    x = pos[0] - (0 if anchor == "left" else (d + 10 + img.get_width()) / 2)
    y = pos[1]
    pygame.draw.circle(surf, (15, 23, 42), (x + d / 2, y), d / 2 + 2)
    pygame.draw.circle(surf, disc, (x + d / 2, y), d / 2)
    blit_text(surf, fonts, str(n), (x + d / 2 + 1, y + 1), max(size - 2, MIN_TEXT), (15, 23, 42), True, "center")
    return surf.blit(img, (x + d + 10, y - img.get_height() / 2))


def arrow(surf, color, a, b, width=4.0, head=16.0):
    """A straight arrow from a to b."""
    ang = math.atan2(b[1] - a[1], b[0] - a[0])
    ca, sa = math.cos(ang), math.sin(ang)
    nx, ny, w = -sa, ca, width / 2
    bx, by = b[0] - head * ca, b[1] - head * sa
    pts = [(a[0] + nx * w, a[1] + ny * w), (bx + nx * w, by + ny * w), (bx + nx * head * .62, by + ny * head * .62), b,
           (bx - nx * head * .62, by - ny * head * .62), (bx - nx * w, by - ny * w), (a[0] - nx * w, a[1] - ny * w)]
    pygame.draw.polygon(surf, color, pts)


class Renderer:
    def __init__(self, scene: Scene, fonts: Fonts | None = None):
        self.scene, self.lay = scene, scene.layout
        self.k = self.lay.k
        self.rect = pygame.Rect(*self.lay.rect.tuple())
        self.L = labels(scene.lang)
        self.fonts = fonts or Fonts()
        self.sprites = Sprites(self.k)
        self.flight_hl: int | None = None
        self.selected: int | None = None
        self.heatmap = False
        self.background = self._draw_background()
        self._gates = {c: self._gate(c) for c in self.lay.stadium}

    # ------------------------------------------------------------------ the map

    def _draw_background(self) -> pygame.Surface:
        z = 2                                                              # oversampling of the map
        lay, k, R = self.lay, self.k, self.lay.rect
        surf = pygame.Surface((int(R.w * z), int(R.h * z)))
        P = lambda x, y: ((x - R.x) * z, (y - R.y) * z)
        box = lambda r: pygame.Rect(*P(r.x, r.y), r.w * z, r.h * z)
        rect = lambda col, x, y, w, h, rad=0, wd=0: pygame.draw.rect(surf, col, pygame.Rect(*P(x, y), w * z, h * z),
                                                                     int(wd * z), border_radius=int(rad * z))
        line = lambda col, a, b, w=1.0: pygame.draw.line(surf, col, P(*a), P(*b), max(int(w * z), 1))

        # floors
        surf.fill(ASPHALT)
        hall, pp = lay.zones["hall"], lay.zones["passport"]
        pygame.draw.rect(surf, FLOOR, box(hall))
        step = 54 * k
        for n in range(1, int(hall.w / step) + 1):
            line(TILE, (hall.x + n * step, hall.y), (hall.x + n * step, hall.bottom))
        for n in range(1, int(hall.h / step) + 1):
            line(TILE, (hall.x, hall.y + n * step), (hall.right, hall.y + n * step))
        pygame.draw.rect(surf, PASSPORT_FLOOR, box(pp))

        self._draw_roads(rect, line)
        self._draw_stands(rect, line)

        # corridors, from the aircraft door to the passport control
        for f in self.scene.flights:
            pts, w = lay.corridor[f["id"]], 38 * k
            for grow, col in ((5 * k, (112, 128, 150)), (0, (205, 224, 242))):
                for a, b in zip(pts, pts[1:]):
                    x0, x1 = sorted((a[0], b[0]))
                    y0, y1 = sorted((a[1], b[1]))
                    if b is pts[-1]:
                        y1 = lay.wall_top
                    rect(col, x0 - w / 2 - grow, y0 - w / 2 * (a is not pts[0] or a[1] > b[1]) - grow, x1 - x0 + w + 2 * grow,
                         y1 - y0 + w * (y1 == y0) + 2 * grow + w / 2 * (y1 != y0), 4 * k)

        # the wall, with its openings
        w = lay.zones["wall"]
        pygame.draw.rect(surf, WALL, box(w))
        rect(WALL_EDGE, w.x, w.y, w.w, 3)
        rect((70, 80, 98), w.x, w.bottom - 4, w.w, 4)
        rect((198, 196, 188), w.x, w.bottom, w.w, 7 * k)                   # its shadow on the floor
        for f in self.scene.flights:
            x = lay.corridor[f["id"]][-1][0]
            rect((205, 224, 242), x - 19 * k, w.y - 2, 38 * k, w.h + 2 + 7 * k)

        # passport control: ropes between the rows of the queue, counters, partition
        for r in range(min(lay.queue_rows, max(self._queue_rows_used(), 2))):
            y = lay.queue_bottom - r * lay.row_gap + lay.row_gap / 2
            line((150, 172, 198), (lay.queue_left - 10 * k, y), (lay.queue_right + 10 * k, y), 1.5)
        for bx, by in lay.booth_desk:
            rect((120, 84, 52), bx - 17 * k, by - 21 * k, 12 * k, 42 * k, 3 * k)     # counter
            rect((186, 138, 92), bx - 17 * k, by - 21 * k, 6 * k, 42 * k, 3 * k)
            rect((71, 85, 105), bx - 5 * k, by - 21 * k, 30 * k, 42 * k, 4 * k)      # cabin
            rect((148, 197, 233), bx - 5 * k, by - 18 * k, 4 * k, 36 * k)            # window

        # exit: right wall with an open door
        ex, ey = lay.exit_door
        rect(WALL, R.right - 10, hall.y, 10, hall.h)
        half = 46 * k
        rect((187, 247, 208), R.right - 60 * k, ey - half, 60 * k, R.bottom - 5 * k - ey + half, 6 * k)
        rect(PAX_DONE, R.right - 60 * k, ey - half, 62 * k, R.bottom - 5 * k - ey + half, 6 * k, 4 * k)

        # short conveyors through the wall, then the belts
        for cid, st in lay.stadium.items():
            (x, y0), (_, y1) = lay.feeder(cid)
            b = lay.belt_w
            rect((120, 130, 146), x - b / 2 - 5 * k, y0 - 16 * k, b + 10 * k, y1 - y0 + 16 * k, 3)
            rect(SLAT, x - b / 2, y0 - 14 * k, b, y1 - y0 + 14 * k)
            n = 400
            pts = [st.at_distance(st.perimeter * j / n) for j in range(n)]
            ring = lambda d: [P(px + nx * d, py + ny * d) for px, py, _, (nx, ny) in pts]
            shadow = [(a + 3 * k * z, c + 6 * k * z) for a, c in ring(b / 2 + 7 * k)]
            pygame.draw.polygon(surf, (205, 203, 195), shadow)
            pygame.draw.polygon(surf, (120, 130, 146), ring(b / 2 + 7 * k))
            pygame.draw.polygon(surf, STEEL, ring(b / 2 + 5.5 * k))
            pygame.draw.polygon(surf, SLAT, ring(b / 2))
            pygame.draw.polygon(surf, STEEL, ring(-b / 2))
            pygame.draw.polygon(surf, (120, 130, 146), ring(-b / 2 - 5 * k))
            pygame.draw.polygon(surf, (226, 230, 236), ring(-b / 2 - 6.5 * k))

        self._draw_routes(lambda col, a, b, w, h: arrow(surf, col, P(*a), P(*b), w * z, h * z))
        surf = pygame.transform.smoothscale(surf, (int(R.w), int(R.h))).convert()
        full = pygame.Surface(SIZE)
        full.blit(surf, (R.x, R.y))
        self._static_labels(full)
        return full.subsurface(self.rect)

    def _queue_rows_used(self) -> int:
        return math.ceil(self.scene.series["queue"].max() / self.lay.slots_per_row)

    def _draw_roads(self, rect, line):
        """Marked road between the aircraft and the bag entrances."""
        lay, k = self.lay, self.k
        top, bottom = lay.lane_back - 24 * k, lay.lane_out + 24 * k
        for f in self.scene.flights:
            st = lay.stand[f["id"]]
            xs = [lay.road[(f["id"], j)].p[:, 0] for j in range(lay.carts_per_flight)]
            x0, x1 = min(x.min() for x in xs) - 26 * k, max(x.max() for x in xs) + 26 * k
            b0, b1 = min(st["bays"]) - 24 * k, max(st["bays"]) + 24 * k
            y_bay = lay.lane_back - 165 * k
            rect(ROAD, b0, y_bay, b1 - b0, bottom - y_bay, 6 * k)
            rect(ROAD, x0, top, x1 - x0, bottom - top, 10 * k)
            mid = (lay.lane_out + lay.lane_back) / 2
            x = x0 + 14 * k
            while x < x1 - 20 * k:                                          # centre line
                line((250, 204, 21), (x, mid), (x + 18 * k, mid), 2.5 * k)
                x += 34 * k
            line(PAINT, (x0 + 8 * k, bottom - 3 * k), (x1 - 8 * k, bottom - 3 * k), 2 * k)
            for j in range(lay.carts_per_flight + 1):                       # parking bays
                xb = b0 + (b1 - b0) * j / lay.carts_per_flight
                line(PAINT, (xb, y_bay), (xb, top - 4 * k), 2 * k)

    def _draw_stands(self, rect, line):
        lay, k = self.lay, self.k
        for f in self.scene.flights:
            st = lay.stand[f["id"]]
            d, cy = st["dir"], st["cy"]
            a, b = st["nose"] - d * 16 * k, st["nose"] + d * (st["length"] - 4)
            line((250, 204, 21), (a, cy), (b, cy), 3 * k)                    # lead-in line and stop mark
            line((250, 204, 21), (a, cy - 22 * k), (a, cy + 22 * k), 3 * k)

    def _draw_routes(self, draw):
        """Arrows painted on the ground: orange for the bags, blue for the passengers."""
        lay, k = self.lay, self.k
        short = lambda col, x, y, dx, dy, n=30: draw(col, (x - dx * n * k / 2, y - dy * n * k / 2),
                                                     (x + dx * n * k / 2, y + dy * n * k / 2), 7 * k, 17 * k)
        for f in self.scene.flights:
            path = lay.road[(f["id"], 0)]
            a, b = path.p[-1][0] - 0, lay.stand[f["id"]]["bays"][0]
            s = 1 if a > b else -1
            n = max(int(abs(a - b) / (120 * k)), 1)
            for j in range(n):
                short(BAG_ROUTE, b + s * (70 * k + (abs(a - b) - 100 * k) * (j + 0.5) / n), lay.lane_out, s, 0, 40)
            pts = lay.corridor[f["id"]]
            for p, q in zip(pts, pts[1:]):
                length = math.dist(p, q)
                dx, dy = (q[0] - p[0]) / length, (q[1] - p[1]) / length
                m = max(int(length / (190 * k)), 1)
                for j in range(m):
                    u = (j + 0.5) / m
                    short(PAX_ROUTE, p[0] + (q[0] - p[0]) * u, p[1] + (q[1] - p[1]) * u, dx, dy)
        if not lay.compact:
            x, y = lay.corridor[self.scene.flights[0]["id"]][-1]
            short(PAX_ROUTE, x, y + 90, 0, 1, 44)
        for n, (cid, st) in enumerate(lay.stadium.items()):
            x0, x1, top, low = lay._lanes(cid)
            if n == 0:
                for y in (st.cy - 34 * k, st.cy + 34 * k):
                    short(PAX_ROUTE, (lay.passport_exit_x + x0) / 2 + 8 * k, y, 1, 0, 44)
            m = 3 if not lay.compact else 2
            for j in range(m):
                short(PAX_ROUTE, st.cx + (j - (m - 1) / 2) * st.half_w * 0.9, low + 6 * k, 1, 0, 44)
        ex, ey = lay.exit_door
        short(PAX_DONE, ex - 34 * k, ey, 1, 0, 44)

    # ---- text of the map

    def _static_labels(self, surf):
        L, lay, f, k = self.L, self.lay, self.fonts, self.k
        R, compact = lay.rect, lay.compact
        size = 30 if not compact else 24
        hall, w = lay.zones["hall"], lay.zones["wall"]

        # names of the two halves, on the ground
        one = not lay.two
        if not compact:
            many = lay.carts_per_flight > 4                                  # the bays need the room: ③ goes up, beside ②
            blit_text(surf, f, L["airside"], (R.right - 40, R.y + 26) if one else (R.cx + 240 * many, R.y + 62), 44, (150, 158, 172), True,
                      "topright" if one else "midtop")
        else:
            a, b = lay.corridor[self.scene.flights[0]["id"]][-1][0] + 20 * k, next(iter(lay.entrance_x.values())) - lay.belt_w
            r = blit_text(surf, f, L["airside"], ((a + b) / 2 + 12, w.y + w.h / 2), 24, (190, 198, 210), True, "center")
            pygame.draw.polygon(surf, (190, 198, 210), [(r.x - 26, w.y + 23), (r.x - 8, w.y + 23), (r.x - 17, w.y + 9)])
        x = lay.zones["passport"].right + 30 * lay.two if not compact and len(lay.stadium) == 1 else next(iter(lay.entrance_x.values())) + lay.belt_w / 2
        blit_text(surf, f, L["hall"], (x + 18 * k, hall.y + 12), 34 if not compact else 24, (128, 124, 112), True)

        # ① Avion  ② Déchargement  ③ Transport
        st = lay.stand[self.scene.flights[0]["id"]]
        x_bays = st["bays"][0] - 22 * k
        e = next(iter(lay.entrance_x.values()))
        if not (compact and lay.two):
            y = R.y + (34 * max(k, .8) if one else 84)                       # with two flights, below the corridor
            step_title(surf, f, 1, L["z1"], (st["nose"] + 10 * k, y), size=size)
            step_title(surf, f, 2, L["z2"], (x_bays - 10 * k, y), size=size)
            if lay.two and lay.carts_per_flight > 4:
                step_title(surf, f, 3, L["z3"], (st["bays"][-1] + 50, y), size=size)
            else:
                step_title(surf, f, 3, L["z3"], (max(x_bays + 180 * k, st["bays"][-1] + 36 * k), lay.lane_back - 52 * k), size=size)
        else:                                                                 # two aircraft in a half screen
            y = R.y + 60
            for n, key in ((1, "z1"), (2, "z2"), (3, "z3")):
                step_title(surf, f, n, L[key], (R.cx, y + (n - 1) * 36), size=size, anchor="center")
        # ⑤ ⑥ in the hall, ④ inside the first belt (see _belt_label)
        c_in = lay.corridor[self.scene.flights[0]["id"]][-1][0] + 32 * k
        step_title(surf, f, 5, L["z5"] if not compact else L["z5_short"], (c_in, hall.y + 34 * max(k, .85)), INK, size=size)
        ex, ey = lay.exit_door
        # drawn over the people, like a sign hanging from the ceiling
        self._exit_sign = pygame.Surface((170, 46) if not compact else (92, 70), pygame.SRCALPHA)
        surf, full = self._exit_sign, surf
        r = pygame.Rect(0, 0, *((170, 46) if not compact else (92, 70)))
        self._exit_pos = (R.right - 6 - r.w, ey - 54 * k - r.h)
        pygame.draw.rect(surf, PAX_DONE, r, border_radius=6)
        pygame.draw.rect(surf, (255, 255, 255), r, 2, border_radius=6)
        if compact:                                                          # the number above the word
            step_title(surf, f, 6, "", (r.centerx + 5, r.y + 21), size=24, anchor="center")
            blit_text(surf, f, L["z6"], (r.centerx, r.bottom - 17), 24, (255, 255, 255), True, "center")
        else:
            step_title(surf, f, 6, L["z6"], (r.x + 8, r.centery), (255, 255, 255), size=26)

        surf = full

        # the sign above each bag entrance
        for n, (cid, x) in enumerate(lay.entrance_x.items()):
            left = x + lay.belt_w / 2 + 16 * k
            room = (list(lay.entrance_x.values()) + [R.right])[n + 1] - left - 40 * k
            for text in (L["bags_in"], L["bags_in_short"]):
                if f.render(text, 24, GOLD, True).get_width() + 34 < room:
                    r = blit_text(surf, f, text, (left + 26, w.y + w.h / 2), 26 if not compact else 24, GOLD, True, "midleft")
                    y = r.centery
                    pygame.draw.polygon(surf, GOLD, [(left + 18, y - 9), (left + 18, y + 9), (left + 2, y)])
                    break

    def _gate(self, cid: str):
        """Top of the opening in the wall: hides the conveyor, so that bags really go through."""
        lay, k = self.lay, self.k
        w = lay.belt_w + 18 * k
        s = pygame.Surface((int(w), int(lay.zones["wall"].h * 0.55)), pygame.SRCALPHA)
        s.fill((*WALL, 255))
        pygame.draw.rect(s, GOLD, s.get_rect(), max(int(3 * k), 2))
        return s, lay.entrance_x[cid] - w / 2

    # ------------------------------------------------------------------ what moves

    def _c(self, col, flight: int, ground=(170, 172, 172)):
        """Colour of an entity, dimmed when another flight is highlighted."""
        if self.flight_hl is None or flight == self.flight_hl:
            return col
        return mix(ground, col, DIM)

    @staticmethod
    def _put(surf, img, x, y, alpha=1.0):
        if alpha < 1:
            img = img.copy()
            img.set_alpha(int(255 * max(alpha, 0)))
        surf.blit(img, (round(x - img.get_width() / 2), round(y - img.get_height() / 2)))

    def _slats(self, surf, t):
        """Slats scrolling at the real speed of the belt."""
        k, b = self.k, self.lay.belt_w
        for cid, st in self.lay.stadium.items():
            v = st.speed_mps / st.belt_length_m * st.perimeter
            n = round(st.perimeter / (15 * k))
            gap = st.perimeter / n
            off = t * v % gap
            for j in range(n):
                x, y, _, (nx, ny) = st.at_distance(j * gap + off)
                pygame.draw.aaline(surf, SLAT_LINE, (x - nx * b / 2, y - ny * b / 2), (x + nx * b / 2, y + ny * b / 2))
            (x, y0), (_, y1) = self.lay.feeder(cid)
            y = y0 - 14 * k + t * 12 % gap
            while y < y1 - b / 2:
                pygame.draw.line(surf, SLAT_LINE, (x - b / 2 + 1, y), (x + b / 2 - 2, y))
                y += gap

    def _aircraft(self, surf, fi, fr: Frame):
        fl = self.scene.flights[fi]
        st, k = self.lay.stand[fl["id"]], self.k
        cx = st["nose"] + st["dir"] * st["length"] / 2
        if not fr.flights_visible[fi]:
            mins = (self.scene.f_on_blocks[fi] - fr.t) / 60
            if st["size"] > 0.9:
                tag(surf, self.fonts, self.L["arrives"].format(flight=fl["id"], t=math.ceil(mins)), (cx, st["cy"]),
                    fill=ASPHALT)
            else:
                tag(surf, self.fonts, f"{fl['id']}", (cx, st["cy"] - 18), fill=ASPHALT)
                tag(surf, self.fonts, self.L["arrives_in"].format(t=math.ceil(mins)), (cx, st["cy"] + 18), fill=ASPHALT)
            return
        col = self._c(FLIGHT[fi % 4], fi, ASPHALT)
        img = self.sprites.aircraft(st["length"], st["span"], st["body"], col, st["dir"] < 0, fr.holds_open[fi])
        self._put(surf, img, cx, st["cy"])
        tag(surf, self.fonts, fl["id"], (cx + st["dir"] * st["length"] * 0.02, st["cy"]), color=(255, 255, 255), fill=FLIGHT[fi % 4],
            pad=(8, 0))
        if fr.holds_open[fi]:                                               # conveyor ramp, from the hold to the ground
            (x0, y0), (x1, y1) = st["hold_door"], st["pile"]
            dx, dy = x1 - x0, y1 - y0
            n = math.hypot(dx, dy)
            ux, uy, w = -dy / n, dx / n, 12 * k
            quad = [(x0 + ux * w, y0 + uy * w), (x1 + ux * w, y1 + uy * w), (x1 - ux * w, y1 - uy * w), (x0 - ux * w, y0 - uy * w)]
            pygame.draw.polygon(surf, SLAT, quad)
            for j in range(9):
                u = (j / 9 + fr.t * 0.05) % 1
                px, py = x0 + dx * u, y0 + dy * u
                pygame.draw.aaline(surf, SLAT_LINE, (px + ux * w, py + uy * w), (px - ux * w, py - uy * w))
            pygame.draw.lines(surf, GOLD, False, quad[:2], max(int(3 * k), 2))
            pygame.draw.lines(surf, GOLD, False, quad[2:], max(int(3 * k), 2))

    def _cart(self, surf, c):
        col = self._c(FLIGHT[c.flight % 4], c.flight, ASPHALT)
        for x, y, a in reversed(c.wagons):
            self._put(surf, self.sprites.wagon(col, a), x, y)
        self._put(surf, self.sprites.tractor(col, c.angle), c.x, c.y)

    def _bag(self, surf, b):
        col = self._c(FLIGHT[b.flight % 4], b.flight)
        pulled = b.place == "owner"
        img = self.sprites.suitcase(col, b.priority and self._c(1, b.flight, 0) == 1 if self.flight_hl is None else b.priority,
                                    b.angle if b.place in ("belt", "cart", "feeder") else 0.0, pulled, b.place == "cart")
        self._put(surf, img, b.x, b.y, b.alpha)

    def pax_color(self, p):
        return {"wait": wait_color(p.wait_s), "leave": PAX_DONE}.get(p.kind, PAX)

    def _heatmap(self, surf, fr: Frame):
        """Crowd density around the belts: Gaussian kernel per waiting passenger on a coarse
        grid, one hue whose opacity grows with density (sequential encoding)."""
        hall, cell = self.lay.zones["hall"], 10
        gw, gh = int(hall.w // cell), int(hall.h // cell)
        pts = [(p.x, p.y) for p in fr.pax if p.kind == "wait" and (self.flight_hl is None or p.flight == self.flight_hl)]
        if not pts:
            return
        grid, xy = np.zeros((gw, gh), dtype=np.float32), np.array(pts)
        np.add.at(grid, (np.clip(((xy[:, 0] - hall.x) // cell).astype(int), 0, gw - 1),
                         np.clip(((xy[:, 1] - hall.y) // cell).astype(int), 0, gh - 1)), 1.0)
        sigma = 4.0 * self.k
        dens = gaussian_filter(grid, sigma) * (2 * np.pi * sigma ** 2)      # 1 isolated person -> peak 1
        alpha = np.clip(dens / 5.0, 0, 1) ** 0.8 * 190                     # 5 people close together -> full
        small = pygame.Surface((gw, gh), pygame.SRCALPHA)
        small.fill((*HEAT, 255))
        pygame.surfarray.pixels_alpha(small)[:] = alpha.astype(np.uint8)
        surf.blit(pygame.transform.smoothscale(small, (gw * cell, gh * cell)), (hall.x, hall.y))

    def _gates_front(self, surf, fr: Frame):
        """Lintel and rubber flaps, over the bags; the flaps move when a bag goes through."""
        lay, k = self.lay, self.k
        wall = lay.zones["wall"]
        for cid, (img, x0) in self._gates.items():
            surf.blit(img, (x0, wall.y))
            x, y0, y1 = lay.entrance_x[cid], wall.y + wall.h * 0.5, wall.bottom + 15 * k
            near = min((abs(b.y - y1) for b in fr.bags if b.place == "feeder" and abs(b.x - x) < 5), default=99)
            push = max(0.0, 1 - near / (30 * k))
            n, w = 6, lay.belt_w + 8 * k
            for j in range(n):
                a = x - w / 2 + w * j / n
                lift = push * (10 + 4 * math.sin(j * 2.2)) * k
                pts = [(a + 1, y0), (a + w / n - 1, y0), (a + w / n - 1 + lift * .25, y1 + lift), (a + 1 + lift * .25, y1 + lift)]
                pygame.draw.polygon(surf, (17, 20, 26) if j % 2 else (40, 45, 54), pts)

    # ---- words next to what they describe

    def _belt_label(self, surf, cid, st, n, cap):
        """Inside the loop: which belt, how full, and what the colours of the people mean."""
        f, L, full, compact = self.fonts, self.L, n >= cap, self.lay.compact
        one = len(self.lay.stadium) == 1
        size = 34 if not compact else 24
        inner = st.half_h - self.lay.belt_w
        y = st.cy - inner + (36 if not compact else 24)
        name = L["z4"] if one else L["belt"].format(n=cid)
        step_title(surf, f, 4, name, (st.cx, y), INK, size=size, anchor="center")
        y += 40 if not compact else 32
        text = (L["belt_full"] if full and st.half_w > 130 else L["full"] if full else
                L["on_belt_1" if n == 1 else "on_belt_n"] if st.half_w > 130 else "{n} / {cap}").format(n=n, cap=cap)
        blit_text(surf, f, text, (st.cx, y), 26 if not compact else 24, (200, 24, 30) if full else INK, full, "center")
        scale = lambda j, x, yy: self._put(surf, self.sprites.person(wait_color(WAIT_FULL_S * j / 4)), x, yy)
        if st.half_w < 170:                                                # narrow belt: the scale is a small column
            for j in (0, 2, 4):
                y += 38
                scale(j, st.cx - 46, y)
                blit_text(surf, f, f"{5 * j} min", (st.cx - 26, y), 24, INK, anchor="midleft")
        elif compact or st.half_w < 400:
            for j in range(5):
                scale(j, st.cx + (j - 2) * 26, y + 36)
            blit_text(surf, f, "0 min", (st.cx - 72, y + 36), 24, INK, anchor="midright")
            blit_text(surf, f, "20 min", (st.cx + 72, y + 36), 24, INK, anchor="midleft")
            blit_text(surf, f, L["wait_time"], (st.cx, y + 68), 24, INK, anchor="center")
        else:                                                              # colour scale: people from yellow to red
            y += 48
            m = 5
            gap = 34 * self.k
            left = st.cx - (m - 1) / 2 * gap
            for j in range(m):
                self._put(surf, self.sprites.person(wait_color(WAIT_FULL_S * j / (m - 1))), left + j * gap, y)
            blit_text(surf, f, L["just_arrived"], (left - 24 * self.k, y), 24, INK, anchor="midright")
            blit_text(surf, f, L["long_wait"], (left + (m - 1) * gap + 24 * self.k, y), 24, INK, anchor="midleft")

    def _counts(self, surf, fr: Frame):
        """How many bags are in the hold, on the carts and waiting for the belt."""
        L, lay, k = self.L, self.lay, self.k
        for fi, fl in enumerate(self.scene.flights):
            if fr.flights_visible[fi] and fr.hold_left[fi] and not lay.compact:
                st = lay.stand[fl["id"]]
                tag(surf, self.fonts, L["hold_n"].format(n=fr.hold_left[fi]),
                    (st["nose"] + st["dir"] * 0.86 * st["length"], st["cy"] - 92), fill=ASPHALT, alpha=235)
        if not lay.compact:
            for c in fr.carts:
                if c.load and c.moving and c.wagons[0][1] > lay.lane_out - 12:
                    x, y, _ = c.wagons[0]
                    tag(surf, self.fonts, L["bags_n"].format(n=c.load), (x, y - 44), fill=(15, 23, 42), alpha=220)
        for cid, n in fr.hall_waiting.items():
            if n >= 4:
                _, y = lay.feeder(cid)[0]
                x = (lay.hall_pile(cid, 0)[0] + lay.hall_pile(cid, 7)[0]) / 2
                if lay.pile_aside(cid):                                     # below it, not over the aircraft
                    tag(surf, self.fonts, L["pile_n"].format(n=n), (x, y + 24), fill=(15, 23, 42), alpha=220)
                    continue
                rows = (min(n, lay.HALL_PILE_MAX) - 1) // 8
                tag(surf, self.fonts, L["pile_n" if not lay.compact else "pile_short"].format(n=n),
                    (x, y - (86 + rows * 17) * k - 14), fill=(15, 23, 42), alpha=220)

    def _longest_wait(self, surf, fr: Frame):
        """In words, above the reddest passenger: « attend depuis 12 min »."""
        waiting = [p for p in fr.pax if p.kind == "wait" and (self.flight_hl is None or p.flight == self.flight_hl)]
        p = max(waiting, key=lambda p: p.wait_s, default=None)
        if p is None or p.wait_s < 60:
            return
        k, f = self.k, self.fonts
        text = self.L["waits_for"].format(n=int(p.wait_s // 60))
        col = wait_color(p.wait_s)
        dark = p.wait_s < 840
        w, h = f.render(text, 26 if not self.lay.compact else 24, TEXT, True).get_size()
        w, h = w + 24, h + 12
        R, hall = self.lay.rect, self.lay.zones["hall"]
        st = next(s for s in self.lay.stadium.values() if abs(p.x - s.cx) <= s.half_w + self.lay.lane)
        above = p.y < st.cy + st.half_h * 0.6
        x = min(max(p.x - w / 2, self.lay.zones["passport"].x + 6), R.right - w - 16)
        y = p.y - 26 * k - 14 - h if above else p.y + 24 * k + 12
        y = min(max(y, hall.y + 4), hall.bottom - h - 4)
        box = pygame.Rect(x, y, w, h)
        sign = pygame.Rect(self._exit_pos, self._exit_sign.get_size())
        if box.colliderect(sign):
            box.right = max(sign.left - 8, int(p.x) + 24)
        ty = box.bottom - 1 if above else box.top + 1
        pygame.draw.polygon(surf, (255, 255, 255), [(p.x - 13, ty), (p.x + 13, ty), (p.x, p.y + (-17 if above else 17) * k)])
        pygame.draw.rect(surf, (255, 255, 255), box.inflate(6, 6), border_radius=11)
        pygame.draw.polygon(surf, col, [(p.x - 9, ty), (p.x + 9, ty), (p.x, p.y + (-20 if above else 20) * k)])
        pygame.draw.rect(surf, col, box, border_radius=9)
        blit_text(surf, f, text, box.center, 26 if not self.lay.compact else 24, INK if dark else (255, 255, 255), True, "center")

    # ---- a clicked passenger

    TIP_W, TIP_LINE = 560, 30

    def _tooltip_place(self) -> tuple[float, float]:
        """On the airside, at the right: it never covers a belt or a passenger who waits."""
        z = self.lay.zones["airside"]
        return z.right - self.TIP_W - 20, z.y + 12

    def _selection(self, surf, fr: Frame):
        i, k = self.selected, self.k
        me = next((p for p in fr.pax if p.index == i), None)
        for b in (b for b in fr.bags if b.owner == i):
            if me is not None:
                pygame.draw.line(surf, PAX_ROUTE, (me.x, me.y), (b.x, b.y), 3)
            pygame.draw.circle(surf, PAX_ROUTE, (b.x, b.y), 22 * k, 4)
        if me is not None:
            pygame.draw.circle(surf, PAX_ROUTE, (me.x, me.y), 26 * k, 5)
        self._tooltip(surf, fr, me)

    def _tooltip(self, surf, fr: Frame, me):
        from .hud import fmt_clock

        sc, i, f, L = self.scene, self.selected, self.fonts, self.L
        info = [L["bag_1" if sc.p_nbags[i] == 1 else "bags_n"].format(n=int(sc.p_nbags[i])) if sc.p_nbags[i] else L["no_bags"]]
        if any(p["id"] == sc.p_ids[i] and p["priority"] for p in sc.trace.meta["passengers"]):
            info.append(L["priority_pax"])
        rows = sc.timeline(i)
        w, h = self.TIP_W, 54 + self.TIP_LINE * len(rows)
        x, y = self._tooltip_place()
        if me is not None:
            pygame.draw.aaline(surf, PAX_ROUTE, (me.x, me.y), (x + 20, y + h))
        box = pygame.Surface((w, h), pygame.SRCALPHA)
        pygame.draw.rect(box, (10, 16, 30, 240), box.get_rect(), border_radius=10)
        surf.blit(box, (x, y))
        blit_text(surf, f, f"{sc.p_ids[i]} · {sc.flights[sc.p_flight[i]]['id']} · " + " · ".join(info), (x + 16, y + 10), 26, TEXT, True)
        yy = y + 46
        for t, what, detail in rows:
            done = t <= fr.t
            col = TEXT if done else MUTED
            blit_text(surf, f, fmt_clock(t)[2:], (x + 16, yy), 24, SOFT if done else MUTED)
            pygame.draw.circle(surf, GREEN if done else MUTED, (x + 134, yy + 14), 6, 0 if done else 2)
            r = blit_text(surf, f, what, (x + 152, yy), 24, col)
            if detail and r.right + 14 + f.render(detail, 24, col).get_width() < x + w - 8:
                blit_text(surf, f, detail, (r.right + 14, yy), 24, AMBER if "manqu" in detail or "missed" in detail else MUTED)
            yy += self.TIP_LINE

    # ------------------------------------------------------------------ one frame

    def draw(self, surf, fr: Frame):
        surf.set_clip(self.rect)
        surf.blit(self.background, self.rect)
        if self.heatmap:
            self._heatmap(surf, fr)
        self._slats(surf, fr.t)
        for fi in range(len(self.scene.flights)):
            self._aircraft(surf, fi, fr)
        for c in fr.carts:
            self._cart(surf, c)
        mine = [b for b in fr.bags if b.place == "owner"]
        for b in fr.bags:
            if b.place != "owner":
                self._bag(surf, b)
        self._gates_front(surf, fr)
        for x, y in fr.agents:
            self._put(surf, self.sprites.person((234, 88, 12), vest=True), x, y)
        for x, y, _ in fr.loaders:
            self._put(surf, self.sprites.person((234, 88, 12), vest=True), x, y)
        for x, y in self.lay.booth_desk:
            self._put(surf, self.sprites.person((30, 64, 120)), x + 11 * self.k, y)
        for cid, st in self.lay.stadium.items():
            cap = next(c["capacity_bags"] for c in self.scene.carousels if str(c["id"]) == cid)
            self._belt_label(surf, cid, st, fr.belt_load.get(cid, 0), cap)
        for b in mine:
            self._bag(surf, b)
        for p in sorted(fr.pax, key=lambda p: (p.kind == "wait", p.wait_s)):              # the longest waits on top
            self._put(surf, self.sprites.person(self._c(self.pax_color(p), p.flight)), p.x, p.y, p.alpha)
        surf.blit(self._exit_sign, self._exit_pos)
        self._counts(surf, fr)
        self._longest_wait(surf, fr)
        if self.selected is not None:
            self._selection(surf, fr)
        surf.set_clip(None)
