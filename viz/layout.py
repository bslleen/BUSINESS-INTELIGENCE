"""Screen geometry of the replay (1600 x 900, left to right = the flow, PLAN.md §6.1).

    APRON | SERVICE ROAD | PASSPORT CONTROL (top) + BAGGAGE HALL (bottom) | HUD

Everything that moves follows a path defined here: polylines (walking),
cubic Bézier curves (carts) and the carousel loop. The carousel is a
"stadium" (two straights + two half circles) whose perimeter is mapped
linearly to the belt length L, so a bag at belt position x metres is drawn at
exactly x / L of the perimeter (PLAN.md §4.3).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

W, H = 1600, 900
GAP = 10


@dataclass(frozen=True)
class Rect:
    x: float
    y: float
    w: float
    h: float

    @property
    def right(self):
        return self.x + self.w

    @property
    def bottom(self):
        return self.y + self.h

    def tuple(self):
        return (self.x, self.y, self.w, self.h)


class Polyline:
    """A path made of straight segments, parameterized by the fraction of its length."""

    def __init__(self, points):
        self.p = np.asarray(points, dtype=float)
        seg = np.diff(self.p, axis=0)
        self.seg_len = np.hypot(seg[:, 0], seg[:, 1])
        self.cum = np.concatenate([[0.0], np.cumsum(self.seg_len)])
        self.length = float(self.cum[-1])

    def point_at(self, u: float) -> tuple[float, float]:
        if self.length == 0:
            return float(self.p[0, 0]), float(self.p[0, 1])
        d = min(max(u, 0.0), 1.0) * self.length
        i = min(int(np.searchsorted(self.cum, d, side="right")) - 1, len(self.seg_len) - 1)
        f = (d - self.cum[i]) / self.seg_len[i] if self.seg_len[i] else 0.0
        a, b = self.p[i], self.p[i + 1]
        return float(a[0] + f * (b[0] - a[0])), float(a[1] + f * (b[1] - a[1]))

    def angle_at(self, u: float) -> float:
        if self.length == 0:
            return 0.0
        d = min(max(u, 0.0), 1.0) * self.length
        i = min(int(np.searchsorted(self.cum, d, side="right")) - 1, len(self.seg_len) - 1)
        a, b = self.p[i], self.p[i + 1]
        return math.atan2(b[1] - a[1], b[0] - a[0])


def bezier(p0, p1, p2, p3, n: int = 48) -> Polyline:
    t = np.linspace(0, 1, n)[:, None]
    pts = ((1 - t) ** 3) * np.array(p0) + 3 * ((1 - t) ** 2) * t * np.array(p1) \
        + 3 * (1 - t) * t ** 2 * np.array(p2) + t ** 3 * np.array(p3)
    return Polyline(pts)


def smoothstep(u: float) -> float:
    """Ease in-out on [0, 1]."""
    u = min(max(u, 0.0), 1.0)
    return u * u * (3 - 2 * u)


@dataclass
class Stadium:
    """A carousel drawn as a vertical stadium. Belt position 0 (loading point) is the
    bottom of the left straight; bags move up the left side, over the top, down the
    right side (clockwise on screen)."""

    cx: float
    cy: float
    r: float
    straight: float
    belt_length_m: float
    speed_mps: float

    @property
    def perimeter(self) -> float:
        return 2 * self.straight + 2 * math.pi * self.r

    def at_distance(self, d: float) -> tuple[float, float, float, tuple[float, float]]:
        """Point, tangent angle and outward normal at arc length d (pixels) from the loading point."""
        S, r, cx, cy = self.straight, self.r, self.cx, self.cy
        d = d % self.perimeter
        top, bot = cy - S / 2, cy + S / 2
        if d < S:                                    # left straight, going up
            return cx - r, bot - d, -math.pi / 2, (-1.0, 0.0)
        d -= S
        if d < math.pi * r:                          # top half circle, left to right
            phi = math.pi + d / r
            return cx + r * math.cos(phi), top + r * math.sin(phi), phi + math.pi / 2, (math.cos(phi), math.sin(phi))
        d -= math.pi * r
        if d < S:                                    # right straight, going down
            return cx + r, top + d, math.pi / 2, (1.0, 0.0)
        d -= S
        phi = d / r                                  # bottom half circle, right to left
        return cx + r * math.cos(phi), bot + r * math.sin(phi), phi + math.pi / 2, (math.cos(phi), math.sin(phi))

    def at_belt_position(self, x_m: float):
        return self.at_distance(x_m / self.belt_length_m * self.perimeter)

    @property
    def loading_point(self) -> tuple[float, float]:
        return self.cx - self.r, self.cy + self.straight / 2


@dataclass
class Layout:
    flights: list[dict]
    carousels: list[dict]
    booths: int
    carts_per_flight: int
    zones: dict = field(default_factory=dict)

    def __post_init__(self):
        top, bottom = 16, H - 16
        self.zones = {
            "apron": Rect(16, top, 340, bottom - top),
            "road": Rect(16 + 340 + GAP, top, 180, bottom - top),
        }
        tx = self.zones["road"].right + GAP
        self.zones["passport"] = Rect(tx, top, 1296 - tx, 300)
        self.zones["hall"] = Rect(tx, top + 300 + GAP, 1296 - tx, bottom - top - 300 - GAP)
        self.zones["hud"] = Rect(1296 + GAP, top, W - 16 - 1296 - GAP, bottom - top)
        self._stands()
        self._passport()
        self._hall()
        self._roads()

    # ----- apron: one stand per flight --------------------------------------

    def _stands(self):
        a = self.zones["apron"]
        n = len(self.flights)
        self.stand = {}
        for i, f in enumerate(self.flights):
            cy = a.y + 40 + (a.h - 40) * (i + 0.5) / n
            scale = 1.05 if n == 1 else 0.82
            cx = a.x + 128
            hold_door = (cx + 20 * scale, cy + 62 * scale)
            self.stand[f["id"]] = {
                "center": (cx, cy), "scale": scale,
                "pax_door": (cx - 20 * scale, cy - 78 * scale),
                "hold_door": hold_door,
                "pile": (hold_door[0] + 40, hold_door[1] - 4),
                "carts": [(a.right - 52, cy - 10 + k * 34) for k in range(self.carts_per_flight)],
                "label": (cx, cy - 150 * scale),
            }
        self.walkway_y = a.y + 46

    # ----- passport control: snake queue + a column of booths ---------------

    def _passport(self):
        z = self.zones["passport"]
        self.entrance = (z.x + 6, self.walkway_y)
        self.queue_left, self.queue_right = z.x + 40, z.x + 470
        self.queue_bottom, self.row_gap, self.slot_gap = z.bottom - 22, 16.5, 12.5
        self.queue_rows = int((self.queue_bottom - (z.y + 52)) // self.row_gap) + 1
        self.slots_per_row = int((self.queue_right - self.queue_left) // self.slot_gap) + 1
        booth_x = z.x + 560
        ys = np.linspace(z.y + 62, z.bottom - 24, self.booths) if self.booths > 1 else [z.y + z.h / 2]
        self.booth_desk = [(booth_x, float(y)) for y in ys]
        self.booth_pax = [(booth_x - 22, float(y)) for y in ys]
        self.booth_out = [(booth_x + 40, float(y)) for y in ys]
        self.passport_exit_x = z.right - 40

    def queue_slot(self, rank: int) -> tuple[float, float]:
        """Position of the rank-th passenger in the queue (0 = head, next to the booths).
        Rows fill from the bottom up and alternate direction (snake)."""
        rank = max(rank, 0)
        row, col = divmod(rank, self.slots_per_row)
        row = min(row, self.queue_rows - 1)                  # overflow piles up in the last row
        y = self.queue_bottom - row * self.row_gap
        row_left = self.queue_right - (self.slots_per_row - 1) * self.slot_gap   # where even rows end
        x = self.queue_right - col * self.slot_gap if row % 2 == 0 else row_left + col * self.slot_gap
        return x, y

    # ----- baggage hall: carousels, dock, exit ------------------------------

    def _hall(self):
        z = self.zones["hall"]
        n = len(self.carousels)
        cy = z.y + z.h / 2 + 10
        if n == 1:
            xs = [z.x + z.w * 0.52]
        else:
            xs = [z.x + z.w * (0.30 + 0.42 * i / (n - 1)) for i in range(n)]
        self.stadium = {}
        r, straight = (72, 228) if n == 1 else (58, 176)
        for c, x in zip(self.carousels, xs):
            self.stadium[str(c["id"])] = Stadium(x, cy, r, straight, c["length_m"], c["speed_mps"])
        self.hall_entry = (self.passport_exit_x, z.y + 4)
        self.exit_door = (z.right - 6, z.bottom - 40)
        self.dock = (z.x + 22, z.bottom - 70)

    def belt_spot(self, carousel: str, x_m: float, jitter: tuple[float, float]) -> tuple[float, float]:
        """Where a passenger standing at belt position x_m waits: just outside the belt."""
        st = self.stadium[carousel]
        x, y, _, (nx, ny) = st.at_belt_position(x_m)
        off = 17 + jitter[0]
        return x + nx * off - ny * jitter[1], y + ny * off + nx * jitter[1]

    HALL_PILE_MAX = 40          # bags drawn in the pile; the rest is shown as a number

    def hall_pile(self, carousel: str, k: int) -> tuple[float, float]:
        """Bags waiting in the hall: a neat 8 x 5 grid left of the loading point."""
        lx, ly = self.stadium[carousel].loading_point
        row, col = divmod(k, 8)
        return lx - 38 - col * 11, ly - 2 - row * 9

    def hall_pile_label(self, carousel: str) -> tuple[float, float]:
        lx, ly = self.stadium[carousel].loading_point
        return lx - 38 - 3.5 * 11, ly + 14

    # ----- roads (carts) ----------------------------------------------------

    def _roads(self):
        r = self.zones["road"]
        self.road = {}
        for f in self.flights:
            st = self.stand[f["id"]]
            fi = self.flights.index(f)
            for k, (sx, sy) in enumerate(st["carts"]):
                end = (self.dock[0] + 16 + 30 * fi, self.dock[1] - 30 * k)
                self.road[(f["id"], k)] = bezier((sx, sy), (r.x + 40, sy), (r.right - 20, end[1]), end)
        # walking paths shared by everyone
        self.walk_to_terminal_y = self.walkway_y

    def walk_to_queue(self, flight: str, slot: tuple[float, float]) -> Polyline:
        door = self.stand[flight]["pax_door"]
        side = self.queue_left - 18                       # walk down the queue's left edge, then join the tail
        above = slot[1] - self.row_gap / 2
        return Polyline([door, (door[0], self.walkway_y), self.entrance, (side, self.walkway_y),
                         (side, above), (slot[0], above), slot])

    def _past_booth(self, booth: int) -> list:
        """From the booth to the passport exit, passing just below the desk (not through it)."""
        px, py = self.booth_pax[booth]
        bx, by = self.booth_out[booth]
        ex, _ = self.hall_entry
        return [(px, py), (px, py + 15), (bx, py + 15), (ex, py + 15)]

    def _around_belt(self, carousel: str, spot: tuple[float, float]) -> list:
        """Waypoints from above the belts to a spot on the ring, staying outside the loop."""
        st = self.stadium[carousel]
        top = st.cy - st.straight / 2 - st.r - 34
        below = st.cy + st.straight / 2 + st.r + 34
        side_x = st.cx - st.r - 36 if spot[0] < st.cx else st.cx + st.r + 36
        if spot[1] < st.cy - st.straight / 2:                # top curve: come straight down
            return [(spot[0], top), spot]
        if spot[1] > st.cy + st.straight / 2:                # bottom curve: down the side, then up
            return [(side_x, top), (side_x, below), (spot[0], below), spot]
        return [(side_x, top), (side_x, spot[1]), spot]      # straights: down the side

    def walk_to_belt(self, booth: int, spot: tuple[float, float], carousel: str) -> Polyline:
        ex, ey = self.hall_entry
        st = self.stadium[carousel]
        top = st.cy - st.straight / 2 - st.r - 34
        return Polyline([*self._past_booth(booth), (ex, ey), (ex, top), *self._around_belt(carousel, spot)])

    def walk_to_exit(self, booth: int) -> Polyline:
        ex, ey = self.hall_entry
        return Polyline([*self._past_booth(booth), (ex, ey), self.exit_door])

    def walk_out(self, spot: tuple[float, float], carousel: str) -> Polyline:
        """From the belt to the exit, around the loop (never across it)."""
        st = self.stadium[carousel]
        below = st.cy + st.straight / 2 + st.r + 34
        side_x = st.cx - st.r - 36 if spot[0] < st.cx else st.cx + st.r + 36
        return Polyline([spot, (side_x, spot[1]), (side_x, below), (self.exit_door[0] - 20, below),
                         self.exit_door])
