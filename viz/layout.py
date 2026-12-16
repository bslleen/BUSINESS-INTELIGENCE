"""Screen geometry of the replay: an airport seen from above (PLAN.md §6.1).

    top     CÔTÉ PISTE          aircraft -> hold -> carts on the road -> bag entrance
    ------- thick wall, with one opening per carousel (rubber flaps) -------------------
    bottom  HALL DES BAGAGES    passport control -> around the belt -> exit door

Everything is placed inside one rectangle of the 1920 x 1080 picture: the whole
map (``FULL``), or one half of the split screen (``HALVES``), where everything
is smaller. The carousel is a rounded rectangle whose perimeter is mapped
linearly to the belt length L, so a bag at belt position x metres is drawn at
exactly x / L of the perimeter (PLAN.md §4.3).

Belt position 0 is where the short conveyor that comes through the wall meets
the loop. The loop itself stays in the hall: passengers stand all around it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

W, H = 1920, 1080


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

    @property
    def cx(self):
        return self.x + self.w / 2

    def tuple(self):
        return (self.x, self.y, self.w, self.h)


FULL = Rect(0, 104, 1920, 976)                                       # under the top bar
HALVES = (Rect(0, 66, 952, 854), Rect(968, 66, 952, 854))            # split screen: between titles and KPI strip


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


def rounded(points, r: float, n: int = 7) -> Polyline:
    """A polyline whose corners are replaced by smooth curves of radius about r."""
    p = [np.asarray(q, dtype=float) for q in points]
    out = [p[0]]
    for a, b, c in zip(p, p[1:], p[2:]):
        u, v = a - b, c - b
        lu, lv = np.hypot(*u), np.hypot(*v)
        if lu < 1e-6 or lv < 1e-6:
            continue
        cut = min(r, lu / 2, lv / 2)
        start, end = b + u / lu * cut, b + v / lv * cut
        for s in np.linspace(0, 1, n):
            out.append((1 - s) ** 2 * start + 2 * s * (1 - s) * b + s ** 2 * end)
    out.append(p[-1])
    return Polyline(out)


def smoothstep(u: float) -> float:
    """Ease in-out on [0, 1]."""
    u = min(max(u, 0.0), 1.0)
    return u * u * (3 - 2 * u)


@dataclass
class Stadium:
    """A carousel: a rounded rectangle (an oval when ``side`` is 0), seen from above.

    Belt position 0 is on the top straight, ``entry`` pixels right of its middle;
    bags then move right, down, left and up (clockwise on screen)."""

    cx: float
    cy: float
    r: float
    straight: float                  # length of the top and bottom straights
    belt_length_m: float
    speed_mps: float
    side: float = 0.0                # length of the left and right straights
    entry: float = 0.0

    @property
    def perimeter(self) -> float:
        return 2 * self.straight + 2 * self.side + 2 * math.pi * self.r

    @property
    def half_w(self) -> float:
        return self.straight / 2 + self.r

    @property
    def half_h(self) -> float:
        return self.side / 2 + self.r

    def at_distance(self, d: float) -> tuple[float, float, float, tuple[float, float]]:
        """Point, tangent angle and outward normal at arc length d (pixels) from the loading point."""
        S, V, r, q = self.straight, self.side, self.r, math.pi * self.r / 2
        x0, x1, y0, y1 = self.cx - S / 2, self.cx + S / 2, self.cy - V / 2, self.cy + V / 2
        d = (d + S / 2 + self.entry) % self.perimeter            # now from the left end of the top straight
        # (length of the straight, its start, direction, outward normal, centre of the next corner)
        for length, (sx, sy), (dx, dy), (nx, ny), (kx, ky) in (
                (S, (x0, y0 - r), (1, 0), (0, -1), (x1, y0)), (V, (x1 + r, y0), (0, 1), (1, 0), (x1, y1)),
                (S, (x1, y1 + r), (-1, 0), (0, 1), (x0, y1)), (V, (x0 - r, y1), (0, -1), (-1, 0), (x0, y0))):
            if d < length:
                return sx + dx * d, sy + dy * d, math.atan2(dy, dx), (float(nx), float(ny))
            d -= length
            if d < q:
                phi = math.atan2(ny, nx) + d / r
                c, s = math.cos(phi), math.sin(phi)
                return kx + r * c, ky + r * s, phi + math.pi / 2, (c, s)
            d -= q
        return self.cx - S / 2, y0 - r, 0.0, (0.0, -1.0)         # d = perimeter, up to rounding

    def at_belt_position(self, x_m: float):
        return self.at_distance(x_m / self.belt_length_m * self.perimeter)

    @property
    def loading_point(self) -> tuple[float, float]:
        return self.cx + self.entry, self.cy - self.half_h


@dataclass
class Layout:
    flights: list[dict]
    carousels: list[dict]
    booths: int
    carts_per_flight: int
    rect: Rect = FULL
    crowd: int = 0                                               # longest passport queue of the run
    zones: dict = field(default_factory=dict)

    HALL_PILE_MAX = 40          # bags drawn in the pile; the rest is shown as a number

    def __post_init__(self):
        R = self.rect
        self.compact = R.w < 1200
        self.k = 0.68 if self.compact else 1.0                   # size of the icons
        self.two = len(self.flights) > 1
        if self.compact and self.two:
            self.HALL_PILE_MAX = 24                              # less room between the aircraft and the road
        self.wall_top = R.y + (330 if self.compact else 382)
        self.wall_bottom = self.wall_top + (34 if self.compact else 42)
        pw = 290 if self.compact else 500
        self.zones = {
            "airside": Rect(R.x, R.y, R.w, self.wall_top - R.y),
            "wall": Rect(R.x, self.wall_top, R.w, self.wall_bottom - self.wall_top),
            "hall": Rect(R.x, self.wall_bottom, R.w, R.bottom - self.wall_bottom),
            "passport": Rect(R.x, self.wall_bottom, pw, R.bottom - self.wall_bottom),
        }
        self._hall()
        self._stands()
        self._passport()
        self._roads()

    # ----- airside: one stand per flight, left then right (mirrored) ---------

    def _stands(self):
        R, k, n = self.rect, self.k, len(self.flights)
        rows = (n + 1) // 2
        size = (1.0 if not self.compact else 0.66 if self.two else 0.8) / rows
        length, span = 420 * size, 300 * size
        self.stand = {}
        for i, f in enumerate(self.flights):
            left = i % 2 == 0
            m = (lambda x: x) if left else (lambda x: 2 * R.cx - x)          # mirror
            nose = R.x + (66 if self.two else 44) * (0.8 if self.compact else 1)
            cy = R.y + (62 if self.two else 70) * (0.85 if self.compact else 1) + span / 2 + (i // 2) * (span + 20)
            body = 46 * size
            hold = (nose + 0.73 * length, cy + body / 2)
            pile = (hold[0] + 6 * k, hold[1] + 78 * max(size, 0.75))
            x_bay = nose + length + 34 * k + (i // 2) * 150 * k
            self.stand[f["id"]] = {
                "nose": m(nose), "dir": 1 if left else -1, "cy": cy, "length": length, "span": span, "body": body, "size": size,
                "pax_door": (m(nose + 0.17 * length), cy + (body / 2 if left else -body / 2)),
                "hold_door": (m(hold[0]), hold[1]),
                "pile": (m(pile[0]), pile[1]),
                "bays": [m(x_bay + j * 46 * k) for j in range(self.carts_per_flight)],
            }

    # ----- passport control: snake queue + a column of booths ---------------

    def _passport(self):
        z, k = self.zones["passport"], self.k
        self.slot_gap, self.row_gap = 24 * k, 28 * k
        booth_x = z.right - (112 if not self.compact else 66)
        self.queue_left = z.x + (44 if not self.compact else 34)
        self.queue_right = booth_x - 72 * k
        self.queue_bottom = z.bottom - 26 * k
        while True:                                              # a long queue stands closer together
            self.queue_rows = int((self.queue_bottom - (z.y + 74 * max(k, 0.85))) // self.row_gap) + 1
            self.slots_per_row = int((self.queue_right - self.queue_left) // self.slot_gap) + 1
            if self.queue_rows * self.slots_per_row >= self.crowd or self.slot_gap < 8:
                break
            self.slot_gap, self.row_gap = self.slot_gap * 0.95, self.row_gap * 0.95
        top, bottom = z.y + 84 * max(k, 0.85), z.bottom - 44 * k
        ys = np.linspace(top, bottom, self.booths) if self.booths > 1 else [(top + bottom) / 2]
        self.booth_desk = [(booth_x, float(y)) for y in ys]
        self.booth_pax = [(booth_x - 36 * k, float(y)) for y in ys]
        self.passport_exit_x = z.right - 24 * k
        # corridors: aircraft door -> passport control
        self.corridor = {}
        for i, f in enumerate(self.flights):
            dx, dy = self.stand[f["id"]]["pax_door"]
            if i % 2 == 0:
                pts = [(dx, dy), (dx, z.y + 12 * k)]
            else:                                                # along the top edge, then down the left one
                y, x = self.rect.y + 24 * k + 2, self.rect.x + 24 * k + 2
                pts = [(dx, dy), (dx, y), (x, y), (x, z.y + 12 * k)]
            self.corridor[f["id"]] = pts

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

    # ----- baggage hall: carousels, bag entrances, exit ---------------------

    def _hall(self):
        z, n, k = self.zones["hall"], len(self.carousels), self.k
        x0, x1 = self.zones["passport"].right, self.rect.right - (84 if not self.compact else 40)
        each = (x1 - x0) / n
        tight = self.compact and n > 1
        self.ring = [26 * k + 14 * k, 64 * k, 88 * k] if not tight else [27, 42, 57]     # rows of waiting passengers
        self.lane = 112 * k if not tight else 68                                        # walking lane around the belt
        self.belt_w = (40 if not tight else 34) * k
        self.stadium, self.entrance_x = {}, {}
        for i, c in enumerate(self.carousels):
            cx = x0 + each * (i + 0.5)
            room = each - 2 * self.lane - 8
            r = min(room / 2, (z.h - 2 * self.lane - 60 * k) / 2, 116 * (1 if not self.compact else 0.9))
            if tight:
                r = min(r, 62)
            straight = min(max(room - 2 * r, 0), 6.5 * r)
            side = max(z.h - 2 * self.lane - 2 * r - (66 if tight else 1e9), 0)
            if n > 1:                                                          # each flight's entrance is on its own side
                entry = straight / 2 * (0.5 if i == 0 else 1)
            elif self.two:
                entry = self.rect.cx + (20 if self.compact else 60) - cx       # between the two aircraft
            else:
                entry = straight * 0.2
            entry = min(max(entry, -straight / 2), straight / 2)
            cy = z.bottom - self.lane - (r + side / 2) - 26 * k
            cid = str(c["id"])
            self.stadium[cid] = Stadium(cx, cy, r, straight, c["length_m"], c["speed_mps"], side, entry)
            self.entrance_x[cid] = cx + entry
        self.walk_y = z.bottom - 26 * k                                        # the lane below the belts
        self.exit_door = (self.rect.right - 4, self.walk_y - 8 * k)

    def feeder(self, carousel: str) -> tuple[tuple[float, float], tuple[float, float]]:
        """The short conveyor through the wall: from the loaders to belt position 0."""
        x, y = self.stadium[carousel].loading_point
        return (x, self.wall_top - 58 * self.k), (x, y)

    def belt_spot(self, carousel: str, x_m: float, row: int = 0) -> tuple[float, float]:
        """Where a passenger at belt position x_m waits: just outside the belt, in the first free row."""
        x, y, _, (nx, ny) = self.stadium[carousel].at_belt_position(x_m)
        off = self.ring[min(row, len(self.ring) - 1)]
        x, y = x + nx * off, y + ny * off
        e, clear = self.entrance_x[carousel], self.belt_w / 2 + 15 * self.k
        if y < self.stadium[carousel].cy and abs(x - e) < clear:               # nobody stands on the conveyor
            x = e + (clear if x > e else -clear)
        return x, y

    def hall_pile(self, carousel: str, n: int) -> tuple[float, float]:
        """Bags that wait to be put on the belt: rows of 8 behind the loaders, on the airside."""
        (x, y), _ = self.feeder(carousel)
        row, col = divmod(n, 8)
        if self.compact and not self.two:
            x += 64                                          # leaves room for the title « Transport »
        elif self.pile_aside(carousel):
            x, y, row = x + 180, y + 52, min(row, 3)
        return x + (col - 3.5) * 21 * self.k, y - 62 * self.k - row * 17 * self.k

    def pile_aside(self, carousel: str) -> bool:
        """The second belt's entrance is below the second aircraft: its pile goes under the nose."""
        return not self.compact and len(self.stadium) > 1 and carousel != next(iter(self.stadium))

    # ----- roads (carts) ----------------------------------------------------

    def _roads(self):
        k = self.k
        self.lane_out, self.lane_back = self.wall_top - 30 * k, self.wall_top - 74 * k
        self.road, self.road_back = {}, {}
        for i, f in enumerate(self.flights):
            st = self.stand[f["id"]]
            e = self.entrance_x.get(str(f.get("carousel", self.carousels[0]["id"])), next(iter(self.entrance_x.values())))
            for j, x in enumerate(st["bays"]):
                s = 1 if e > x else -1
                y = self.lane_back - 26 * k
                dock = e - s * (62 + 18 * (j % 2)) * k
                key = (f["id"], j)
                self.road[key] = rounded([(x, y), (x, self.lane_out), (dock, self.lane_out)], 30 * k)
                self.road_back[key] = rounded([(dock, self.lane_out), (dock, self.lane_back), (x, self.lane_back), (x, y)], 24 * k)

    # ----- walking routes ---------------------------------------------------

    def walk_to_queue(self, flight: str, slot: tuple[float, float]) -> Polyline:
        c = self.corridor[flight]
        y_in = c[-1][1] + 24 * self.k
        side = self.queue_left - 20 * self.k                  # down the queue's left edge, then join the tail
        above = slot[1] - self.row_gap / 2
        return Polyline([*c, (c[-1][0], y_in), (side, y_in), (side, above), (slot[0], above), slot])

    def _past_booth(self, booth: int) -> list:
        """From the booth, below the desk, to the open floor."""
        (px, py), half = self.booth_pax[booth], 24 * self.k
        return [(px, py), (px, py + half), (self.passport_exit_x, py + half)]

    def _lanes(self, carousel: str) -> tuple[float, float, float, float]:
        st = self.stadium[carousel]
        return (st.cx - st.half_w - self.lane, st.cx + st.half_w + self.lane, st.cy - st.half_h - self.lane, self.walk_y)

    def _around_belt(self, carousel: str, spot: tuple[float, float]) -> list:
        """Waypoints from the lane below the belt (left corner) to a spot, never across the belt or the feeder."""
        st = self.stadium[carousel]
        x0, x1, top, low = self._lanes(carousel)
        dx, dy = spot[0] - st.cx, spot[1] - st.cy
        if abs(dy) - st.side / 2 > max(abs(dx) - st.straight / 2, 0) * 0.8:                # above or below the belt
            if dy > 0:
                return [(spot[0], low), spot]
            if spot[0] < self.entrance_x[carousel]:
                return [(x0, low), (x0, top), (spot[0], top), spot]
            return [(x1, low), (x1, top), (spot[0], top), spot]
        x = x0 if dx < 0 else x1
        return [(x, low), (x, spot[1]), spot]

    def walk_to_belt(self, booth: int, spot: tuple[float, float], carousel: str) -> Polyline:
        around = self._around_belt(carousel, spot)
        start = self._past_booth(booth)
        x0 = self._lanes(carousel)[0]
        if around[0][0] == x0 and carousel == next(iter(self.stadium)):       # left side: no need to go down first
            return Polyline([*start, (x0, start[-1][1]), *around[1:]])
        return Polyline([*start, (self.passport_exit_x, self.walk_y), *around])

    def walk_to_exit(self, booth: int) -> Polyline:
        return Polyline([*self._past_booth(booth), (self.passport_exit_x, self.walk_y), (self.exit_door[0], self.walk_y)])

    def walk_out(self, spot: tuple[float, float], carousel: str) -> Polyline:
        """From the belt to the exit, around the loop (never across it)."""
        return Polyline([*reversed(self._around_belt(carousel, spot)), (self.exit_door[0], self.walk_y)])
