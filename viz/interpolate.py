"""Where is every entity at simulated time t? Computed from the trace only.

Every position is a function of t (no state carried from frame to frame), so
the replay can be paused, sped up and rewound freely, and a screenshot at time
t is exact. The only optional exception is a light visual smoothing of queue
moves (``Scene.frame(t, dt)``), reset on every seek.

Bags on the belt use the analytic carousel formula (PLAN.md §4.3):
    x(t) = ((t - t0) * v) mod L
mapped onto the drawn loop, so they are where the model says, to the frame.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from baggage.trace import Trace

from .labels import one_decimal
from .layout import FULL, Layout, Polyline, Rect, smoothstep

# Visual only, in simulated seconds (the trace gives the instant, not the gesture)
PICK_S = 9.0                # a picked bag slides off the belt to its owner
EXIT_WALK_S = 70.0          # then the owner walks to the exit
FEED_S = 12.0               # a bag rides the short conveyor through the wall, until it is on the belt
RAMP_S = 9.0                # a bag comes down the ramp of the aircraft, until it is on the ground
LOAD_S = 6.0                # a bag goes from the ground to its wagon
WAGON_BAGS = 8              # bags drawn on each of the two wagons
INF = float("inf")


@dataclass
class PaxDraw:
    x: float
    y: float
    kind: str               # walk | queue | booth | wait | leave
    wait_s: float           # time already spent at the belt (for the colour gradient)
    alpha: float
    flight: int
    index: int
    heading: float = 0.0    # walking direction (rad)


@dataclass
class BagDraw:
    x: float
    y: float
    angle: float
    flight: int
    priority: bool
    on_belt: bool
    alpha: float = 1.0
    place: str = ""          # ramp | ground | cart | pile | feeder | belt | owner
    index: int = -1          # bag index in Scene.b_ids
    owner: int = -1          # passenger index of its owner


@dataclass
class CartDraw:
    x: float
    y: float
    angle: float
    load: int
    flight: int
    moving: bool
    wagons: list[tuple[float, float, float]] = field(default_factory=list)      # x, y, angle of each wagon


@dataclass
class Frame:
    t: float
    pax: list[PaxDraw] = field(default_factory=list)
    bags: list[BagDraw] = field(default_factory=list)
    carts: list[CartDraw] = field(default_factory=list)
    agents: list[tuple[float, float]] = field(default_factory=list)
    loaders: list[tuple[float, float, bool]] = field(default_factory=list)   # x, y, blocked
    flights_visible: list[bool] = field(default_factory=list)
    holds_open: list[bool] = field(default_factory=list)
    hold_left: list[int] = field(default_factory=list)
    belt_load: dict = field(default_factory=dict)          # carousel -> bags on belt
    hall_waiting: dict = field(default_factory=dict)       # carousel -> bags waiting in the hall
    ground_waiting: list[int] = field(default_factory=list)  # flight -> bags on the ground by the aircraft
    counters: dict = field(default_factory=dict)


def _times(events: pd.DataFrame, entity: str, names: list[str]) -> pd.DataFrame:
    ev = events[events["entity"] == entity]
    t = ev.pivot_table(index="id", columns="event", values="t", aggfunc="first").reindex(columns=names)
    return t


class Scene:
    def __init__(self, trace: Trace, rect: Rect = FULL):
        self.trace = trace
        meta = trace.meta
        cfg = meta["config"]
        self.lang = cfg.get("lang", "fr")
        self.end_time = float(meta["end_time_s"])
        self.flights = meta["layout"]["flights"]
        self.flight_index = {f["id"]: i for i, f in enumerate(self.flights)}
        self.carousels = meta["layout"]["carousels"]
        pax = trace.events[trace.events["entity"] == "pax"]
        change = pax["event"].map({"arrive_passport_queue": 1, "start_passport": -1}).fillna(0)
        self.layout = Layout(self.flights, self.carousels, cfg["passport"]["booths"], cfg["carts"]["count"], rect,
                             crowd=int(change.cumsum().max()))
        self.agents_per_flight = cfg["ramp"]["agents"]
        self.loaders_per_carousel = cfg["belt_loading"]["loaders"]
        ev = trace.events
        self._build_flights(ev)
        self._build_pax(ev)
        self._build_bags(ev)
        self._build_carts(ev)
        self._build_loaders(ev)
        self._smooth: dict[int, tuple[float, float]] = {}
        self._build_series(ev)

    # ------------------------------------------------------------------ build

    def _build_flights(self, ev):
        f = _times(ev, "flight", ["on_blocks", "door_open", "hold_empty"])
        self.f_on_blocks = np.array([f.loc[x["id"], "on_blocks"] if x["id"] in f.index else x["on_blocks_s"]
                                     for x in self.flights], dtype=float)
        self.f_door = np.array([f.loc[x["id"], "door_open"] if x["id"] in f.index else INF for x in self.flights])
        self.f_empty = np.array([f.loc[x["id"], "hold_empty"] if x["id"] in f.index else INF for x in self.flights])
        self.f_empty = np.nan_to_num(self.f_empty, nan=INF)
        self.f_door = np.nan_to_num(self.f_door, nan=INF)

    def _build_pax(self, ev):
        L = self.layout
        info = pd.DataFrame(self.trace.meta["passengers"]).set_index("id")
        names = ["deplaned", "arrive_passport_queue", "start_passport", "end_passport", "arrive_carousel", "exit"]
        t = _times(ev, "pax", names).reindex(info.index)
        booth = ev[(ev["entity"] == "pax") & (ev["event"] == "start_passport")].set_index("id")["ref"]
        self.p_ids = list(info.index)
        n = len(self.p_ids)
        self.p_idx = {pid: i for i, pid in enumerate(self.p_ids)}
        g = lambda c: np.nan_to_num(t[c].to_numpy(dtype=float), nan=INF)
        self.p_dep, self.p_q, self.p_start, self.p_end = g("deplaned"), g("arrive_passport_queue"), \
            g("start_passport"), g("end_passport")
        self.p_car, self.p_exit = g("arrive_carousel"), g("exit")
        self.p_flight = np.array([self.flight_index[f] for f in info["flight"]])
        self.p_nbags = info["n_bags"].to_numpy()
        self.p_carousel = [str(c) for c in info["carousel"]]
        self.p_booth = np.array([int(str(booth.get(pid, "K1"))[1:]) - 1 for pid in self.p_ids])
        self.p_spot = self._waiting_spots(info["belt_position_m"].to_numpy(dtype=float))
        # queue rank at the moment each passenger joins it -> the slot they walk to
        in_q_at = (self.p_q[None, :] < self.p_q[:, None]) & (self.p_start[None, :] > self.p_q[:, None])
        rank_at_arrival = in_q_at.sum(axis=1)
        self.p_path_in = [L.walk_to_queue(self.flights[self.p_flight[i]]["id"], L.queue_slot(int(rank_at_arrival[i])))
                          for i in range(n)]
        self.p_path_mid = [L.walk_to_belt(self.p_booth[i], self.p_spot[i], self.p_carousel[i]) if self.p_nbags[i] > 0
                           else L.walk_to_exit(self.p_booth[i]) for i in range(n)]
        self.p_path_out = [L.walk_out(self.p_spot[i], self.p_carousel[i]) if self.p_spot[i] else None
                           for i in range(n)]

    def _waiting_spots(self, belt_m: np.ndarray) -> list:
        """Everyone stands at their own belt position, in the first row where nobody is in the way."""
        L, spots, rows = self.layout, [None] * len(self.p_ids), {}
        for i in np.argsort(self.p_car, kind="stable"):
            if self.p_nbags[i] == 0:
                continue
            c = self.p_carousel[i]
            for row in range(len(L.ring)):
                spot = L.belt_spot(c, belt_m[i], row)
                if all(math.dist(spot, s) > 25 * L.k or self.p_exit[j] + PICK_S < self.p_car[i]
                       for j, s in rows.get(c, [])):
                    break
            spots[i] = spot
            rows.setdefault(c, []).append((i, spot))
        return spots

    def _build_bags(self, ev):
        info = pd.DataFrame(self.trace.meta["bags"])
        if info.empty:
            self.b_ids = []
            return
        info = info.set_index("id")
        names = ["unloaded", "on_cart", "cart_depart", "arrive_hall", "on_belt", "picked"]
        t = _times(ev, "bag", names).reindex(info.index)
        g = lambda c: np.nan_to_num(t[c].to_numpy(dtype=float), nan=INF)
        self.b_ids = list(info.index)
        self.b_unl, self.b_oncart, self.b_dep = g("unloaded"), g("on_cart"), g("cart_depart")
        self.b_hall, self.b_belt, self.b_pick = g("arrive_hall"), g("on_belt"), g("picked")
        self.b_flight = np.array([self.flight_index[f] for f in info["flight"]])
        self.b_prio = info["priority"].to_numpy(dtype=bool)
        self.b_owner = np.array([self.p_idx[o] for o in info["owner"]])
        cart = ev[(ev["entity"] == "bag") & (ev["event"] == "on_cart")].set_index("id")["ref"]
        belt = ev[(ev["entity"] == "bag") & (ev["event"] == "on_belt")].set_index("id")["ref"]
        self.b_cart = [cart.get(b, "") for b in self.b_ids]
        self.b_carousel = [str(belt.get(b, self.carousels[0]["id"])) for b in self.b_ids]
        # slot of each bag on its cart for that trip (order of loading)
        self.b_cart_slot = np.zeros(len(self.b_ids), dtype=int)
        for (c, dep), grp in pd.DataFrame({"cart": self.b_cart, "dep": self.b_dep,
                                           "on": self.b_oncart}).groupby(["cart", "dep"]):
            for k, i in enumerate(grp.sort_values("on").index):
                self.b_cart_slot[i] = k
        # rank among an owner's bags (to carry them side by side)
        self.b_owner_rank = np.zeros(len(self.b_ids), dtype=int)
        for _, grp in pd.Series(self.b_owner).groupby(self.b_owner):
            for k, i in enumerate(grp.index):
                self.b_owner_rank[i] = k
        st = self.layout.stadium
        self.b_speed = np.array([st[c].speed_mps for c in self.b_carousel])
        self.b_length = np.array([st[c].belt_length_m for c in self.b_carousel])

    def _build_carts(self, ev):
        ce = ev[ev["entity"] == "cart"]
        self.carts = []
        for cid, rows in ce.groupby("id", sort=False):
            flight = self.flight_index[rows["flight"].iloc[0]]
            k = int(cid.rsplit("-C", 1)[1]) - 1
            trips, cur = [], None
            for e, tt in zip(rows["event"], rows["t"]):
                if e == "depart_to_hall":
                    cur = [tt, INF, INF, INF]
                    trips.append(cur)
                elif e == "arrive_hall":
                    cur[1] = tt
                elif e == "depart_to_apron":
                    cur[2] = tt
                elif e == "arrive_apron":
                    cur[3] = tt
            self.carts.append({"id": cid, "flight": flight, "k": k, "trips": trips,
                               "path": self.layout.road[(self.flights[flight]["id"], k)],
                               "back": self.layout.road_back[(self.flights[flight]["id"], k)]})
        # carts that never moved are still drawn at their stand
        have = {(c["flight"], c["k"]) for c in self.carts}
        n_carts = self.trace.meta["config"]["carts"]["count"]
        for fi, f in enumerate(self.flights):
            for k in range(n_carts):
                if (fi, k) not in have:
                    self.carts.append({"id": f"{f['id']}-C{k + 1}", "flight": fi, "k": k, "trips": [],
                                       "path": self.layout.road[(f["id"], k)],
                                       "back": self.layout.road_back[(f["id"], k)]})
        self.cart_by_id = {c["id"]: c for c in self.carts}

    def _build_loaders(self, ev):
        le = ev[ev["entity"] == "loader"]
        self.blocks = {}
        for lid, rows in le.groupby("id"):
            starts = rows[rows["event"] == "block_start"]["t"].tolist()
            ends = rows[rows["event"] == "block_end"]["t"].tolist() + [INF] * 10
            self.blocks[lid] = list(zip(starts, ends))

    # ------------------------------------------------------------------ frame

    def cart_position(self, cart: dict, t: float) -> CartDraw:
        """The tractor and its two wagons, which follow it along the road."""
        path: Polyline = cart["path"]
        u, moving = 0.0, False
        for dep, arr, back, home in cart["trips"]:
            if dep <= t < arr:
                u, moving = smoothstep((t - dep) / (arr - dep)), True
            elif arr <= t < back:
                u = 1.0
            elif back <= t < home:
                path, moving = cart["back"], True
                u = smoothstep((t - back) / ((home if home < INF else back + 200) - back))
        k = self.layout.k
        d = u * path.length
        if path is cart["back"]:                                       # behind the dock, the train is still on the way in
            before, length = cart["path"], cart["path"].length
        else:
            before, length = None, 0.0

        def at(dist):
            if dist >= 0:
                return (*path.point_at(dist / path.length), path.angle_at(dist / path.length))
            if before is not None:
                return (*before.point_at((length + dist) / length), before.angle_at((length + dist) / length))
            x, y = path.point_at(0.0)
            return x, y + dist, math.pi / 2                            # parked: the train stands above the road, facing down

        x, y, ang = at(d)
        wagons = [at(d - (42 + 46 * j) * k) for j in range(2)]
        return CartDraw(x, y, ang, 0, cart["flight"], moving, wagons)

    def frame(self, t: float, dt: float | None = None) -> Frame:
        L = self.layout
        fr = Frame(t=t)
        n_f = len(self.flights)
        fr.flights_visible = [bool(t >= self.f_on_blocks[i]) for i in range(n_f)]
        fr.holds_open = [bool(self.f_door[i] <= t) for i in range(n_f)]

        # ---- passengers --------------------------------------------------
        in_q = (self.p_q <= t) & (t < self.p_start)
        q_idx = np.flatnonzero(in_q)
        rank = np.empty(len(self.p_ids), dtype=int)
        rank[q_idx[np.argsort(self.p_q[q_idx], kind="stable")]] = np.arange(len(q_idx))
        counts = dict.fromkeys(["deplaned", "in_passport", "walking", "waiting", "exited"], 0)
        for i in range(len(self.p_ids)):
            if t < self.p_dep[i]:
                continue
            counts["deplaned"] += 1
            f = int(self.p_flight[i])
            if t < self.p_q[i]:
                u = smoothstep((t - self.p_dep[i]) / (self.p_q[i] - self.p_dep[i]))
                x, y = self.p_path_in[i].point_at(u)
                kind, counts["walking"] = "walk", counts["walking"] + 1
            elif t < self.p_start[i]:
                x, y = L.queue_slot(int(rank[i]))
                kind, counts["in_passport"] = "queue", counts["in_passport"] + 1
            elif t < self.p_end[i]:
                x, y = L.booth_pax[self.p_booth[i]]
                kind, counts["in_passport"] = "booth", counts["in_passport"] + 1
            elif self.p_nbags[i] > 0 and t < self.p_car[i]:
                u = smoothstep((t - self.p_end[i]) / (self.p_car[i] - self.p_end[i]))
                x, y = self.p_path_mid[i].point_at(u)
                kind, counts["walking"] = "walk", counts["walking"] + 1
            elif self.p_nbags[i] > 0 and t < self.p_exit[i]:
                x, y = self.p_spot[i]
                kind, counts["waiting"] = "wait", counts["waiting"] + 1
                fr.pax.append(PaxDraw(x, y, kind, t - self.p_car[i], 1.0, f, i))
                continue
            elif self.p_nbags[i] == 0 and t < self.p_exit[i]:
                u = smoothstep((t - self.p_end[i]) / (self.p_exit[i] - self.p_end[i]))
                x, y = self.p_path_mid[i].point_at(u)
                kind, counts["walking"] = "walk", counts["walking"] + 1
            else:
                counts["exited"] += 1
                since = t - self.p_exit[i] - PICK_S
                if self.p_nbags[i] == 0 or since >= EXIT_WALK_S:
                    continue
                path, u = self.p_path_out[i], smoothstep(max(since, 0.0) / EXIT_WALK_S)
                x, y = path.point_at(u)
                fr.pax.append(PaxDraw(x, y, "leave", 0.0, min(1.0, (1 - u) / 0.03 + 0.2), f, i, path.angle_at(u)))
                continue
            if dt is not None and kind in ("queue", "booth"):
                px, py = self._smooth.get(i, (x, y))
                k = min(1.0, dt * 8.0)
                x, y = px + (x - px) * k, py + (y - py) * k
                self._smooth[i] = (x, y)
            else:
                self._smooth.pop(i, None)
            fr.pax.append(PaxDraw(x, y, kind, 0.0, 1.0, f, i))
        fr.counters["pax"] = counts
        pax_pos = {p.index: p for p in fr.pax}

        # ---- bags --------------------------------------------------------
        bag_counts = dict.fromkeys(["in_hold", "on_carts", "on_belt", "picked"], 0)
        hold_left = [0] * n_f
        ground_rank = [0] * n_f
        hall_rank: dict[str, int] = {}
        belt_load: dict[str, int] = {str(c["id"]): 0 for c in self.carousels}
        cart_pos = {c["id"]: self.cart_position(c, t) for c in self.carts}

        k = L.k

        def add(x, y, ang, place, alpha=1.0) -> None:
            fr.bags.append(BagDraw(x, y, ang, f, bool(self.b_prio[i]), place == "belt", alpha, place, i, int(self.b_owner[i])))

        def slide(a, b, u):
            u = smoothstep(u)
            return a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u

        for i in range(len(self.b_ids)):
            f = int(self.b_flight[i])
            st = L.stand[self.flights[f]["id"]]
            if t < self.b_unl[i]:
                hold_left[f] += 1
                bag_counts["in_hold"] += 1
                if t > self.b_unl[i] - RAMP_S:
                    add(*slide(st["hold_door"], st["pile"], (t - self.b_unl[i]) / RAMP_S + 1), 0.0, "ramp")
            elif t < self.b_oncart[i]:                                 # on the ground by the aircraft
                n = ground_rank[f]
                ground_rank[f] += 1
                bag_counts["on_carts"] += 1
                if n < 24:                                             # 4 x 6 grid
                    add(*self._ground(st, n), 0.0, "ground")
            elif t < self.b_hall[i]:                                   # on a cart
                cid = self.b_cart[i]
                cart_pos[cid].load += 1
                s = int(self.b_cart_slot[i])
                bag_counts["on_carts"] += 1
                if s >= 2 * WAGON_BAGS:                                # the wagons are full of icons; the label gives the total
                    continue
                cx, cy, ang = cart_pos[cid].wagons[s // WAGON_BAGS]
                col, row = s % WAGON_BAGS % 4, s % WAGON_BAGS // 4
                ox, oy = (-13.5 + col * 9) * k, (-6 + row * 12) * k
                ca, sa = math.cos(ang), math.sin(ang)
                x, y = cx + ox * ca - oy * sa, cy + ox * sa + oy * ca
                if t < self.b_oncart[i] + LOAD_S:
                    x, y = slide(st["pile"], (x, y), (t - self.b_oncart[i]) / LOAD_S)
                add(x, y, ang, "cart")
            elif t < self.b_belt[i]:                                   # waiting to be put on the belt
                c = self.b_carousel[i]
                bag_counts["on_carts"] += 1
                n = hall_rank.get(c, 0)
                hall_rank[c] = n + 1
                if t > self.b_belt[i] - FEED_S:                        # on the short conveyor, through the wall
                    (x0, y0), (x1, y1) = L.feeder(c)
                    u = (t - self.b_belt[i]) / FEED_S + 1
                    add(x0 + (x1 - x0) * u, y0 + (y1 - y0) * u, math.pi / 2, "feeder")
                elif n < L.HALL_PILE_MAX:
                    add(*L.hall_pile(c, n), 0.0, "pile")
            elif t < self.b_pick[i]:                                   # on the belt: exact analytic position
                c = self.b_carousel[i]
                x_m = ((t - self.b_belt[i]) * self.b_speed[i]) % self.b_length[i]
                x, y, ang, _ = L.stadium[c].at_belt_position(x_m)
                add(x, y, ang, "belt")
                belt_load[c] += 1
                bag_counts["on_belt"] += 1
            else:                                                      # with its owner
                bag_counts["picked"] += 1
                me = pax_pos.get(int(self.b_owner[i]))
                if me is None:
                    continue
                n = int(self.b_owner_rank[i])
                since = t - self.p_exit[me.index] - PICK_S
                if me.kind == "leave" and since > 0:                   # pulled behind
                    back = (20 + 15 * n) * k
                    side = abs(math.sin(me.heading)) * 17 * k          # to the side when walking up or down: the person stays visible
                    x, y = me.x - math.cos(me.heading) * back + side, me.y - math.sin(me.heading) * (back - 14 * k) + 7 * k
                else:
                    x, y = me.x + (17 + 13 * n) * k, me.y + 7 * k
                if t < self.b_pick[i] + PICK_S:
                    c = self.b_carousel[i]
                    x_m = ((self.b_pick[i] - self.b_belt[i]) * self.b_speed[i]) % self.b_length[i]
                    x, y = slide(L.stadium[c].at_belt_position(x_m)[:2], (x, y), (t - self.b_pick[i]) / PICK_S)
                add(x, y, 0.0, "owner", me.alpha)
        fr.counters["bags"] = bag_counts
        fr.hold_left = hold_left
        fr.belt_load = belt_load
        fr.hall_waiting = hall_rank
        fr.ground_waiting = ground_rank

        # ---- carts, agents, loaders --------------------------------------
        fr.carts = list(cart_pos.values())
        for fi, f in enumerate(self.flights):
            if not (self.f_door[fi] <= t < self.f_empty[fi]):
                continue
            st = L.stand[f["id"]]
            (px, py), bays = st["pile"], st["bays"]
            to = bays[0] - st["dir"] * 20 * k
            for a in range(self.agents_per_flight):                    # back and forth between the ramp and the carts
                u = 0.5 + 0.5 * math.sin(t * 0.25 + a * 2.1)
                fr.agents.append((px + (to - px) * u, py + (22 - 16 * (a % 4)) * k))
        for c in self.carousels:
            cid = str(c["id"])
            (x, y), _ = L.feeder(cid)
            for n in range(self.loaders_per_carousel):
                blocked = any(s <= t < e for s, e in self.blocks.get(f"L{cid}-{n + 1}", []))
                side = -1 if n % 2 == 0 else 1
                fr.loaders.append((x + side * 34 * k, y - 8 * k - (n // 2) * 30 * k, blocked))
        return fr

    def _ground(self, st: dict, n: int) -> tuple[float, float]:
        x, y = st["pile"]
        return x + st["dir"] * (n % 6) * 14 * self.layout.k, y + min(n // 6, 3) * 14 * self.layout.k

    # ------------------------------------------------------------------ series for the HUD charts

    SERIES_STEP_S = 10.0

    @staticmethod
    def _active(starts: np.ndarray, ends: np.ndarray, grid: np.ndarray) -> np.ndarray:
        """Number of entities with start <= t < end, at every t of the grid (exact)."""
        ok = np.isfinite(starts)
        s, e = np.sort(starts[ok]), np.sort(ends[ok])
        return np.searchsorted(s, grid, side="right") - np.searchsorted(e, grid, side="right")

    def _build_series(self, ev):
        self.series_t = np.arange(0.0, self.end_time + 60 + self.SERIES_STEP_S, self.SERIES_STEP_S)
        g = self.series_t
        self.series = {
            "waiting": self._active(self.p_car, self.p_exit, g),
            "belt": self._active(self.b_belt, self.b_pick, g) if len(self.b_ids) else np.zeros_like(g),
            "queue": self._active(self.p_q, self.p_start, g),
        }
        missed = ev[(ev["entity"] == "bag") & (ev["event"] == "missed")].groupby("id").size()
        self.b_missed = np.array([int(missed.get(b, 0)) for b in self.b_ids], dtype=int)
        self.p_bags: dict[int, list[int]] = {}
        for i, o in enumerate(getattr(self, "b_owner", [])):
            self.p_bags.setdefault(int(o), []).append(i)

    def timeline(self, i: int) -> list[tuple[float, str, str]]:
        """Life of passenger i as (time, what, detail), for the click tooltip."""
        fr = self.lang == "fr"
        rows = [(self.p_dep[i], "débarque" if fr else "deplanes", ""),
                (self.p_q[i], "file du passeport" if fr else "passport queue", "")]
        if np.isfinite(self.p_start[i]):
            wait = self.p_start[i] - self.p_q[i]
            rows.append((self.p_start[i], (f"guichet {self.p_booth[i] + 1}" if fr else f"booth {self.p_booth[i] + 1}"),
                         (f"après {one_decimal(wait / 60, 'fr')} min de file" if fr else f"after {wait / 60:.1f} min in line")))
            rows.append((self.p_end[i], "passeport terminé" if fr else "passport done", ""))
        if self.p_nbags[i] > 0:
            rows.append((self.p_car[i], "arrive au tapis" if fr else "reaches the belt", ""))
            for b in self.p_bags.get(i, []):
                m = int(self.b_missed[b])
                miss = ""
                if m:
                    miss = (f", {m} passage{'s' if m > 1 else ''} manqué{'s' if m > 1 else ''}" if fr
                            else f", {m} missed pass{'es' if m > 1 else ''}")
                rows.append((self.b_belt[b], f"{self.b_ids[b]} " + ("sur le tapis" if fr else "on the belt"), ""))
                rows.append((self.b_pick[b], f"{self.b_ids[b]} " + ("récupéré" if fr else "picked"), miss.lstrip(", ")))
        if np.isfinite(self.p_exit[i]):
            detail = ""
            if self.p_nbags[i] > 0 and np.isfinite(self.p_car[i]):
                w = self.p_exit[i] - self.p_car[i]
                detail = (f"attente au tapis {one_decimal(w / 60, 'fr')} min" if fr else f"waited {w / 60:.1f} min at the belt")
            rows.append((self.p_exit[i], "sortie" if fr else "exit", detail))
        return sorted(((float(t), a, b) for t, a, b in rows if np.isfinite(t)), key=lambda r: r[0])

    def reset_smoothing(self):
        self._smooth.clear()

    # ------------------------------------------------------------------ facts for the HUD

    def wait_per_passenger(self, t: float) -> float:
        """Carousel wait accumulated by time t (min), divided by the number of passengers with bags.

        It only grows, and ends at the KPI ``carousel_wait_mean``. Dividing by the passengers who are
        already there would mislead in a live comparison: people who have just arrived lower that mean,
        so the scenario that brings passengers to the belt sooner would look better."""
        bags = self.p_nbags > 0
        waited = np.clip(np.minimum(self.p_exit[bags], t) - self.p_car[bags], 0, None)
        return float(waited.sum() / max(bags.sum(), 1) / 60)

    def mean_wait(self, t: float) -> float:
        """Mean carousel wait so far (min) of the passengers who have reached the belt. Ends at the KPI too."""
        here = (self.p_nbags > 0) & (self.p_car <= t)
        return float((np.minimum(self.p_exit[here], t) - self.p_car[here]).mean() / 60) if here.any() else 0.0

    def peak_wait(self) -> tuple[float, int]:
        """(time, number) of the largest crowd at the belts, exact."""
        bags = self.p_nbags > 0
        times = np.sort(self.p_car[bags & np.isfinite(self.p_car)])
        n = self._active(self.p_car[bags], self.p_exit[bags], times)
        return (float(times[n.argmax()]), int(n.max())) if len(n) else (INF, 0)

    def first_last_bag(self) -> list[tuple[float, float]]:
        out = []
        for fi in range(len(self.flights)):
            m = self.b_flight == fi
            belt = self.b_belt[m]
            out.append((float(belt.min()) if belt.size else INF, float(belt.max()) if belt.size else INF))
        return out
