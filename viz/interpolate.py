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

from .layout import Layout, Polyline, smoothstep

EXIT_WALK_S = 45.0          # visual: time to walk from the belt to the exit after the last bag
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


@dataclass
class BagDraw:
    x: float
    y: float
    angle: float
    flight: int
    priority: bool
    on_belt: bool
    alpha: float = 1.0


@dataclass
class CartDraw:
    x: float
    y: float
    angle: float
    load: int
    flight: int
    moving: bool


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
    def __init__(self, trace: Trace):
        self.trace = trace
        meta = trace.meta
        cfg = meta["config"]
        self.lang = cfg.get("lang", "fr")
        self.end_time = float(meta["end_time_s"])
        self.flights = meta["layout"]["flights"]
        self.flight_index = {f["id"]: i for i, f in enumerate(self.flights)}
        self.carousels = meta["layout"]["carousels"]
        self.layout = Layout(self.flights, self.carousels, cfg["passport"]["booths"], cfg["carts"]["count"])
        self.agents_per_flight = cfg["ramp"]["agents"]
        self.loaders_per_carousel = cfg["belt_loading"]["loaders"]
        ev = trace.events
        self._build_flights(ev)
        self._build_pax(ev)
        self._build_bags(ev)
        self._build_carts(ev)
        self._build_loaders(ev)
        self._smooth: dict[int, tuple[float, float]] = {}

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
        rng = np.random.default_rng(12345)
        jit = rng.uniform(-1, 1, size=(n, 2)) * np.array([5.0, 4.0])
        self.p_spot = [L.belt_spot(self.p_carousel[i], float(info["belt_position_m"].iloc[i]), tuple(jit[i]))
                       if self.p_nbags[i] > 0 else None for i in range(n)]
        # queue rank at the moment each passenger joins it -> the slot they walk to
        in_q_at = (self.p_q[None, :] < self.p_q[:, None]) & (self.p_start[None, :] > self.p_q[:, None])
        rank_at_arrival = in_q_at.sum(axis=1)
        self.p_path_in = [L.walk_to_queue(self.flights[self.p_flight[i]]["id"], L.queue_slot(int(rank_at_arrival[i])))
                          for i in range(n)]
        self.p_path_mid = [L.walk_to_belt(self.p_booth[i], self.p_spot[i], self.p_carousel[i]) if self.p_nbags[i] > 0
                           else L.walk_to_exit(self.p_booth[i]) for i in range(n)]
        self.p_path_out = [L.walk_out(self.p_spot[i], self.p_carousel[i]) if self.p_spot[i] else None
                           for i in range(n)]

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
                               "path": self.layout.road[(self.flights[flight]["id"], k)]})
        # carts that never moved are still drawn at their stand
        have = {(c["flight"], c["k"]) for c in self.carts}
        n_carts = self.trace.meta["config"]["carts"]["count"]
        for fi, f in enumerate(self.flights):
            for k in range(n_carts):
                if (fi, k) not in have:
                    self.carts.append({"id": f"{f['id']}-C{k + 1}", "flight": fi, "k": k, "trips": [],
                                       "path": self.layout.road[(f["id"], k)]})
        self.cart_by_id = {c["id"]: c for c in self.carts}

    def _build_loaders(self, ev):
        le = ev[ev["entity"] == "loader"]
        self.blocks = {}
        for lid, rows in le.groupby("id"):
            starts = rows[rows["event"] == "block_start"]["t"].tolist()
            ends = rows[rows["event"] == "block_end"]["t"].tolist() + [INF] * 10
            self.blocks[lid] = list(zip(starts, ends))

    # ------------------------------------------------------------------ frame

    def cart_position(self, cart: dict, t: float) -> tuple[float, float, float, bool]:
        path: Polyline = cart["path"]
        for dep, arr, back, home in cart["trips"]:
            if dep <= t < arr:
                u = smoothstep((t - dep) / (arr - dep))
                return (*path.point_at(u), path.angle_at(u), True)
            if arr <= t < back:
                return (*path.point_at(1.0), path.angle_at(1.0), False)
            if back <= t < home:
                u = 1 - smoothstep((t - back) / (home - back)) if home < INF else 1 - smoothstep((t - back) / 200)
                return (*path.point_at(u), path.angle_at(u) + math.pi, True)
        x, y = path.point_at(0.0)
        return x, y, 0.0, False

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
                if self.p_nbags[i] == 0 or t >= self.p_exit[i] + EXIT_WALK_S:
                    continue
                u = smoothstep((t - self.p_exit[i]) / EXIT_WALK_S)
                x, y = self.p_path_out[i].point_at(u)
                fr.pax.append(PaxDraw(x, y, "leave", 0.0, 1.0 - 0.8 * u, f, i))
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
        pax_pos = {p.index: (p.x, p.y, p.alpha) for p in fr.pax}

        # ---- bags --------------------------------------------------------
        bag_counts = dict.fromkeys(["in_hold", "on_carts", "on_belt", "picked"], 0)
        hold_left = [0] * n_f
        cart_load: dict[str, int] = {}
        ground_rank = [0] * n_f
        hall_rank: dict[str, int] = {}
        belt_load: dict[str, int] = {str(c["id"]): 0 for c in self.carousels}
        cart_pos = {c["id"]: self.cart_position(c, t) for c in self.carts}
        for i in range(len(self.b_ids)):
            f = int(self.b_flight[i])
            if t < self.b_unl[i]:
                hold_left[f] += 1
                bag_counts["in_hold"] += 1
                continue
            if t < self.b_oncart[i]:                                   # on the ground by the aircraft
                st = L.stand[self.flights[f]["id"]]
                k = ground_rank[f]
                ground_rank[f] += 1
                bag_counts["on_carts"] += 1
                if k < 24:                                          # 4 x 6 grid; the label gives the total
                    px, py = st["pile"]
                    fr.bags.append(BagDraw(px + (k % 4) * 11, py + (k // 4) * 9, 0.0, f, bool(self.b_prio[i]),
                                           False))
            elif t < self.b_hall[i]:                                   # on a cart
                cid = self.b_cart[i]
                cart_load[cid] = cart_load.get(cid, 0) + 1
                cx, cy, ang, _ = cart_pos[cid]
                s = int(self.b_cart_slot[i])
                bag_counts["on_carts"] += 1
                if s >= 12:                                         # the trailer shows 12; the cart label gives the total
                    continue
                col, row = s % 6, s // 6
                ox, oy = -31 + col * 6, -4 + row * 8                  # 2 rows of 6 on the trailer
                ca, sa = math.cos(ang), math.sin(ang)
                fr.bags.append(BagDraw(cx + ox * ca - oy * sa, cy + ox * sa + oy * ca, ang, f, bool(self.b_prio[i]),
                                       False))
            elif t < self.b_belt[i]:                                   # waiting in the hall
                c = self.b_carousel[i]
                k = hall_rank.get(c, 0)
                hall_rank[c] = k + 1
                bag_counts["on_carts"] += 1
                if k < L.HALL_PILE_MAX:
                    x, y = L.hall_pile(c, k)
                    fr.bags.append(BagDraw(x, y, 0.0, f, bool(self.b_prio[i]), False))
            elif t < self.b_pick[i]:                                   # on the belt: exact analytic position
                c = self.b_carousel[i]
                x_m = ((t - self.b_belt[i]) * self.b_speed[i]) % self.b_length[i]
                x, y, ang, _ = L.stadium[c].at_belt_position(x_m)
                fr.bags.append(BagDraw(x, y, ang, f, bool(self.b_prio[i]), True))
                belt_load[c] += 1
                bag_counts["on_belt"] += 1
            else:                                                      # carried by its owner
                bag_counts["picked"] += 1
                o = int(self.b_owner[i])
                if o in pax_pos:
                    ox, oy, a = pax_pos[o]
                    r = int(self.b_owner_rank[i])
                    fr.bags.append(BagDraw(ox + 7 + 6 * r, oy + 3, 0.0, f, bool(self.b_prio[i]), False, a))
        fr.counters["bags"] = bag_counts
        fr.hold_left = hold_left
        fr.belt_load = belt_load
        fr.hall_waiting = hall_rank
        fr.ground_waiting = ground_rank

        # ---- carts, agents, loaders --------------------------------------
        for c in self.carts:
            x, y, ang, moving = cart_pos[c["id"]]
            fr.carts.append(CartDraw(x, y, ang, cart_load.get(c["id"], 0), c["flight"], moving))
        for fi, f in enumerate(self.flights):
            if not (self.f_door[fi] <= t < self.f_empty[fi]):
                continue
            st = L.stand[f["id"]]
            (hx, hy), (px, py) = st["hold_door"], st["pile"]
            for a in range(self.agents_per_flight):
                u = 0.5 + 0.5 * math.sin(t * 0.9 + a * 2.1)
                fr.agents.append((hx + 6 + (px - hx) * u, hy - 8 + a * 8 + (py - hy) * u * 0.3))
        for c in self.carousels:
            cid = str(c["id"])
            lx, ly = L.stadium[cid].loading_point
            for k in range(self.loaders_per_carousel):
                lid = f"L{cid}-{k + 1}"
                blocked = any(s <= t < e for s, e in self.blocks.get(lid, []))
                fr.loaders.append((lx - 16, ly - 14 + k * 14, blocked))
        return fr

    def reset_smoothing(self):
        self._smooth.clear()

    # ------------------------------------------------------------------ facts for the HUD

    def first_last_bag(self) -> list[tuple[float, float]]:
        out = []
        for fi in range(len(self.flights)):
            m = self.b_flight == fi
            belt = self.b_belt[m]
            out.append((float(belt.min()) if belt.size else INF, float(belt.max()) if belt.size else INF))
        return out
