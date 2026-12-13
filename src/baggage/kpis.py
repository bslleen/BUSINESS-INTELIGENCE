"""KPIs computed from a trace only (PLAN.md §4.5).

Everything here reads ``Trace.events`` and ``Trace.meta``; nothing reads the
model. Times are seconds in the trace and are reported in MINUTES (keys end
in ``_min``). Phase 3 builds replications and comparisons on top of this.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .trace import Trace

PAX_EVENTS = ["deplaned", "arrive_passport_queue", "start_passport", "end_passport", "arrive_carousel", "exit"]
BAG_EVENTS = ["unloaded", "on_cart", "cart_depart", "arrive_hall", "on_belt", "picked"]


# --------------------------------------------------------------------------- #
# Per-entity tables
# --------------------------------------------------------------------------- #

def _on_blocks(trace: Trace) -> dict[str, float]:
    return {f["id"]: f["on_blocks_s"] for f in trace.meta["layout"]["flights"]}


def passenger_table(trace: Trace) -> pd.DataFrame:
    """One row per passenger: event times (s) and derived durations (s)."""
    events = trace.of("pax")
    times = events.pivot_table(index="id", columns="event", values="t", aggfunc="first")
    times = times.reindex(columns=PAX_EVENTS)

    info = pd.DataFrame(trace.meta["passengers"]).set_index("id")
    table = info.join(times, how="left")
    table["on_blocks"] = table["flight"].map(_on_blocks(trace))

    table["passport_wait"] = table["start_passport"] - table["arrive_passport_queue"]
    table["carousel_wait"] = table["exit"] - table["arrive_carousel"]   # exit = last bag picked
    table["total_time"] = table["exit"] - table["on_blocks"]
    return table


def bag_table(trace: Trace) -> pd.DataFrame:
    """One row per bag: event times (s) and number of missed grabs."""
    events = trace.of("bag")
    times = events.pivot_table(index="id", columns="event", values="t", aggfunc="first")
    times = times.reindex(columns=BAG_EVENTS)
    missed = events[events["event"] == "missed"].groupby("id").size()

    info = pd.DataFrame(trace.meta["bags"])
    if info.empty:
        return pd.DataFrame(columns=["owner", "flight", "priority", *BAG_EVENTS, "missed"])
    table = info.set_index("id").join(times, how="left")
    table["missed"] = missed.reindex(table.index, fill_value=0)
    return table


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def _min(seconds) -> float | None:
    """Seconds -> minutes, rounded; None for missing values."""
    if seconds is None or (isinstance(seconds, float) and math.isnan(seconds)):
        return None
    return round(float(seconds) / 60.0, 4)


def _summary_min(values: pd.Series) -> dict:
    values = values.dropna()
    if values.empty:
        return {"mean": None, "median": None, "p90": None, "p95": None, "max": None}
    return {
        "mean": _min(values.mean()),
        "median": _min(values.median()),
        "p90": _min(values.quantile(0.90)),
        "p95": _min(values.quantile(0.95)),
        "max": _min(values.max()),
    }


def _pct(mask: pd.Series) -> float | None:
    return None if mask.empty else round(100.0 * float(mask.mean()), 2)


def level_stats(times: pd.Series, deltas: pd.Series) -> dict:
    """Peak and time-average of a counter that jumps by ``deltas`` at ``times``.

    Events must be in trace order (chronological, ties kept in the order they
    happened). The average is taken from the first to the last event.
    """
    if len(times) == 0:
        return {"peak": 0, "average": 0.0, "max_time": None}
    t = times.to_numpy(dtype=float)
    level = np.cumsum(deltas.to_numpy(dtype=float))
    duration = t[-1] - t[0]
    average = float(np.sum(level[:-1] * np.diff(t)) / duration) if duration > 0 else 0.0
    i = int(np.argmax(level))
    return {"peak": int(level[i]), "average": round(average, 4), "max_time": float(t[i])}


def _busy_fraction(busy_seconds: float, servers: int, start: float, end: float) -> float | None:
    window = (end - start) * servers
    return None if window <= 0 else round(busy_seconds / window, 4)


# --------------------------------------------------------------------------- #
# KPIs
# --------------------------------------------------------------------------- #

def compute_kpis(trace: Trace) -> dict:
    meta, ev = trace.meta, trace.events
    cfg = meta["config"]
    pax = passenger_table(trace)
    bags = bag_table(trace)
    with_bags = pax[pax["n_bags"] > 0]
    targets = cfg["targets"]

    # ---- passengers ------------------------------------------------------
    mean_bag_wait = with_bags["carousel_wait"].mean()
    mean_passport_wait = with_bags["passport_wait"].mean()
    share = None
    if with_bags.size and (mean_bag_wait + mean_passport_wait) > 0:
        share = round(float(mean_bag_wait / (mean_bag_wait + mean_passport_wait)), 4)

    passengers = {
        "n": int(len(pax)),
        "n_with_bags": int(len(with_bags)),
        "exited": int(pax["exit"].notna().sum()),
        "carousel_wait_min": _summary_min(with_bags["carousel_wait"]),
        "passport_wait_min": _summary_min(pax["passport_wait"]),
        "total_time_min": _summary_min(pax["total_time"]),
        "pct_wait_over_10_min": _pct(with_bags["carousel_wait"] > 600),
        "pct_wait_over_20_min": _pct(with_bags["carousel_wait"] > 1200),
        "bag_wait_share": share,   # carousel wait / (carousel wait + passport wait), pax with bags
    }

    # ---- flights ---------------------------------------------------------
    flights = {}
    for f in meta["layout"]["flights"]:
        fb = bags[bags["flight"] == f["id"]]
        fp = with_bags[with_bags["flight"] == f["id"]]
        first = fb["on_belt"].min() - f["on_blocks_s"] if len(fb) else math.nan
        last = fb["on_belt"].max() - f["on_blocks_s"] if len(fb) else math.nan
        flights[f["id"]] = {
            "n_pax": f["n_pax"],
            "n_bags": f["n_bags"],
            "carousel": f["carousel"],
            "first_bag_min": _min(first),
            "last_bag_min": _min(last),
            "first_bag_within_target": None if math.isnan(first) else bool(first <= targets["first_bag_min"] * 60),
            "last_bag_within_target": None if math.isnan(last) else bool(last <= targets["last_bag_min"] * 60),
            "mean_carousel_wait_min": _min(fp["carousel_wait"].mean()) if len(fp) else None,
            "pct_wait_over_10_min": _pct(fp["carousel_wait"] > 600),
            "pct_wait_over_20_min": _pct(fp["carousel_wait"] > 1200),
        }

    # ---- resources (utilization = busy time / available time) -------------
    flight_ev = trace.of("flight")
    agents_busy = agents_avail = 0.0
    for fid in flight_ev["flight"].unique():
        door = flight_ev[(flight_ev["flight"] == fid) & (flight_ev["event"] == "door_open")]["t"]
        empty = flight_ev[(flight_ev["flight"] == fid) & (flight_ev["event"] == "hold_empty")]["t"]
        if len(door) and len(empty):
            agents_avail += (empty.iloc[0] - door.iloc[0]) * cfg["ramp"]["agents"]
            agents_busy += trace.of("bag", "unloaded").query("flight == @fid")["x"].sum()

    booth_busy = (pax["end_passport"] - pax["start_passport"]).sum()
    booths_util = _busy_fraction(booth_busy, cfg["passport"]["booths"],
                                 pax["arrive_passport_queue"].min(), pax["end_passport"].max())

    loaders_busy = trace.of("bag", "on_belt")["x"].sum()
    hall = trace.of("bag", "arrive_hall")["t"]
    on_belt = trace.of("bag", "on_belt")["t"]
    n_carousels_used = trace.of("bag", "on_belt")["ref"].nunique()
    loaders_util = _busy_fraction(loaders_busy, cfg["belt_loading"]["loaders"] * max(n_carousels_used, 1),
                                  hall.min() if len(hall) else 0, on_belt.max() if len(on_belt) else 0)

    # Carts are "busy" while away from the stand. The run ends when the last
    # passenger exits, possibly while a cart is still driving back: such a
    # trip is counted until the end of the run.
    carts = trace.of("cart")
    end = meta["end_time_s"]
    cart_away = cart_avail = 0.0
    for fid in carts["flight"].unique():
        fc = carts[carts["flight"] == fid]
        for _, rows in fc.groupby("id"):
            departs = rows[rows["event"] == "depart_to_hall"]["t"].tolist()
            returns = rows[rows["event"] == "arrive_apron"]["t"].tolist()
            returns += [end] * (len(departs) - len(returns))
            cart_away += sum(r - d for d, r in zip(departs, returns))
        first_depart = fc[fc["event"] == "depart_to_hall"]["t"].min()
        cart_avail += (end - first_depart) * cfg["carts"]["count"]

    resources = {
        "agents_utilization": round(agents_busy / agents_avail, 4) if agents_avail > 0 else None,
        "carts_utilization": round(cart_away / cart_avail, 4) if cart_avail > 0 else None,
        "loaders_utilization": loaders_util,
        "booths_utilization": booths_util,
    }

    # ---- carousels -------------------------------------------------------
    carousels = {}
    loader_ev = trace.of("loader")
    for c in meta["layout"]["carousels"]:
        cid = str(c["id"])
        # Bags on this carousel: +1 when loaded, -1 when picked.
        carousel_bags = set(trace.of("bag", "on_belt").query("ref == @cid")["id"])
        belt_ev = ev[(ev["entity"] == "bag") & ev["event"].isin(["on_belt", "picked"])
                     & ev["id"].isin(carousel_bags)]
        belt_level = level_stats(belt_ev["t"], belt_ev["event"].map({"on_belt": 1, "picked": -1}))

        # Passengers waiting at this carousel: +1 on arrival, -1 on exit.
        crowd_pax = set(trace.of("pax", "arrive_carousel").query("ref == @cid")["id"])
        crowd_ev = ev[(ev["entity"] == "pax") & ev["event"].isin(["arrive_carousel", "exit"])
                      & ev["id"].isin(crowd_pax)]
        crowd = level_stats(crowd_ev["t"], crowd_ev["event"].map({"arrive_carousel": 1, "exit": -1}))

        blocks = loader_ev[loader_ev["ref"] == cid]
        blocking = (blocks[blocks["event"] == "block_end"]["t"].sum()
                    - blocks[blocks["event"] == "block_start"]["t"].sum())

        carousels[cid] = {
            "peak_bags_on_belt": belt_level["peak"],
            "avg_bags_on_belt": belt_level["average"],
            "capacity_bags": c["capacity_bags"],
            "belt_full_blocking_min": _min(blocking),   # summed over loaders
            "peak_waiting_pax": crowd["peak"],
            "missed_grabs": int(bags.loc[list(carousel_bags), "missed"].sum()) if carousel_bags else 0,
        }

    # ---- passport queue --------------------------------------------------
    queue_ev = trace.of("pax")
    queue_ev = queue_ev[queue_ev["event"].isin(["arrive_passport_queue", "start_passport"])]
    queue = level_stats(queue_ev["t"], queue_ev["event"].map({"arrive_passport_queue": 1, "start_passport": -1}))
    passport = {
        "avg_queue_length": queue["average"],
        "max_queue_length": queue["peak"],
        "avg_wait_min": _min(pax["passport_wait"].mean()),
    }

    return {
        "scenario": meta["scenario"],
        "seed": meta["seed"],
        "completed": meta["completed"],
        "sim_end_min": _min(meta["end_time_s"]),
        "passengers": passengers,
        "flights": flights,
        "resources": resources,
        "carousels": carousels,
        "passport": passport,
        "targets": targets,
    }


def format_summary(k: dict) -> str:
    """Short human-readable KPI summary for the terminal."""
    def f(value, unit=""):
        return "-" if value is None else f"{value:.1f}{unit}"

    p = k["passengers"]
    w = p["carousel_wait_min"]
    lines = [
        f"Scenario {k['scenario']}  (seed {k['seed']})  "
        + ("completed" if k["completed"] else "NOT COMPLETED - horizon reached")
        + f"  - last exit at {f(k['sim_end_min'], ' min')}",
        "",
        f"Passengers      {p['n']} ({p['n_with_bags']} with bags), {p['exited']} exited",
        f"Carousel wait   mean {f(w['mean'])}  median {f(w['median'])}  p95 {f(w['p95'])}  max {f(w['max'])} min",
        f"                > 10 min: {f(p['pct_wait_over_10_min'], ' %')}   > 20 min: {f(p['pct_wait_over_20_min'], ' %')}",
        f"Passport wait   mean {f(p['passport_wait_min']['mean'])}  max {f(p['passport_wait_min']['max'])} min"
        f"   (avg queue {k['passport']['avg_queue_length']:.1f}, max {k['passport']['max_queue_length']})",
        f"Total time      mean {f(p['total_time_min']['mean'])}  max {f(p['total_time_min']['max'])} min"
        f"   (bag-wait share {f(None if p['bag_wait_share'] is None else 100 * p['bag_wait_share'], ' %')})",
        "",
        f"{'Flight':<10}{'pax':>5}{'bags':>6}  {'first bag':>10}  {'last bag':>10}  {'mean wait':>10}",
    ]
    t = k["targets"]
    for fid, fl in k["flights"].items():
        ok1 = "" if fl["first_bag_within_target"] is None else (" ok" if fl["first_bag_within_target"] else " !!")
        ok2 = "" if fl["last_bag_within_target"] is None else (" ok" if fl["last_bag_within_target"] else " !!")
        lines.append(f"{fid:<10}{fl['n_pax']:>5}{fl['n_bags']:>6}  {f(fl['first_bag_min']):>7}{ok1:<3}"
                     f"  {f(fl['last_bag_min']):>7}{ok2:<3}  {f(fl['mean_carousel_wait_min']):>10}")
    lines.append(f"{'':<23}(reference targets: first {t['first_bag_min']} min, last {t['last_bag_min']} min, "
                 "from on-blocks; '!!' = missed)")
    lines.append("")
    r = k["resources"]
    lines.append("Utilization     " + "  ".join(
        f"{name} {f(None if r[key] is None else 100 * r[key], ' %')}"
        for name, key in [("agents", "agents_utilization"), ("carts", "carts_utilization"),
                          ("loaders", "loaders_utilization"), ("booths", "booths_utilization")]))
    for cid, c in k["carousels"].items():
        lines.append(f"Carousel {cid}      peak {c['peak_bags_on_belt']}/{c['capacity_bags']} bags "
                     f"(avg {c['avg_bags_on_belt']:.1f}), belt-full blocking {f(c['belt_full_blocking_min'], ' min')}, "
                     f"peak crowd {c['peak_waiting_pax']} pax, {c['missed_grabs']} missed grabs")
    return "\n".join(lines)
