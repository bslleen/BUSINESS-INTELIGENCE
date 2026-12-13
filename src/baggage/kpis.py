"""KPIs computed from a trace only (PLAN.md §4.5).

Everything here reads ``Trace.events`` and ``Trace.meta``; nothing reads the
model. Times are seconds in the trace and are reported in MINUTES (keys end
in ``_min``).

Definitions (fixed in Phase 3):

* Carousel wait = last bag picked - arrival at the carousel (passengers with bags).
* Belt-full blocking = REAL time during which the belt is full and at least
  one loader is waiting (the union of the loaders' blocked intervals, not
  their sum).
* Utilization = busy time / (number of servers x common window), where the
  common window runs from the first on-blocks to the last passenger exit,
  the same for every resource. ``active_utilization`` divides instead by each
  resource's own active period:
      agents   door open -> hold empty (per flight)
      carts    first departure -> last return, or end of run (per flight)
      loaders  first bag in the hall -> last bag on the belt (per carousel)
      booths   first passenger in the queue -> last end of service
  Busy means: agents unloading, carts away from the stand, loaders handling a
  bag (not while blocked), booths serving.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .trace import Trace

PAX_EVENTS = ["deplaned", "arrive_passport_queue", "start_passport", "end_passport", "arrive_carousel", "exit"]
BAG_EVENTS = ["unloaded", "on_cart", "cart_depart", "arrive_hall", "on_belt", "picked"]
WAIT_THRESHOLDS_MIN = (5, 10)
RESOURCES = ("agents", "carts", "loaders", "booths")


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


def _ratio(num: float, den: float) -> float | None:
    return round(num / den, 4) if den > 0 else None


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
    return {"peak": int(level[i]), "average": average, "max_time": float(t[i])}


def union_length(intervals: list[tuple[float, float]]) -> float:
    """Total length covered by a set of [start, end] intervals (overlaps counted once)."""
    total, current_start, current_end = 0.0, None, None
    for start, end in sorted(intervals):
        if current_end is None or start > current_end:
            if current_end is not None:
                total += current_end - current_start
            current_start, current_end = start, end
        else:
            current_end = max(current_end, end)
    if current_end is not None:
        total += current_end - current_start
    return total


def _blocked_intervals(loader_events: pd.DataFrame, end: float) -> list[tuple[float, float]]:
    """[start, end] of every block, per loader; a block still open at the end of the run ends there."""
    intervals = []
    for _, rows in loader_events.groupby("id"):
        starts = rows[rows["event"] == "block_start"]["t"].tolist()
        ends = rows[rows["event"] == "block_end"]["t"].tolist()
        ends += [end] * (len(starts) - len(ends))
        intervals += list(zip(starts, ends))
    return intervals


def _group_stats(pax: pd.DataFrame) -> dict:
    """Wait statistics for a group of passengers (e.g. priority only)."""
    with_bags = pax[pax["n_bags"] > 0]
    stats = {
        "n": int(len(pax)),
        "n_with_bags": int(len(with_bags)),
        "carousel_wait_mean_min": _min(with_bags["carousel_wait"].mean()) if len(with_bags) else None,
        "carousel_wait_p95_min": _min(with_bags["carousel_wait"].quantile(0.95)) if len(with_bags) else None,
        "passport_wait_mean_min": _min(pax["passport_wait"].mean()) if len(pax) else None,
        "total_time_mean_min": _min(pax["total_time"].mean()) if len(pax) else None,
    }
    for m in WAIT_THRESHOLDS_MIN:
        stats[f"pct_wait_over_{m}_min"] = _pct(with_bags["carousel_wait"] > m * 60)
    return stats


# --------------------------------------------------------------------------- #
# Resources
# --------------------------------------------------------------------------- #

def _resources(trace: Trace, pax: pd.DataFrame) -> dict:
    meta, cfg = trace.meta, trace.meta["config"]
    end = meta["end_time_s"]
    flights = meta["layout"]["flights"]
    n_flights = len(flights)
    start = min(f["on_blocks_s"] for f in flights)
    window = end - start

    result = {}

    # Ramp agents: busy while unloading; active from door open to hold empty.
    fl = trace.of("flight")
    busy = trace.of("bag", "unloaded")["x"].sum()
    active = 0.0
    for f in flights:
        rows = fl[fl["flight"] == f["id"]]
        door = rows[rows["event"] == "door_open"]["t"]
        empty = rows[rows["event"] == "hold_empty"]["t"]
        if len(door):
            active += ((empty.iloc[0] if len(empty) else end) - door.iloc[0]) * cfg["ramp"]["agents"]
    result["agents"] = (cfg["ramp"]["agents"] * n_flights, busy, active)

    # Carts: busy while away from the stand (a trip still under way at the end counts until then).
    carts = trace.of("cart")
    busy = active = 0.0
    for fid, fc in carts.groupby("flight"):
        last_activity = start
        for _, rows in fc.groupby("id"):
            departs = rows[rows["event"] == "depart_to_hall"]["t"].tolist()
            returns = rows[rows["event"] == "arrive_apron"]["t"].tolist()
            returns += [end] * (len(departs) - len(returns))
            busy += sum(r - d for d, r in zip(departs, returns))
            last_activity = max(last_activity, max(returns, default=start))
        first = fc[fc["event"] == "depart_to_hall"]["t"].min()
        active += (last_activity - first) * cfg["carts"]["count"]
    result["carts"] = (cfg["carts"]["count"] * n_flights, busy, active)

    # Belt loaders: busy while handling a bag (on_belt.x = handling time); per carousel.
    on_belt = trace.of("bag", "on_belt")
    hall = trace.of("bag", "arrive_hall")
    busy = on_belt["x"].sum()
    active = 0.0
    for cid in on_belt["ref"].unique():
        active += (on_belt[on_belt["ref"] == cid]["t"].max() - hall[hall["ref"] == cid]["t"].min()) \
            * cfg["belt_loading"]["loaders"]
    result["loaders"] = (cfg["belt_loading"]["loaders"] * len(cfg["carousels"]), busy, active)

    # Passport booths: busy while serving.
    busy = (pax["end_passport"] - pax["start_passport"]).sum()
    active = (pax["end_passport"].max() - pax["arrive_passport_queue"].min()) * cfg["passport"]["booths"]
    result["booths"] = (cfg["passport"]["booths"], busy, active if not math.isnan(active) else 0.0)

    return {
        name: {
            "servers": int(servers),
            "busy_min": _min(busy),
            "utilization": _ratio(busy, servers * window),
            "active_utilization": _ratio(busy, active),
        }
        for name, (servers, busy, active) in result.items()
    }


# --------------------------------------------------------------------------- #
# KPIs
# --------------------------------------------------------------------------- #

def compute_kpis(trace: Trace) -> dict:
    meta, ev = trace.meta, trace.events
    cfg = meta["config"]
    end = meta["end_time_s"]
    pax = passenger_table(trace)
    bags = bag_table(trace)
    with_bags = pax[pax["n_bags"] > 0]
    targets = cfg["targets"]

    # ---- passengers ------------------------------------------------------
    mean_bag_wait = with_bags["carousel_wait"].mean()
    mean_passport_wait = with_bags["passport_wait"].mean()
    share = None
    if len(with_bags) and (mean_bag_wait + mean_passport_wait) > 0:
        share = round(float(mean_bag_wait / (mean_bag_wait + mean_passport_wait)), 4)

    passengers = {
        "n": int(len(pax)),
        "n_with_bags": int(len(with_bags)),
        "exited": int(pax["exit"].notna().sum()),
        "carousel_wait_min": _summary_min(with_bags["carousel_wait"]),
        "passport_wait_min": _summary_min(pax["passport_wait"]),
        "total_time_min": _summary_min(pax["total_time"]),
        **{f"pct_wait_over_{m}_min": _pct(with_bags["carousel_wait"] > m * 60) for m in WAIT_THRESHOLDS_MIN},
        "bag_wait_share": share,   # carousel wait / (carousel wait + passport wait), pax with bags
        "by_priority": {
            "priority": _group_stats(pax[pax["priority"]]),
            "non_priority": _group_stats(pax[~pax["priority"]]),
        },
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
            **{f"pct_wait_over_{m}_min": _pct(fp["carousel_wait"] > m * 60) for m in WAIT_THRESHOLDS_MIN},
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

        blocked = _blocked_intervals(loader_ev[loader_ev["ref"] == cid], end)
        carousels[cid] = {
            "peak_bags_on_belt": belt_level["peak"],
            "avg_bags_on_belt": round(belt_level["average"], 4),
            "capacity_bags": c["capacity_bags"],
            "belt_full_blocking_min": _min(union_length(blocked)),     # real time
            "loader_blocked_min": _min(sum(e - s for s, e in blocked)),  # summed over loaders
            "peak_waiting_pax": crowd["peak"],
            "missed_grabs": int(bags.loc[list(carousel_bags), "missed"].sum()) if carousel_bags else 0,
        }

    # ---- passport queue --------------------------------------------------
    queue_ev = trace.of("pax")
    queue_ev = queue_ev[queue_ev["event"].isin(["arrive_passport_queue", "start_passport"])]
    queue = level_stats(queue_ev["t"], queue_ev["event"].map({"arrive_passport_queue": 1, "start_passport": -1}))
    passport = {
        "avg_queue_length": round(queue["average"], 4),
        "max_queue_length": queue["peak"],
        "avg_wait_min": _min(pax["passport_wait"].mean()),
    }

    return {
        "scenario": meta["scenario"],
        "seed": meta["seed"],
        "completed": meta["completed"],
        "sim_end_min": _min(end),
        "passengers": passengers,
        "flights": flights,
        "resources": _resources(trace, pax),
        "carousels": carousels,
        "passport": passport,
        "targets": targets,
    }


# --------------------------------------------------------------------------- #
# Flat scalar KPIs (one value per replication, used by experiment.py)
# --------------------------------------------------------------------------- #

# name -> (label, "lower" if lower is better, else "higher" / None)
FLAT_METRICS = {
    "carousel_wait_mean": ("Carousel wait, mean (min)", "lower"),
    "carousel_wait_p95": ("Carousel wait, p95 (min)", "lower"),
    "carousel_wait_max": ("Carousel wait, max (min)", "lower"),
    "pct_wait_over_5": ("% waiting > 5 min", "lower"),
    "pct_wait_over_10": ("% waiting > 10 min", "lower"),
    "passport_wait_mean": ("Passport wait, mean (min)", "lower"),
    "total_time_mean": ("Total time, mean (min)", "lower"),
    "total_time_p95": ("Total time, p95 (min)", "lower"),
    "bag_wait_share": ("Bag-wait share (%)", None),
    "first_bag": ("First bag (min after on-blocks, earliest flight)", "lower"),
    "last_bag": ("Last bag (min after on-blocks, latest flight)", "lower"),
    "last_exit": ("Last passenger exit (min)", "lower"),
    "peak_bags_on_belt": ("Peak bags on a belt", None),
    "belt_full_blocking": ("Belt-full blocking, real time (min)", "lower"),
    "peak_crowd": ("Peak crowd at a carousel", "lower"),
    "missed_grabs": ("Missed grabs", None),
    "prio_carousel_wait_mean": ("Priority pax: carousel wait, mean (min)", "lower"),
    "nonprio_carousel_wait_mean": ("Non-priority pax: carousel wait, mean (min)", "lower"),
    "prio_total_time_mean": ("Priority pax: total time, mean (min)", "lower"),
    "nonprio_total_time_mean": ("Non-priority pax: total time, mean (min)", "lower"),
    **{f"util_{r}": (f"Utilization {r} (common window, %)", None) for r in RESOURCES},
    **{f"active_util_{r}": (f"Utilization {r} (own active period, %)", None) for r in RESOURCES},
    **{f"busy_{r}": (f"Busy time {r} (server-min)", None) for r in RESOURCES},
}


def flat_kpis(k: dict) -> dict[str, float]:
    """The KPI dict reduced to one number per metric (NaN when undefined)."""
    nan = float("nan")
    v = lambda x: nan if x is None else float(x)
    p = k["passengers"]
    prio, nonprio = p["by_priority"]["priority"], p["by_priority"]["non_priority"]
    flights = list(k["flights"].values())
    carousels = list(k["carousels"].values())
    out = {
        "carousel_wait_mean": v(p["carousel_wait_min"]["mean"]),
        "carousel_wait_p95": v(p["carousel_wait_min"]["p95"]),
        "carousel_wait_max": v(p["carousel_wait_min"]["max"]),
        "pct_wait_over_5": v(p["pct_wait_over_5_min"]),
        "pct_wait_over_10": v(p["pct_wait_over_10_min"]),
        "passport_wait_mean": v(p["passport_wait_min"]["mean"]),
        "total_time_mean": v(p["total_time_min"]["mean"]),
        "total_time_p95": v(p["total_time_min"]["p95"]),
        "bag_wait_share": nan if p["bag_wait_share"] is None else 100 * p["bag_wait_share"],
        "first_bag": min((v(f["first_bag_min"]) for f in flights), default=nan),
        "last_bag": max((v(f["last_bag_min"]) for f in flights), default=nan),
        "last_exit": v(k["sim_end_min"]),
        "peak_bags_on_belt": float(max(c["peak_bags_on_belt"] for c in carousels)),
        "belt_full_blocking": float(sum(c["belt_full_blocking_min"] or 0 for c in carousels)),
        "peak_crowd": float(max(c["peak_waiting_pax"] for c in carousels)),
        "missed_grabs": float(sum(c["missed_grabs"] for c in carousels)),
        "prio_carousel_wait_mean": v(prio["carousel_wait_mean_min"]),
        "nonprio_carousel_wait_mean": v(nonprio["carousel_wait_mean_min"]),
        "prio_total_time_mean": v(prio["total_time_mean_min"]),
        "nonprio_total_time_mean": v(nonprio["total_time_mean_min"]),
    }
    for r in RESOURCES:
        res = k["resources"][r]
        out[f"util_{r}"] = nan if res["utilization"] is None else 100 * res["utilization"]
        out[f"active_util_{r}"] = nan if res["active_utilization"] is None else 100 * res["active_utilization"]
        out[f"busy_{r}"] = v(res["busy_min"])
    return out


# --------------------------------------------------------------------------- #
# Terminal summary
# --------------------------------------------------------------------------- #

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
        f"                > 5 min: {f(p['pct_wait_over_5_min'], ' %')}   > 10 min: {f(p['pct_wait_over_10_min'], ' %')}",
        f"Passport wait   mean {f(p['passport_wait_min']['mean'])}  max {f(p['passport_wait_min']['max'])} min"
        f"   (avg queue {k['passport']['avg_queue_length']:.1f}, max {k['passport']['max_queue_length']})",
        f"Total time      mean {f(p['total_time_min']['mean'])}  max {f(p['total_time_min']['max'])} min"
        f"   (bag-wait share {f(None if p['bag_wait_share'] is None else 100 * p['bag_wait_share'], ' %')})",
    ]
    pr, npr = p["by_priority"]["priority"], p["by_priority"]["non_priority"]
    lines.append(f"Priority        {pr['n']} pax: carousel wait {f(pr['carousel_wait_mean_min'])}, "
                 f"total {f(pr['total_time_mean_min'])} min  |  others {npr['n']} pax: "
                 f"{f(npr['carousel_wait_mean_min'])}, {f(npr['total_time_mean_min'])} min")
    lines += ["", f"{'Flight':<10}{'pax':>5}{'bags':>6}  {'first bag':>10}  {'last bag':>10}  {'mean wait':>10}"]
    t = k["targets"]
    for fid, fl in k["flights"].items():
        ok1 = "" if fl["first_bag_within_target"] is None else (" ok" if fl["first_bag_within_target"] else " !!")
        ok2 = "" if fl["last_bag_within_target"] is None else (" ok" if fl["last_bag_within_target"] else " !!")
        lines.append(f"{fid:<10}{fl['n_pax']:>5}{fl['n_bags']:>6}  {f(fl['first_bag_min']):>7}{ok1:<3}"
                     f"  {f(fl['last_bag_min']):>7}{ok2:<3}  {f(fl['mean_carousel_wait_min']):>10}")
    lines.append(f"{'':<23}(reference targets: first {t['first_bag_min']} min, last {t['last_bag_min']} min, "
                 "from on-blocks; '!!' = missed)")
    lines.append("")
    pct = lambda x: f(None if x is None else 100 * x, " %")
    lines.append(f"{'Resource':<10}{'servers':>8}{'busy (min)':>12}{'util.':>9}{'util. own period':>18}")
    for name, res in k["resources"].items():
        lines.append(f"{name:<10}{res['servers']:>8}{f(res['busy_min']):>12}{pct(res['utilization']):>9}"
                     f"{pct(res['active_utilization']):>18}")
    lines.append("          (util. = busy / (servers x on-blocks..last exit); own period: see kpis.py)")
    for cid, c in k["carousels"].items():
        lines.append(f"Carousel {cid}      peak {c['peak_bags_on_belt']}/{c['capacity_bags']} bags "
                     f"(avg {c['avg_bags_on_belt']:.1f}), belt full {f(c['belt_full_blocking_min'], ' min')}, "
                     f"peak crowd {c['peak_waiting_pax']} pax, {c['missed_grabs']} missed grabs")
    return "\n".join(lines)
