"""The SimPy model: ramp, carts, belt loading, carousel, passport, passengers.

Process overview (PLAN.md §4.1):

    BAG SIDE  (per flight)
      ramp()        door opens, starts the agents and the cart dispatcher
      agent()       takes the next bag from the hold, unloads it
      dispatcher()  fills the cart at the stand, sends it when full / hold empty / timer
      cart_trip()   drives to the hall, empties the cart, drives back
    BAG SIDE  (per carousel)
      loader()      takes a bag from the hall, waits for space, puts it on the belt
      bag_on_belt() waits for the owner, then tries to grab at each pass

    PASSENGER SIDE
      passenger()   deplane -> walk -> passport queue + booth -> walk -> wait -> exit

The engine only records events (``trace.TraceRecorder``); KPIs are computed
afterwards from the trace (``kpis.py``). No pygame/streamlit here.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import simpy

from . import carousel as belt
from .config import CarouselConfig, Config
from .distributions import Distribution, RandomStreams, parse_distribution
from .entities import Bag, Cart, Flight, Passenger
from .trace import Trace, TraceRecorder

TRACE_FORMAT_VERSION = 1


class Streams:
    """Fixed names of the random streams.

    NEVER rename one: the name is part of the seed, so a new name gives new
    numbers and breaks comparisons with earlier results. Add new names instead.
    """

    N_BAGS = "pax.n_bags"
    PRIORITY = "pax.priority"
    WALK_TO_PASSPORT = "pax.walk_to_passport"
    WALK_TO_CAROUSEL = "pax.walk_to_carousel"
    BELT_POSITION = "pax.belt_position"
    PASSPORT_SERVICE = "passport.service"
    DOOR_OPEN = "ramp.door_open"
    HOLD_ORDER = "ramp.hold_order"
    UNLOAD = "ramp.unload"
    CART_TO_HALL = "carts.to_hall"
    CART_RETURN = "carts.return"
    BELT_LOAD = "belt.load"
    GRAB = "belt.grab"          # used through substream(GRAB, bag.index): one sequence per bag

    @classmethod
    def all(cls) -> list[str]:
        return [v for k, v in vars(cls).items() if k.isupper()]


# --------------------------------------------------------------------------- #
# Building the entities (all per-entity random values are drawn here)
# --------------------------------------------------------------------------- #

def _belt_position_distribution(cfg: Config, carousel: CarouselConfig) -> Distribution:
    setting = cfg.passengers.position_on_belt
    if setting == "uniform":
        return parse_distribution(f"unif(0, {carousel.length_m})")
    if setting == "near_entrance":
        return parse_distribution(f"tri(0, 0, {carousel.length_m / 2})")
    return setting  # a Distribution in metres


def build_flights(cfg: Config, streams: RandomStreams) -> list[Flight]:
    """Create flights, passengers and bags, drawing their random attributes.

    Draws happen in id order, one stream per attribute, so passenger k gets
    the same values in every scenario that has at least k passengers.
    """
    pax_cfg = cfg.passengers
    flights: list[Flight] = []
    pax_counter = bag_counter = 0

    for fcfg in cfg.flights:
        flight = Flight(config=fcfg, door_open_delay=cfg.ramp.door_open_delay.sample(streams[Streams.DOOR_OPEN]))
        carousel = cfg.carousel(fcfg.carousel)
        position_dist = _belt_position_distribution(cfg, carousel)

        for _ in range(fcfg.n_pax):
            pax_counter += 1
            pax = Passenger(
                id=f"P{pax_counter:04d}",
                flight_id=fcfg.id,
                carousel_id=fcfg.carousel,
                n_bags=pax_cfg.bags_per_pax.sample(streams[Streams.N_BAGS]),
                priority=bool(streams[Streams.PRIORITY].random() < pax_cfg.priority_share),
                walk_to_passport=pax_cfg.walk_to_passport.sample(streams[Streams.WALK_TO_PASSPORT]),
                passport_service=cfg.passport.service.sample(streams[Streams.PASSPORT_SERVICE]),
                walk_to_carousel=pax_cfg.walk_to_carousel.sample(streams[Streams.WALK_TO_CAROUSEL]),
                belt_position=position_dist.sample(streams[Streams.BELT_POSITION]) % carousel.length_m,
            )
            for _ in range(pax.n_bags):
                bag_counter += 1
                pax.bags.append(Bag(
                    id=f"B{bag_counter:05d}",
                    index=bag_counter,
                    owner=pax,
                    flight_id=fcfg.id,
                    priority=pax.priority,
                    unload_time=cfg.ramp.unload_per_bag.sample(streams[Streams.UNLOAD]),
                    load_time=cfg.belt_loading.load_per_bag.sample(streams[Streams.BELT_LOAD]),
                ))
            flight.passengers.append(pax)
        flights.append(flight)
    return flights


# --------------------------------------------------------------------------- #
# Run-time state of one carousel
# --------------------------------------------------------------------------- #

@dataclass
class CarouselState:
    config: CarouselConfig
    hall: simpy.Store           # bags waiting in the hall, first in first out
    free_places: simpy.Container  # free places on the belt (level 0 = belt full)

    @property
    def id(self) -> int:
        return self.config.id


# --------------------------------------------------------------------------- #
# The model
# --------------------------------------------------------------------------- #

class BaggageModel:
    """One simulation run. Use :func:`simulate` unless you need the internals."""

    def __init__(self, config: Config, seed: int | None = None, streams: RandomStreams | None = None):
        self.cfg = config
        self.seed = config.seed if seed is None else seed
        self.streams = streams if streams is not None else RandomStreams(self.seed)
        self.env = simpy.Environment()
        self.rec = TraceRecorder()

        self.flights = build_flights(config, self.streams)

        # Passport control: shared by all flights. Booth ids are handed out
        # explicitly so the trace (and the animation) knows which booth served whom.
        self.booths = simpy.Resource(self.env, capacity=config.passport.booths)
        self.free_booths = list(range(1, config.passport.booths + 1))

        self.carousels = {
            c.id: CarouselState(
                config=c,
                hall=simpy.Store(self.env),
                free_places=simpy.Container(self.env, capacity=c.capacity_bags, init=c.capacity_bags),
            )
            for c in config.carousels
        }

        for flight in self.flights:
            for pax in flight.passengers:
                pax.arrived_at_carousel = self.env.event()
                pax.all_bags_picked = self.env.event()

        self.pax_remaining = sum(len(f.passengers) for f in self.flights)
        self.all_exited = self.env.event()

    # ----- helpers ---------------------------------------------------------

    def record(self, entity: str, id: str, event: str, flight: str = "", ref="", x: float = math.nan) -> None:
        self.rec.record(self.env.now, entity, id, event, flight, ref, x)

    def _passenger_left(self) -> None:
        self.pax_remaining -= 1
        if self.pax_remaining == 0:
            self.all_exited.succeed()

    # ----- run -------------------------------------------------------------

    def run(self) -> Trace:
        env = self.env
        for flight in self.flights:
            env.process(self.flight_arrival(flight))
        for state in self.carousels.values():
            for k in range(1, self.cfg.belt_loading.loaders + 1):
                env.process(self.loader(state, f"L{state.id}-{k}"))

        horizon = self.cfg.sim.horizon_min * 60.0
        env.run(until=env.any_of([self.all_exited, env.timeout(horizon)]))
        return Trace(events=self.rec.to_frame(), meta=self._metadata())

    # ----- flight / passengers --------------------------------------------

    def flight_arrival(self, flight: Flight):
        yield self.env.timeout(flight.on_blocks_s)
        self.record("flight", flight.id, "on_blocks", flight.id, flight.carousel_id)

        # One door: priority passengers first, then the others, in id order.
        order = sorted(flight.passengers, key=lambda p: not p.priority)
        headway = 60.0 / self.cfg.passengers.deplane_rate_per_min
        for k, pax in enumerate(order):
            self.env.process(self.passenger(pax, deplane_at=self.env.now + (k + 1) * headway))

        self.env.process(self.ramp(flight))

    def passenger(self, pax: Passenger, deplane_at: float):
        env = self.env
        yield env.timeout(deplane_at - env.now)
        self.record("pax", pax.id, "deplaned", pax.flight_id)

        yield env.timeout(pax.walk_to_passport)
        self.record("pax", pax.id, "arrive_passport_queue", pax.flight_id)

        with self.booths.request() as request:
            yield request
            booth = self.free_booths.pop(self.free_booths.index(min(self.free_booths)))
            self.record("pax", pax.id, "start_passport", pax.flight_id, f"K{booth}")
            yield env.timeout(pax.passport_service)
            self.record("pax", pax.id, "end_passport", pax.flight_id, f"K{booth}")
            self.free_booths.append(booth)

        yield env.timeout(pax.walk_to_carousel)
        if pax.n_bags == 0:
            self.record("pax", pax.id, "exit", pax.flight_id)   # walks straight through the hall
        else:
            self.record("pax", pax.id, "arrive_carousel", pax.flight_id, pax.carousel_id, pax.belt_position)
            pax.arrived_at_carousel.succeed()
            yield pax.all_bags_picked
            self.record("pax", pax.id, "exit", pax.flight_id)
        self._passenger_left()

    # ----- ramp and carts --------------------------------------------------

    def ramp(self, flight: Flight):
        env = self.env
        yield env.timeout(flight.door_open_delay)
        self.record("flight", flight.id, "door_open", flight.id, flight.carousel_id)

        bags = flight.bags
        if not bags:
            self.record("flight", flight.id, "hold_empty", flight.id, flight.carousel_id)
            return

        if self.cfg.ramp.hold_order == "random":
            rng = self.streams[Streams.HOLD_ORDER]
            bags = [bags[i] for i in rng.permutation(len(bags))]
        if self.cfg.ramp.priority_first:
            bags = sorted(bags, key=lambda b: not b.priority)   # stable: keeps the order otherwise

        hold = deque(bags)
        unloaded = simpy.Store(env)      # bags next to the aircraft, waiting for a cart
        stand = simpy.Store(env)         # empty carts at the stand
        for k in range(1, self.cfg.carts.count + 1):
            stand.put(Cart(id=f"{flight.id}-C{k}", flight_id=flight.id, capacity=self.cfg.carts.capacity))

        progress = {"unloaded": 0}
        for k in range(1, self.cfg.ramp.agents + 1):
            env.process(self.agent(flight, f"{flight.id}-A{k}", hold, unloaded, progress, len(bags)))
        env.process(self.dispatcher(flight, unloaded, stand, len(bags)))

    def agent(self, flight: Flight, agent_id: str, hold: deque, unloaded: simpy.Store,
              progress: dict, n_bags: int):
        while hold:
            bag = hold.popleft()
            yield self.env.timeout(bag.unload_time)
            self.record("bag", bag.id, "unloaded", flight.id, agent_id, bag.unload_time)
            unloaded.put(bag)
            progress["unloaded"] += 1
            if progress["unloaded"] == n_bags:
                self.record("flight", flight.id, "hold_empty", flight.id, flight.carousel_id)

    def dispatcher(self, flight: Flight, unloaded: simpy.Store, stand: simpy.Store, n_bags: int):
        """Fill the cart at the stand; send it when full, when every bag is on
        a cart, or (rule 'timer') dispatch_after_s after its first bag."""
        env = self.env
        carts_cfg = self.cfg.carts
        on_carts = 0
        while on_carts < n_bags:
            cart: Cart = yield stand.get()
            first_bag_at = None
            while len(cart.bags) < cart.capacity and on_carts < n_bags:
                request = unloaded.get()
                if carts_cfg.dispatch_rule == "timer" and first_bag_at is not None:
                    remaining = first_bag_at + carts_cfg.dispatch_after_s - env.now
                    if remaining > 0:
                        yield request | env.timeout(remaining)
                    if not request.triggered:
                        request.cancel()
                        break                      # timer expired: send the cart as it is
                else:
                    yield request
                bag = request.value
                cart.bags.append(bag)
                on_carts += 1
                first_bag_at = env.now if first_bag_at is None else first_bag_at
                self.record("bag", bag.id, "on_cart", flight.id, cart.id)
            env.process(self.cart_trip(flight, cart, stand))

    def cart_trip(self, flight: Flight, cart: Cart, stand: simpy.Store):
        env = self.env
        carousel = self.carousels[flight.carousel_id]
        cart.trips += 1

        self.record("cart", cart.id, "depart_to_hall", flight.id, carousel.id, len(cart.bags))
        for bag in cart.bags:
            self.record("bag", bag.id, "cart_depart", flight.id, cart.id)
        yield env.timeout(self.cfg.carts.travel_to_hall.sample(self.streams[Streams.CART_TO_HALL]))

        self.record("cart", cart.id, "arrive_hall", flight.id, carousel.id)
        for bag in cart.bags:
            self.record("bag", bag.id, "arrive_hall", flight.id, carousel.id)
            carousel.hall.put(bag)
        cart.bags = []
        self.record("cart", cart.id, "unloaded", flight.id, carousel.id)

        self.record("cart", cart.id, "depart_to_apron", flight.id, carousel.id)
        yield env.timeout(self.cfg.carts.return_trip.sample(self.streams[Streams.CART_RETURN]))
        self.record("cart", cart.id, "arrive_apron", flight.id, carousel.id)
        stand.put(cart)

    # ----- belt ------------------------------------------------------------

    def loader(self, carousel: CarouselState, loader_id: str):
        env = self.env
        while True:
            bag: Bag = yield carousel.hall.get()
            yield env.timeout(bag.load_time)
            blocked = carousel.free_places.level == 0
            if blocked:
                self.record("loader", loader_id, "block_start", "", carousel.id)
            yield carousel.free_places.get(1)
            if blocked:
                self.record("loader", loader_id, "block_end", "", carousel.id)
            self.record("bag", bag.id, "on_belt", bag.flight_id, carousel.id, bag.load_time)
            env.process(self.bag_on_belt(bag, carousel))

    def bag_on_belt(self, bag: Bag, carousel: CarouselState):
        """The bag circulates; at each pass in front of its (present) owner,
        the owner grabs it with probability p_grab, otherwise it goes round again."""
        env = self.env
        cfg = carousel.config
        owner = bag.owner
        t0 = env.now

        if not owner.arrived_at_carousel.triggered:
            yield owner.arrived_at_carousel     # bag circulates, owner absent

        # Each bag has its own sequence of grab draws ("luck"): bag k gets the
        # same sequence in every scenario, whatever order the passes happen in.
        grab_rng = self.streams.substream(Streams.GRAB, bag.index)
        p_grab = self.cfg.passengers.grab_probability
        for tp in belt.pass_times(t0, owner.belt_position, env.now, cfg.speed_mps, cfg.length_m):
            yield env.timeout(max(0.0, tp - env.now))
            if grab_rng.random() < p_grab:
                break
            self.record("bag", bag.id, "missed", bag.flight_id, owner.id, owner.belt_position)

        self.record("bag", bag.id, "picked", bag.flight_id, owner.id, owner.belt_position)
        yield carousel.free_places.put(1)
        owner.bags_picked += 1
        if owner.bags_picked == owner.n_bags:
            owner.all_bags_picked.succeed()

    # ----- metadata --------------------------------------------------------

    def _metadata(self) -> dict:
        cfg = self.cfg
        return {
            "format_version": TRACE_FORMAT_VERSION,
            "scenario": cfg.name,
            "description": cfg.description,
            "seed": self.seed,
            "completed": self.all_exited.triggered,
            "end_time_s": self.env.now,
            "config": cfg.model_dump(mode="json"),
            "layout": {
                "carousels": [
                    {"id": c.id, "length_m": c.length_m, "speed_mps": c.speed_mps,
                     "capacity_bags": c.capacity_bags, "lap_time_s": c.lap_time_s}
                    for c in cfg.carousels
                ],
                "flights": [
                    {"id": f.id, "aircraft": f.config.aircraft, "on_blocks_s": f.on_blocks_s,
                     "n_pax": len(f.passengers), "n_bags": len(f.bags),
                     "carousel": f.carousel_id, "color": f.config.color}
                    for f in self.flights
                ],
            },
            "passengers": [
                {"id": p.id, "flight": p.flight_id, "carousel": p.carousel_id, "n_bags": p.n_bags,
                 "priority": p.priority, "belt_position_m": p.belt_position}
                for f in self.flights for p in f.passengers
            ],
            "bags": [
                {"id": b.id, "owner": b.owner.id, "flight": b.flight_id, "priority": b.priority}
                for f in self.flights for b in f.bags
            ],
            "streams": Streams.all(),
        }


def simulate(config: Config, seed: int | None = None, streams: RandomStreams | None = None) -> Trace:
    """Run one replication and return its trace."""
    return BaggageModel(config, seed=seed, streams=streams).run()
