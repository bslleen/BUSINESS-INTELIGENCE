"""Entities of the model (PLAN.md §4.2): flights, passengers, bags, carts.

These are plain data holders. All random attributes are drawn once, when the
entity is created (see ``model.build_flights``), so that passenger k has the
same bags, walking times, service time, ... in every scenario (common random
numbers). The ``simpy.Event`` fields are attached by the model at run time.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import simpy

    from .config import FlightConfig


@dataclass
class Bag:
    id: str
    index: int              # 1, 2, 3, ... in creation order (selects the bag's own grab sequence)
    owner: "Passenger"
    flight_id: str
    priority: bool
    unload_time: float      # s, one agent unloading this bag
    load_time: float        # s, one loader putting it on the belt


@dataclass
class Passenger:
    id: str
    flight_id: str
    carousel_id: int
    n_bags: int
    priority: bool
    walk_to_passport: float     # s
    passport_service: float     # s
    walk_to_carousel: float     # s
    belt_position: float        # m along the belt, in [0, L)
    bags: list[Bag] = field(default_factory=list)

    # Set by the model at run time.
    arrived_at_carousel: "simpy.Event | None" = None
    all_bags_picked: "simpy.Event | None" = None
    bags_picked: int = 0


@dataclass
class Cart:
    id: str
    flight_id: str
    capacity: int
    bags: list[Bag] = field(default_factory=list)
    trips: int = 0


@dataclass
class Flight:
    config: "FlightConfig"
    door_open_delay: float      # s after on-blocks
    passengers: list[Passenger] = field(default_factory=list)

    @property
    def id(self) -> str:
        return self.config.id

    @property
    def on_blocks_s(self) -> float:
        return self.config.on_blocks_min * 60.0

    @property
    def carousel_id(self) -> int:
        return self.config.carousel

    @property
    def bags(self) -> list[Bag]:
        return [bag for pax in self.passengers for bag in pax.bags]
