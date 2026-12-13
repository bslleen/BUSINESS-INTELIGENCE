"""Validated configuration: pydantic models, YAML loading and scenario merging.

A config file is plain YAML (see ``configs/baseline.yaml``). A scenario file
only lists what changes, and points to its parent with ``extends``::

    extends: ../baseline.yaml       # path relative to this file
    name: s1_more_agents
    description: Ramp agents 3 -> 5
    ramp:
      agents: 5

Merge rule (``deep_merge``): mappings are merged key by key, everything else
(numbers, strings, *lists*) replaces the parent value. So a scenario that
changes ``flights`` or ``carousels`` must list all of them.

Every time distribution is written as a string (``"tri(3, 4, 6)"``) and is
parsed into a :class:`~baggage.distributions.Distribution` during validation,
so a typo is caught when the file is loaded, not in the middle of a run.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PlainSerializer,
    PlainValidator,
    ValidationError,
    model_validator,
)

from .distributions import (
    DiscreteDistribution,
    Distribution,
    DistributionError,
    parse_distribution,
)


class ConfigError(ValueError):
    """A config file is missing, unreadable, or does not pass validation."""


# --------------------------------------------------------------------------- #
# Custom field types
# --------------------------------------------------------------------------- #

def _validate_duration(value: Any) -> Distribution:
    """Parse a time distribution and make sure it can never go negative."""
    dist = value if isinstance(value, Distribution) else parse_distribution(value)
    p = dist.params
    lowest_possible = {
        "const": p[0],
        "unif": p[0],
        "tri": p[0],
        "exp": 0.0,
        "norm": float("-inf"),
    }[dist.kind]
    if dist.lower is not None:
        lowest_possible = max(lowest_possible, dist.lower)
    if lowest_possible < 0:
        hint = " (add a bound, e.g. 'norm(300, 90, min=60)')" if dist.kind == "norm" else ""
        raise DistributionError(f"{dist}: a duration cannot be negative{hint}")
    return dist


BELT_POSITION_KEYWORDS = ("uniform", "near_entrance")


def _validate_belt_position(value: Any) -> str | Distribution:
    """'uniform', 'near_entrance', or a distribution in metres (e.g. 'const(30)')."""
    if isinstance(value, Distribution) or value in BELT_POSITION_KEYWORDS:
        return value
    if isinstance(value, str) and "(" in value:
        return parse_distribution(value)
    raise DistributionError(
        f"{value!r}: use 'uniform', 'near_entrance' or a distribution in metres such as 'const(30)'"
    )


def _validate_discrete(value: Any) -> DiscreteDistribution:
    if isinstance(value, DiscreteDistribution):
        return value
    if not isinstance(value, dict):
        raise DistributionError(f"expected a mapping like {{0: 0.25, 1: 0.55, 2: 0.20}}, got {value!r}")
    return DiscreteDistribution.from_mapping(value)


# A duration in seconds, written as a distribution string in YAML.
Duration = Annotated[
    Distribution,
    PlainValidator(_validate_duration),
    PlainSerializer(lambda d: d.spec, return_type=str),
]

# A discrete distribution {value: probability}.
Discrete = Annotated[
    DiscreteDistribution,
    PlainValidator(_validate_discrete),
    PlainSerializer(lambda d: d.as_dict(), return_type=dict),
]

# Where a passenger stands along the belt.
BeltPosition = Annotated[
    Any,
    PlainValidator(_validate_belt_position),
    PlainSerializer(lambda v: v.spec if isinstance(v, Distribution) else v, return_type=str),
]

Probability = Annotated[float, Field(ge=0.0, le=1.0)]


class _Strict(BaseModel):
    """Base model: unknown keys are an error (catches typos like 'agnets')."""

    model_config = ConfigDict(extra="forbid", frozen=True)


# --------------------------------------------------------------------------- #
# Sections of the config (one class per YAML section, see PLAN.md §4.4)
# --------------------------------------------------------------------------- #

class SimSettings(_Strict):
    horizon_min: float = Field(180, gt=0, description="Safety stop; a run normally ends when every passenger has left")
    time_unit: Literal["seconds"] = "seconds"


class FlightConfig(_Strict):
    id: str = Field(min_length=1)
    aircraft: str = Field(min_length=1)
    on_blocks_min: float = Field(ge=0, description="On-blocks time, minutes after the start of the simulation")
    n_pax: int = Field(gt=0)
    carousel: int = Field(description="Id of the carousel this flight's bags are delivered to")
    color: str | None = Field(None, pattern=r"^#[0-9A-Fa-f]{6}$", description="Optional display color (#RRGGBB)")


class PassengerConfig(_Strict):
    bags_per_pax: Discrete
    priority_share: Probability
    deplane_rate_per_min: float = Field(gt=0)
    walk_to_passport: Duration
    walk_to_carousel: Duration
    grab_probability: float = Field(gt=0.0, le=1.0)
    position_on_belt: BeltPosition = "uniform"


class PassportConfig(_Strict):
    booths: int = Field(ge=1)
    service: Duration


class RampConfig(_Strict):
    door_open_delay: Duration
    agents: int = Field(ge=1)
    unload_per_bag: Duration
    priority_first: bool = False
    hold_order: Literal["random", "passenger"] = "random"


class CartConfig(_Strict):
    count: int = Field(ge=1)
    capacity: int = Field(ge=1)
    travel_to_hall: Duration
    return_trip: Duration
    dispatch_rule: Literal["full_or_hold_empty", "timer"] = "full_or_hold_empty"
    dispatch_after_s: float | None = Field(None, gt=0)

    @model_validator(mode="after")
    def _timer_needs_delay(self) -> "CartConfig":
        if self.dispatch_rule == "timer" and self.dispatch_after_s is None:
            raise ValueError("dispatch_rule 'timer' needs dispatch_after_s (seconds)")
        return self


class BeltLoadingConfig(_Strict):
    loaders: int = Field(ge=1)
    load_per_bag: Duration


class CarouselConfig(_Strict):
    id: int
    length_m: float = Field(gt=0)
    speed_mps: float = Field(gt=0)
    capacity_bags: int = Field(ge=1)

    @property
    def lap_time_s(self) -> float:
        """Time for one full turn of the belt."""
        return self.length_m / self.speed_mps


class TargetConfig(_Strict):
    """Reference targets for first/last bag delivery (narrow-body).

    These are typical industry service levels used for comparison only,
    NOT official standards.
    """

    first_bag_min: float = Field(15, gt=0)
    last_bag_min: float = Field(30, gt=0)

    @model_validator(mode="after")
    def _order(self) -> "TargetConfig":
        if self.first_bag_min > self.last_bag_min:
            raise ValueError("first_bag_min must be <= last_bag_min")
        return self


class Config(_Strict):
    """A complete, validated simulation configuration."""

    name: str = "baseline"
    description: str = ""
    # Scenario files only: 'policy' = an operational change the airport can make,
    # compared with the baseline with a better/worse verdict; 'stress' = a change
    # of demand or conditions (no verdict). The baseline leaves it empty.
    kind: Literal["policy", "stress"] | None = None
    seed: int = Field(1, ge=0)
    lang: Literal["fr", "en"] = "fr"
    sim: SimSettings = SimSettings()
    flights: list[FlightConfig] = Field(min_length=1)
    passengers: PassengerConfig
    passport: PassportConfig
    ramp: RampConfig
    carts: CartConfig
    belt_loading: BeltLoadingConfig
    carousels: list[CarouselConfig] = Field(min_length=1)
    targets: TargetConfig = TargetConfig()

    @model_validator(mode="after")
    def _cross_checks(self) -> "Config":
        flight_ids = [f.id for f in self.flights]
        if len(set(flight_ids)) != len(flight_ids):
            raise ValueError(f"flight ids must be unique, got {flight_ids}")

        carousel_ids = [c.id for c in self.carousels]
        if len(set(carousel_ids)) != len(carousel_ids):
            raise ValueError(f"carousel ids must be unique, got {carousel_ids}")

        for flight in self.flights:
            if flight.carousel not in carousel_ids:
                raise ValueError(
                    f"flight {flight.id} uses carousel {flight.carousel}, "
                    f"but only carousels {carousel_ids} are defined"
                )
        return self

    def carousel(self, carousel_id: int) -> CarouselConfig:
        for c in self.carousels:
            if c.id == carousel_id:
                return c
        raise KeyError(carousel_id)

    def to_dict(self) -> dict:
        """Plain, YAML/JSON-friendly dict (distributions back to strings)."""
        return self.model_dump(mode="python")


# --------------------------------------------------------------------------- #
# Loading and merging
# --------------------------------------------------------------------------- #

def _is_discrete_distribution(value: Any) -> bool:
    """A mapping with integer keys, like bags_per_pax: {0: 0.25, 1: 0.55}."""
    return isinstance(value, dict) and bool(value) and all(isinstance(k, int) for k in value)


def deep_merge(base: dict, override: dict) -> dict:
    """Return ``base`` updated by ``override`` (neither input is modified).

    Mappings are merged recursively; any other value, including lists,
    replaces the base value. A discrete distribution (mapping with integer
    keys) is a single value and is replaced whole, never merged: merging
    {1: 1.0} into {0: 0.25, 1: 0.55, 2: 0.20} would break the probabilities.
    """
    result = copy.deepcopy(base)
    for key, value in override.items():
        if (isinstance(value, dict) and isinstance(result.get(key), dict)
                and not _is_discrete_distribution(value)):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _read_yaml(path: Path) -> dict:
    if not path.is_file():
        raise ConfigError(f"config file not found: {path}")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"{path}: invalid YAML\n{exc}") from None
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: the top level must be a mapping (key: value)")
    return data


def load_raw(path: str | Path, _chain: tuple[Path, ...] = ()) -> dict:
    """Read a YAML file and resolve its ``extends`` chain into one dict."""
    path = Path(path).resolve()
    if path in _chain:
        cycle = " -> ".join(p.name for p in (*_chain, path))
        raise ConfigError(f"circular 'extends': {cycle}")

    data = _read_yaml(path)
    parent = data.pop("extends", None)
    if parent is None:
        return data
    if not isinstance(parent, str):
        raise ConfigError(f"{path}: 'extends' must be a file path")
    base = load_raw(path.parent / parent, (*_chain, path))
    return deep_merge(base, data)


def _format_validation_error(path: Path, exc: ValidationError) -> str:
    lines = [f"invalid config {path} ({exc.error_count()} problem(s)):"]
    for err in exc.errors():
        where = ".".join(str(part) for part in err["loc"]) or "(top level)"
        message = err["msg"].removeprefix("Value error, ")
        lines.append(f"  - {where}: {message}")
        if err["type"] not in ("missing", "value_error") and "input" in err:
            lines.append(f"      got: {err['input']!r}")
    return "\n".join(lines)


def load_config(path: str | Path, overrides: dict | None = None) -> Config:
    """Load, merge and validate a config file.

    ``overrides`` (optional) is deep-merged last, e.g. ``{"seed": 7}``; the
    experiment runner and the dashboard use it.
    """
    path = Path(path)
    own_keys = _read_yaml(path.resolve())
    data = load_raw(path)
    # A scenario without its own name would inherit "baseline": use the file name.
    if "name" not in own_keys:
        data["name"] = path.stem
    if overrides:
        data = deep_merge(data, overrides)
    try:
        return Config.model_validate(data)
    except ValidationError as exc:
        raise ConfigError(_format_validation_error(path, exc)) from None
