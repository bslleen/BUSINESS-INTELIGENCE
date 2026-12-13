"""Probability distributions written as short strings in the YAML config.

Supported forms (all times in seconds):

    const(x)                 always x
    unif(a, b)               uniform on [a, b]
    exp(mean)                exponential with the given MEAN (not rate)
    tri(min, mode, max)      triangular
    norm(mean, sd)           normal

Any form can take optional truncation bounds as keywords::

    norm(300, 90, min=60)    normal, resampled until the value is >= 60

Truncation uses rejection sampling: draw, and draw again while the value is
outside [min, max]. This gives the exact truncated distribution.

Sampling method (course Ch. III, "échantillonnage"):
    - exp and tri use the inverse-transform method: draw U ~ U(0,1), return F⁻¹(U).
    - unif uses a + (b - a) * U.
    - norm uses NumPy's normal generator (no closed-form F⁻¹).

There is no global RNG anywhere: every ``sample`` call receives an explicit
``numpy.random.Generator``. ``RandomStreams`` hands out one generator per
named process so that scenarios can share common random numbers.
"""

from __future__ import annotations

import math
import re
import zlib
from dataclasses import dataclass, field
from typing import Mapping

import numpy as np


class DistributionError(ValueError):
    """Raised when a distribution string cannot be parsed or is invalid."""


# --------------------------------------------------------------------------- #
# Continuous distributions
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class Distribution:
    """A parsed distribution. Build it with :func:`parse_distribution`."""

    kind: str                       # "const" | "unif" | "exp" | "tri" | "norm"
    params: tuple[float, ...]
    lower: float | None = None      # truncation bound (inclusive), or None
    upper: float | None = None
    spec: str = field(default="", compare=False)  # original text, for display / YAML export

    # Rejection sampling gives up after this many tries (means the bounds
    # cut away almost all of the probability mass, which is a config error).
    MAX_REJECTIONS = 10_000

    # ----- sampling --------------------------------------------------------

    def _draw_untruncated(self, rng: np.random.Generator) -> float:
        p = self.params
        if self.kind == "const":
            return p[0]
        if self.kind == "unif":
            a, b = p
            return a + (b - a) * rng.random()
        if self.kind == "exp":
            # Inverse transform: F(x) = 1 - exp(-x/m)  =>  x = -m * ln(1 - U)
            (mean,) = p
            return -mean * math.log(1.0 - rng.random())
        if self.kind == "tri":
            return _triangular_inverse(rng.random(), *p)
        if self.kind == "norm":
            mean, sd = p
            return float(rng.normal(mean, sd))
        raise AssertionError(f"unknown kind {self.kind!r}")  # parser prevents this

    def sample(self, rng: np.random.Generator) -> float:
        """Draw one value, respecting the truncation bounds if any."""
        for _ in range(self.MAX_REJECTIONS):
            x = self._draw_untruncated(rng)
            if (self.lower is None or x >= self.lower) and (self.upper is None or x <= self.upper):
                return x
        raise DistributionError(
            f"{self.spec or self.kind}: could not draw a value inside "
            f"[{self.lower}, {self.upper}] after {self.MAX_REJECTIONS} tries; "
            f"the truncation bounds are too tight"
        )

    def sample_many(self, rng: np.random.Generator, n: int) -> np.ndarray:
        """Draw ``n`` values (convenience for tests and RNG checks)."""
        return np.array([self.sample(rng) for _ in range(n)])

    # ----- theoretical moments (untruncated) -------------------------------

    @property
    def mean(self) -> float:
        """Mean of the *untruncated* distribution."""
        p = self.params
        return {
            "const": lambda: p[0],
            "unif": lambda: (p[0] + p[1]) / 2,
            "exp": lambda: p[0],
            "tri": lambda: (p[0] + p[1] + p[2]) / 3,
            "norm": lambda: p[0],
        }[self.kind]()

    @property
    def variance(self) -> float:
        """Variance of the *untruncated* distribution."""
        p = self.params
        if self.kind == "const":
            return 0.0
        if self.kind == "unif":
            return (p[1] - p[0]) ** 2 / 12
        if self.kind == "exp":
            return p[0] ** 2
        if self.kind == "tri":
            a, c, b = p
            return (a * a + b * b + c * c - a * b - a * c - b * c) / 18
        return p[1] ** 2  # norm

    @property
    def is_truncated(self) -> bool:
        return self.lower is not None or self.upper is not None

    def __str__(self) -> str:
        return self.spec or f"{self.kind}{self.params}"


def _triangular_inverse(u: float, a: float, c: float, b: float) -> float:
    """Inverse CDF of the triangular distribution tri(a=min, c=mode, b=max).

    F(c) = (c - a) / (b - a) splits the two branches:
        u <  F(c):  x = a + sqrt(u (b - a)(c - a))
        u >= F(c):  x = b - sqrt((1 - u)(b - a)(b - c))
    """
    if a == b:
        return a
    fc = (c - a) / (b - a)
    if u < fc:
        return a + math.sqrt(u * (b - a) * (c - a))
    return b - math.sqrt((1.0 - u) * (b - a) * (b - c))


# --------------------------------------------------------------------------- #
# Parser
# --------------------------------------------------------------------------- #

_N_ARGS = {"const": 1, "unif": 2, "exp": 1, "tri": 3, "norm": 2}
_PATTERN = re.compile(r"^\s*([a-z]+)\s*\((.*)\)\s*$")


def _to_float(token: str, spec: str) -> float:
    try:
        value = float(token)
    except ValueError:
        raise DistributionError(f"{spec!r}: {token.strip()!r} is not a number") from None
    if not math.isfinite(value):
        raise DistributionError(f"{spec!r}: {token.strip()!r} must be a finite number")
    return value


def parse_distribution(spec: str) -> Distribution:
    """Parse a string like ``"tri(3, 4, 6)"`` or ``"norm(300, 90, min=60)"``."""
    if not isinstance(spec, str):
        raise DistributionError(f"a distribution must be a string like 'exp(75)', got {spec!r}")

    match = _PATTERN.match(spec)
    if not match:
        raise DistributionError(
            f"{spec!r}: expected the form name(arg, ...), e.g. 'tri(3, 4, 6)'"
        )
    kind, body = match.group(1), match.group(2)
    if kind not in _N_ARGS:
        raise DistributionError(
            f"{spec!r}: unknown distribution {kind!r}; use one of {', '.join(_N_ARGS)}"
        )

    positional: list[float] = []
    bounds: dict[str, float] = {}
    tokens = [t.strip() for t in body.split(",")] if body.strip() else []
    for token in tokens:
        if "=" in token:
            key, value = (s.strip() for s in token.split("=", 1))
            if key not in ("min", "max"):
                raise DistributionError(f"{spec!r}: unknown keyword {key!r}; only min= and max= are allowed")
            if key in bounds:
                raise DistributionError(f"{spec!r}: {key}= given twice")
            bounds[key] = _to_float(value, spec)
        else:
            if bounds:
                raise DistributionError(f"{spec!r}: positional arguments must come before min=/max=")
            positional.append(_to_float(token, spec))

    if len(positional) != _N_ARGS[kind]:
        raise DistributionError(
            f"{spec!r}: {kind} takes {_N_ARGS[kind]} argument(s), got {len(positional)}"
        )

    _check_params(kind, positional, spec)

    lower, upper = bounds.get("min"), bounds.get("max")
    if lower is not None and upper is not None and lower > upper:
        raise DistributionError(f"{spec!r}: min ({lower}) is greater than max ({upper})")

    return Distribution(kind=kind, params=tuple(positional), lower=lower, upper=upper, spec=spec.strip())


def _check_params(kind: str, p: list[float], spec: str) -> None:
    if kind == "unif" and not p[0] < p[1]:
        raise DistributionError(f"{spec!r}: unif(a, b) needs a < b")
    if kind == "exp" and not p[0] > 0:
        raise DistributionError(f"{spec!r}: exp(mean) needs mean > 0")
    if kind == "tri":
        a, c, b = p
        if not (a <= c <= b and a < b):
            raise DistributionError(f"{spec!r}: tri(min, mode, max) needs min <= mode <= max and min < max")
    if kind == "norm" and not p[1] > 0:
        raise DistributionError(f"{spec!r}: norm(mean, sd) needs sd > 0")


# --------------------------------------------------------------------------- #
# Discrete distribution (e.g. number of bags per passenger)
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class DiscreteDistribution:
    """A finite discrete distribution {value: probability}."""

    values: tuple[int, ...]
    probs: tuple[float, ...]

    TOLERANCE = 1e-6

    @classmethod
    def from_mapping(cls, mapping: Mapping) -> "DiscreteDistribution":
        if not mapping:
            raise DistributionError("a discrete distribution needs at least one value")
        items = []
        for key, prob in mapping.items():
            try:
                items.append((int(key), prob))
            except (TypeError, ValueError):
                raise DistributionError(f"value {key!r} is not an integer") from None
        values, probs = [], []
        for value, prob in sorted(items):
            if value < 0:
                raise DistributionError(f"value {value} must be >= 0")
            prob = float(prob)
            if prob < 0:
                raise DistributionError(f"probability of {value} is negative ({prob})")
            values.append(value)
            probs.append(prob)
        total = sum(probs)
        if abs(total - 1.0) > cls.TOLERANCE:
            raise DistributionError(f"probabilities must sum to 1, they sum to {total:g}")
        return cls(tuple(values), tuple(probs))

    def sample(self, rng: np.random.Generator) -> int:
        # Inverse transform on the cumulative probabilities.
        u = rng.random()
        cumulative = 0.0
        for value, prob in zip(self.values, self.probs):
            cumulative += prob
            if u < cumulative:
                return value
        return self.values[-1]  # guards against rounding when u is very close to 1

    @property
    def mean(self) -> float:
        return sum(v * p for v, p in zip(self.values, self.probs))

    def as_dict(self) -> dict[int, float]:
        return dict(zip(self.values, self.probs))


# --------------------------------------------------------------------------- #
# Random number streams
# --------------------------------------------------------------------------- #

class RandomStreams:
    """One independent ``numpy.random.Generator`` (PCG64) per named stream.

    Each stream's seed depends only on ``(seed, name)``, never on the order in
    which streams are requested. So adding a new stream, or using one stream
    more often in a scenario, never shifts the numbers of the other streams.
    This is what makes common random numbers (CRN) work across scenarios.

        streams = RandomStreams(seed=1)
        service = streams["passport_service"]
    """

    def __init__(self, seed: int):
        if not isinstance(seed, int) or seed < 0:
            raise ValueError(f"seed must be a non-negative integer, got {seed!r}")
        self.seed = seed
        self._streams: dict[str, np.random.Generator] = {}

    @staticmethod
    def _key(name: str) -> int:
        # crc32 is stable across Python runs (unlike hash()).
        return zlib.crc32(name.encode("utf-8"))

    def __getitem__(self, name: str) -> np.random.Generator:
        if name not in self._streams:
            seq = np.random.SeedSequence(entropy=self.seed, spawn_key=(self._key(name),))
            self._streams[name] = np.random.Generator(np.random.PCG64(seq))
        return self._streams[name]

    def substream(self, name: str, index: int) -> np.random.Generator:
        """A generator of its own for entity number ``index`` of a named stream.

        Its numbers depend only on ``(seed, name, index)``: bag k gets the same
        sequence in every scenario, whatever happens to the other bags. The
        named stream ``self[name]`` itself is not consumed.
        """
        if not isinstance(index, int) or index < 0:
            raise ValueError(f"index must be a non-negative integer, got {index!r}")
        seq = np.random.SeedSequence(entropy=self.seed, spawn_key=(self._key(name), index))
        return np.random.Generator(np.random.PCG64(seq))

    def names(self) -> list[str]:
        return sorted(self._streams)
