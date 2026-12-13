"""Phase 1: distribution parsing, sampling, truncation and RNG streams."""

import math

import numpy as np
import pytest
from scipy import stats

from baggage.distributions import (
    DiscreteDistribution,
    DistributionError,
    RandomStreams,
    parse_distribution,
)

N = 50_000


@pytest.fixture
def rng():
    return np.random.default_rng(12345)


# ----------------------------------------------------------------- parsing --

@pytest.mark.parametrize(
    "spec, kind, params",
    [
        ("const(2)", "const", (2.0,)),
        ("unif(1, 3)", "unif", (1.0, 3.0)),
        ("exp(75)", "exp", (75.0,)),
        ("tri(3,4,6)", "tri", (3.0, 4.0, 6.0)),
        ("  tri( 60 , 90 , 150 ) ", "tri", (60.0, 90.0, 150.0)),
        ("norm(5, 1.5)", "norm", (5.0, 1.5)),
        ("norm(-1e2, 2.5e1)", "norm", (-100.0, 25.0)),
    ],
)
def test_parse_valid(spec, kind, params):
    d = parse_distribution(spec)
    assert d.kind == kind
    assert d.params == params
    assert not d.is_truncated


def test_parse_truncation_keywords():
    d = parse_distribution("norm(300, 90, min=60)")
    assert (d.lower, d.upper) == (60.0, None)
    d = parse_distribution("norm(0, 1, min=-1, max=1)")
    assert (d.lower, d.upper) == (-1.0, 1.0)


@pytest.mark.parametrize(
    "spec, fragment",
    [
        ("tri(3,4)", "takes 3 argument"),
        ("gamma(2, 3)", "unknown distribution"),
        ("exp(0)", "mean > 0"),
        ("exp(-5)", "mean > 0"),
        ("tri(5, 4, 6)", "min <= mode <= max"),
        ("tri(4, 4, 4)", "min < max"),
        ("unif(3, 1)", "a < b"),
        ("norm(1, 0)", "sd > 0"),
        ("norm(1, x)", "not a number"),
        ("exp(nan)", "finite"),
        ("exp 75", "expected the form"),
        ("norm(0, 1, min=2, max=1)", "greater than max"),
        ("norm(0, 1, lo=2)", "unknown keyword"),
        ("norm(0, min=1, 1)", "must come before"),
        ("norm(0, 1, min=1, min=2)", "given twice"),
    ],
)
def test_parse_invalid(spec, fragment):
    with pytest.raises(DistributionError, match=fragment):
        parse_distribution(spec)


def test_parse_rejects_non_string():
    with pytest.raises(DistributionError):
        parse_distribution(75)


def test_spec_is_kept_for_display():
    assert str(parse_distribution(" exp(75) ")) == "exp(75)"


# ---------------------------------------------------------------- sampling --

def test_const_is_constant(rng):
    assert set(parse_distribution("const(2.5)").sample_many(rng, 100)) == {2.5}


@pytest.mark.parametrize("spec", ["unif(1, 3)", "exp(75)", "tri(3, 4, 6)", "tri(60, 90, 150)", "norm(5, 1.5)"])
def test_sample_moments_match_theory(spec, rng):
    d = parse_distribution(spec)
    x = d.sample_many(rng, N)
    sd = math.sqrt(d.variance)
    # 5 standard errors: fails by chance with probability < 1e-6
    assert abs(x.mean() - d.mean) < 5 * sd / math.sqrt(N)
    assert x.std(ddof=1) == pytest.approx(sd, rel=0.03)


@pytest.mark.parametrize(
    "spec, scipy_dist",
    [
        ("exp(75)", stats.expon(scale=75)),
        ("tri(3, 4, 6)", stats.triang(c=(4 - 3) / (6 - 3), loc=3, scale=3)),
        ("tri(2, 2, 5)", stats.triang(c=0.0, loc=2, scale=3)),   # mode at min
        ("tri(2, 5, 5)", stats.triang(c=1.0, loc=2, scale=3)),   # mode at max
        ("unif(1, 3)", stats.uniform(loc=1, scale=2)),
        ("norm(5, 1.5)", stats.norm(loc=5, scale=1.5)),
    ],
)
def test_samplers_pass_ks_test(spec, scipy_dist, rng):
    """Inverse-transform samplers follow the theoretical CDF (KS test)."""
    x = parse_distribution(spec).sample_many(rng, 20_000)
    assert stats.kstest(x, scipy_dist.cdf).pvalue > 0.001


def test_truncation_respects_bounds(rng):
    d = parse_distribution("norm(300, 90, min=60)")
    x = d.sample_many(rng, N)
    assert x.min() >= 60


def test_truncation_matches_truncated_normal(rng):
    """Rejection sampling gives the exact truncated distribution."""
    d = parse_distribution("norm(0, 1, min=-0.5, max=2)")
    x = d.sample_many(rng, 20_000)
    assert -0.5 <= x.min() and x.max() <= 2
    reference = stats.truncnorm(a=-0.5, b=2, loc=0, scale=1)
    assert stats.kstest(x, reference.cdf).pvalue > 0.001
    assert x.mean() == pytest.approx(reference.mean(), abs=0.02)


def test_impossible_truncation_raises(rng):
    d = parse_distribution("norm(0, 1, min=50)")
    with pytest.raises(DistributionError, match="too tight"):
        d.sample(rng)


# ---------------------------------------------------------------- discrete --

def test_discrete_from_mapping_and_sampling(rng):
    d = DiscreteDistribution.from_mapping({2: 0.20, 0: 0.25, 1: 0.55})
    assert d.values == (0, 1, 2)
    assert d.mean == pytest.approx(0.95)
    x = np.array([d.sample(rng) for _ in range(N)])
    for value, prob in d.as_dict().items():
        assert (x == value).mean() == pytest.approx(prob, abs=0.01)


@pytest.mark.parametrize(
    "mapping, fragment",
    [
        ({0: 0.5, 1: 0.4}, "sum to 1"),
        ({0: 1.2, 1: -0.2}, "negative"),
        ({-1: 1.0}, ">= 0"),
        ({"a": 1.0}, "not an integer"),
        ({}, "at least one"),
    ],
)
def test_discrete_invalid(mapping, fragment):
    with pytest.raises(DistributionError, match=fragment):
        DiscreteDistribution.from_mapping(mapping)


# ----------------------------------------------------------------- streams --

def test_streams_reproducible():
    a = RandomStreams(7)["service"].random(5)
    b = RandomStreams(7)["service"].random(5)
    assert np.array_equal(a, b)


def test_streams_are_independent_of_request_order():
    """Common random numbers: a stream does not depend on which others exist."""
    s1 = RandomStreams(3)
    _ = s1["unload"].random(1000)          # use another stream a lot first
    x1 = s1["service"].random(10)

    s2 = RandomStreams(3)
    x2 = s2["service"].random(10)          # requested first, nothing else used
    assert np.array_equal(x1, x2)


def test_streams_differ_by_name_and_seed():
    s = RandomStreams(1)
    assert not np.array_equal(s["a"].random(5), s["b"].random(5))
    assert not np.array_equal(RandomStreams(1)["a"].random(5), RandomStreams(2)["a"].random(5))


def test_same_name_returns_same_generator():
    s = RandomStreams(1)
    assert s["x"] is s["x"]
    assert s.names() == ["x"]


def test_substreams_depend_only_on_seed_name_and_index():
    a = RandomStreams(5)
    _ = a["belt.grab"].random(100)                 # using the parent stream changes nothing
    _ = a.substream("belt.grab", 7).random(50)     # nor does using another index
    x = a.substream("belt.grab", 3).random(5)
    y = RandomStreams(5).substream("belt.grab", 3).random(5)
    assert np.array_equal(x, y)
    assert not np.array_equal(x, RandomStreams(5).substream("belt.grab", 4).random(5))
    assert not np.array_equal(x, RandomStreams(6).substream("belt.grab", 3).random(5))
    assert not np.array_equal(x, RandomStreams(5).substream("other", 3).random(5))


def test_substream_rejects_bad_index():
    with pytest.raises(ValueError):
        RandomStreams(1).substream("x", -1)


@pytest.mark.parametrize("bad", [-1, 1.5, "1"])
def test_streams_reject_bad_seed(bad):
    with pytest.raises(ValueError):
        RandomStreams(bad)
