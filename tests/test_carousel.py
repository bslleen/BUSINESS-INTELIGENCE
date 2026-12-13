"""Phase 2: the analytic carousel formulas (PLAN.md §4.3)."""

import itertools

import numpy as np
import pytest

from baggage.carousel import lap_time, next_pass_time, pass_times, position

# A simple belt: 100 m at 1 m/s, so one lap = 100 s and position = seconds since loading.
L, V = 100.0, 1.0


def test_lap_time():
    assert lap_time(100, 1) == 100
    assert lap_time(70, 0.45) == pytest.approx(155.5556, abs=1e-4)


def test_position_moves_and_wraps():
    assert position(185, 185, V, L) == 0           # at the loading point when loaded
    assert position(195, 185, V, L) == 10
    assert position(315, 185, V, L) == 30          # 130 m travelled -> one lap + 30 m


def test_first_pass():
    # loaded at t0 = 185, passenger at p = 30 m -> first pass at 185 + 30/1
    assert next_pass_time(185, 30, 0, V, L) == 215
    assert next_pass_time(185, 30, 185, V, L) == 215


def test_pass_exactly_at_t_counts():
    assert next_pass_time(185, 30, 215, V, L) == 215


def test_just_after_a_pass_waits_a_full_lap():
    assert next_pass_time(185, 30, 215.001, V, L) == 315


@pytest.mark.parametrize("t, expected", [(300, 315), (315, 315), (316, 415), (500, 515), (1014, 1015)])
def test_several_laps(t, expected):
    assert next_pass_time(185, 30, t, V, L) == expected


def test_pass_times_are_one_lap_apart():
    assert list(itertools.islice(pass_times(185, 30, 0, V, L), 4)) == [215, 315, 415, 515]
    assert list(itertools.islice(pass_times(185, 30, 316, V, L), 3)) == [415, 515, 615]


def test_position_zero_passes_at_loading_time():
    assert next_pass_time(50, 0, 50, V, L) == 50
    assert next_pass_time(50, 0, 51, V, L) == 150


def test_position_beyond_length_wraps():
    assert next_pass_time(0, 130, 0, V, L) == next_pass_time(0, 30, 0, V, L) == 30


def test_other_speed():
    # 70 m belt at 0.5 m/s: lap 140 s, passenger at 35 m -> 70 s after loading
    assert next_pass_time(10, 35, 0, 0.5, 70) == 80
    assert next_pass_time(10, 35, 81, 0.5, 70) == 220


def test_float_rounding_does_not_skip_a_lap():
    """t equal to a pass time computed in floating point must return that pass."""
    t0, p, v, length = 12.3, 17.9, 0.45, 70.0
    lap = length / v
    tp = t0 + p / v + 3 * lap
    assert next_pass_time(t0, p, tp, v, length) == pytest.approx(tp)


def test_bag_is_at_p_at_every_pass_time():
    """Property check: at the computed time the bag really is at position p,
    the time is >= t, and it is the FIRST such time (less than a lap later)."""
    rng = np.random.default_rng(0)
    for _ in range(2000):
        length = rng.uniform(20, 120)
        v = rng.uniform(0.2, 0.8)
        t0 = rng.uniform(0, 1000)
        p = rng.uniform(0, length)
        t = t0 + rng.uniform(0, 5000)
        tp = next_pass_time(t0, p, t, v, length)
        assert tp >= t - 1e-6
        assert tp - t < lap_time(length, v) + 1e-6
        x = position(tp, t0, v, length)
        assert min(abs(x - p), length - abs(x - p)) < 1e-6
