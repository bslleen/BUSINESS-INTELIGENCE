"""Phase 1: config loading, validation, scenario merging and error messages."""

from pathlib import Path

import pytest

from baggage.config import Config, ConfigError, deep_merge, load_config, load_raw
from baggage.distributions import Distribution

ROOT = Path(__file__).resolve().parents[1]
BASELINE = ROOT / "configs" / "baseline.yaml"
SCENARIOS = sorted((ROOT / "configs" / "scenarios").glob("*.yaml"))


def write(tmp_path: Path, name: str, text: str) -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def scenario(tmp_path: Path, body: str) -> Path:
    """A scenario file in tmp_path that extends the real baseline."""
    return write(tmp_path, "scenario.yaml", f"extends: {BASELINE}\n{body}")


# ---------------------------------------------------------------- baseline --

def test_baseline_loads_with_expected_values():
    cfg = load_config(BASELINE)
    assert isinstance(cfg, Config)
    assert cfg.name == "baseline"
    assert cfg.seed == 1 and cfg.lang == "fr"
    assert [f.id for f in cfg.flights] == ["AH1001"]
    assert cfg.flights[0].n_pax == 160
    assert cfg.passengers.bags_per_pax.mean == pytest.approx(0.95)
    assert cfg.passport.booths == 6
    assert cfg.ramp.agents == 3
    assert cfg.carts.capacity == 40
    assert cfg.carousel(1).lap_time_s == pytest.approx(70 / 0.45)
    assert cfg.targets.first_bag_min == 15


def test_distributions_are_parsed_objects():
    cfg = load_config(BASELINE)
    d = cfg.passengers.walk_to_passport
    assert isinstance(d, Distribution)
    assert d.kind == "norm" and d.lower == 60
    assert cfg.passport.service.mean == 45


def test_to_dict_round_trips():
    cfg = load_config(BASELINE)
    data = cfg.to_dict()
    assert data["passport"]["service"] == "exp(45)"
    assert data["passengers"]["bags_per_pax"] == {0: 0.25, 1: 0.55, 2: 0.20}
    assert Config.model_validate(data) == cfg


def test_overrides_argument():
    cfg = load_config(BASELINE, overrides={"seed": 42, "passport": {"booths": 6}})
    assert cfg.seed == 42
    assert cfg.passport.booths == 6
    assert cfg.passport.service.spec == "exp(45)"   # sibling key kept


# --------------------------------------------------------------- scenarios --

def test_all_scenarios_load():
    assert len(SCENARIOS) == 9
    for path in SCENARIOS:
        cfg = load_config(path)
        assert cfg.name == path.stem


@pytest.mark.parametrize(
    "file, check",
    [
        ("s1_more_agents", lambda c: c.ramp.agents == 5),
        ("s2_bigger_carts", lambda c: (c.carts.count, c.carts.capacity) == (4, 60)),
        ("s3_priority_first", lambda c: c.ramp.priority_first is True),
        ("s4_two_flights_same_belt", lambda c: [f.carousel for f in c.flights] == [1, 1]),
        ("s5_two_flights_two_belts", lambda c: [f.carousel for f in c.flights] == [1, 2] and len(c.carousels) == 2),
        ("s6_fast_passport", lambda c: c.passport.booths == 8),
        ("s7_slow_passport", lambda c: c.passport.booths == 2),
        ("s8_congested_passport", lambda c: (c.passport.booths, c.passport.service.spec) == (4, "exp(75)")),
        ("s9_three_loaders", lambda c: c.belt_loading.loaders == 3),
    ],
)
def test_scenario_changes(file, check):
    cfg = load_config(ROOT / "configs" / "scenarios" / f"{file}.yaml")
    assert check(cfg)


def test_scenario_keeps_untouched_baseline_values():
    base = load_config(BASELINE)
    s1 = load_config(ROOT / "configs" / "scenarios" / "s1_more_agents.yaml")
    # Only ramp.agents (and name/description) differ.
    assert s1.ramp.unload_per_bag == base.ramp.unload_per_bag
    assert s1.ramp.door_open_delay == base.ramp.door_open_delay
    assert s1.passport == base.passport
    assert s1.carts == base.carts
    assert s1.flights == base.flights


def test_scenario_without_name_uses_file_stem(tmp_path):
    cfg = load_config(scenario(tmp_path, "ramp:\n  agents: 4\n"))
    assert cfg.name == "scenario"


def test_extends_chain(tmp_path):
    a = write(tmp_path, "a.yaml", f"extends: {BASELINE}\nramp:\n  agents: 4\n")
    b = write(tmp_path, "b.yaml", f"extends: {a.name}\ncarts:\n  count: 9\n")
    cfg = load_config(b)
    assert cfg.ramp.agents == 4 and cfg.carts.count == 9


def test_circular_extends(tmp_path):
    write(tmp_path, "a.yaml", "extends: b.yaml\n")
    b = write(tmp_path, "b.yaml", "extends: a.yaml\n")
    with pytest.raises(ConfigError, match="circular"):
        load_raw(b)


# -------------------------------------------------------------- deep merge --

def test_deep_merge_rules():
    base = {"a": 1, "nested": {"x": 1, "y": 2}, "items": [1, 2, 3]}
    over = {"nested": {"y": 20, "z": 30}, "items": [9]}
    merged = deep_merge(base, over)
    assert merged == {"a": 1, "nested": {"x": 1, "y": 20, "z": 30}, "items": [9]}
    assert base["nested"] == {"x": 1, "y": 2}           # inputs untouched


def test_deep_merge_replaces_discrete_distribution_whole():
    base = {"passengers": {"bags_per_pax": {0: 0.25, 1: 0.55, 2: 0.20}, "priority_share": 0.1}}
    merged = deep_merge(base, {"passengers": {"bags_per_pax": {1: 1.0}}})
    assert merged["passengers"] == {"bags_per_pax": {1: 1.0}, "priority_share": 0.1}


def test_scenario_can_change_bags_per_pax(tmp_path):
    cfg = load_config(scenario(tmp_path, "passengers:\n  bags_per_pax: {1: 1.0}\n"))
    assert cfg.passengers.bags_per_pax.as_dict() == {1: 1.0}


def test_deep_merge_replaces_non_dict_with_dict():
    assert deep_merge({"k": 1}, {"k": {"a": 1}}) == {"k": {"a": 1}}


# ------------------------------------------------------- validation errors --

@pytest.mark.parametrize(
    "body, fragments",
    [
        ("ramp:\n  agnets: 5\n", ["ramp.agnets", "Extra inputs are not permitted"]),
        ("ramp:\n  agents: 0\n", ["ramp.agents", "greater than or equal to 1", "got: 0"]),
        ("passport:\n  service: \"exp(-1)\"\n", ["passport.service", "mean > 0"]),
        ("passport:\n  service: \"gamma(2,3)\"\n", ["passport.service", "unknown distribution"]),
        ("passengers:\n  walk_to_carousel: \"norm(90, 30)\"\n",
         ["passengers.walk_to_carousel", "cannot be negative", "min="]),
        ("passengers:\n  bags_per_pax: {0: 0.5, 1: 0.4}\n", ["bags_per_pax", "sum to 1"]),
        ("passengers:\n  priority_share: 1.5\n", ["passengers.priority_share"]),
        ("carts:\n  dispatch_rule: timer\n", ["carts", "dispatch_after_s"]),
        ("carts:\n  dispatch_rule: sometimes\n", ["carts.dispatch_rule"]),
        ("lang: de\n", ["lang"]),
        ("targets:\n  first_bag_min: 40\n", ["targets", "first_bag_min must be <= last_bag_min"]),
        (
            "flights:\n  - {id: X1, aircraft: A320, on_blocks_min: 0, n_pax: 10, carousel: 3}\n",
            ["carousel 3", "only carousels [1]"],
        ),
        (
            "flights:\n  - {id: X1, aircraft: A320, on_blocks_min: 0, n_pax: 10, carousel: 1}\n"
            "  - {id: X1, aircraft: A320, on_blocks_min: 5, n_pax: 10, carousel: 1}\n",
            ["flight ids must be unique"],
        ),
        ("flights: []\n", ["flights"]),
    ],
)
def test_invalid_config_gives_clear_error(tmp_path, body, fragments):
    path = scenario(tmp_path, body)
    with pytest.raises(ConfigError) as info:
        load_config(path)
    message = str(info.value)
    assert message.startswith(f"invalid config {path}")
    for fragment in fragments:
        assert fragment in message


def test_several_errors_are_all_reported(tmp_path):
    path = scenario(tmp_path, "ramp:\n  agents: 0\npassport:\n  booths: -1\n")
    with pytest.raises(ConfigError, match=r"2 problem\(s\)") as info:
        load_config(path)
    assert "ramp.agents" in str(info.value) and "passport.booths" in str(info.value)


def test_missing_section(tmp_path):
    path = write(tmp_path, "partial.yaml", "seed: 1\n")
    with pytest.raises(ConfigError, match="passport: Field required"):
        load_config(path)


def test_missing_file():
    with pytest.raises(ConfigError, match="not found"):
        load_config("does/not/exist.yaml")


def test_bad_yaml(tmp_path):
    with pytest.raises(ConfigError, match="invalid YAML"):
        load_config(write(tmp_path, "bad.yaml", "ramp: [unclosed\n"))


def test_top_level_must_be_mapping(tmp_path):
    with pytest.raises(ConfigError, match="mapping"):
        load_config(write(tmp_path, "list.yaml", "- 1\n- 2\n"))


def test_config_is_immutable():
    cfg = load_config(BASELINE)
    with pytest.raises(Exception):
        cfg.seed = 99
