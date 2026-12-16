"""What can be changed from the replay window: a scenario, then its settings.

No drawing here. ``Experiment`` holds the current configuration and runs the same
engine as ``baggage run``: same settings and same seed give the same trace.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from baggage.config import Config, load_config
from baggage.experiment import BASELINE_PATH, SCENARIOS_DIR, set_param
from baggage.kpis import compute_kpis, flat_kpis
from baggage.model import simulate
from baggage.names import NAMES
from baggage.trace import Trace


def _decimals(n: int, unit: str = "") -> Callable[[float, str], str]:
    return lambda v, lang: f"{v:.{n}f}".replace(".", "," if lang == "fr" else ".") + unit


@dataclass(frozen=True)
class Setting:
    path: str                                     # where it is in the configuration
    fr: str
    en: str
    lo: float
    hi: float
    step: float
    read: Callable[[Config], Any]
    text: Callable[[Any, str], str] = _decimals(0)
    write: Callable[[Any], Any] = lambda v: v     # slider value -> configuration value

    def snap(self, v: float):
        """Nearest allowed value."""
        v = self.lo + round((min(max(v, self.lo), self.hi) - self.lo) / self.step) * self.step
        return int(round(v)) if float(self.step).is_integer() else round(v, 2)


def settings(cfg: Config) -> list[Setting]:
    """The settings of a scenario (one line more per flight), same ranges as the dashboard."""
    out = []
    for i, f in enumerate(cfg.flights):
        out.append(Setting(f"flights[{i}].n_pax", f"Passagers {f.id}", f"Passengers {f.id}", 20, 300, 10,
                           lambda c, i=i: c.flights[i].n_pax))
        if i:
            out.append(Setting(f"flights[{i}].on_blocks_min", f"Arrivée {f.id}", f"Arrival {f.id}", 0, 60, 1,
                               lambda c, i=i: c.flights[i].on_blocks_min, _decimals(0, " min")))
    return out + [
        Setting("passport.booths", "Guichets passeport", "Passport booths", 1, 12, 1, lambda c: c.passport.booths),
        Setting("passport.service", "Durée du contrôle", "Passport check", 10, 120, 5, lambda c: c.passport.service.mean,
                _decimals(0, " s"), lambda v: f"exp({v})"),
        Setting("ramp.agents", "Agents de piste", "Ramp agents", 1, 10, 1, lambda c: c.ramp.agents),
        Setting("ramp.priority_first", "Prioritaires d'abord", "Priority first", 0, 1, 1, lambda c: int(c.ramp.priority_first),
                lambda v, lang: ("oui" if v else "non") if lang == "fr" else ("yes" if v else "no"), bool),
        Setting("carts.count", "Chariots par vol", "Carts per flight", 1, 6, 1, lambda c: c.carts.count),
        Setting("carts.capacity", "Bagages par chariot", "Bags per cart", 10, 80, 5, lambda c: c.carts.capacity),
        Setting("belt_loading.loaders", "Bagagistes par tapis", "Loaders per belt", 1, 6, 1, lambda c: c.belt_loading.loaders),
        Setting("carousels[*].speed_mps", "Vitesse du tapis", "Belt speed", 0.20, 0.80, 0.05, lambda c: c.carousels[0].speed_mps,
                _decimals(2, " m/s")),
        Setting("carousels[*].capacity_bags", "Places sur le tapis", "Room on the belt", 20, 200, 10,
                lambda c: c.carousels[0].capacity_bags),
        Setting("passengers.grab_probability", "Saisit son bagage", "Grabs their bag", 0.50, 1.0, 0.05,
                lambda c: c.passengers.grab_probability, lambda v, lang: f"{100 * v:.0f} %"),
        Setting("seed", "Tirage au hasard n°", "Random draw no.", 1, 100, 1, lambda c: c.seed),
    ]


def scenario_names() -> list[str]:
    return ["baseline", *sorted(p.stem for p in SCENARIOS_DIR.glob("*.yaml"))]


def scenario_label(name: str, lang: str = "fr") -> str:
    """'s4 · 2 vols, un seul tapis'."""
    short = "s0" if name == "baseline" else name.split("_")[0]
    fr = {"s4_two_flights_same_belt": "2 vols, un seul tapis", "s5_two_flights_two_belts": "2 vols, deux tapis"}
    if lang == "fr":
        return f"{short} · {fr.get(name) or NAMES.get(name, name)}"
    return f"{short} · " + name.removeprefix(f"{short}_").replace("_", " ")


def scenario_config(name: str) -> Config:
    return load_config(BASELINE_PATH if name == "baseline" else SCENARIOS_DIR / f"{name}.yaml")


class Experiment:
    """The scenario and settings on screen."""

    def __init__(self, name: str = "baseline", config: Config | None = None):
        self.name = name if name in scenario_names() else "baseline"
        self.start = scenario_config(self.name)               # the scenario as written in its file
        self.config = config or self.start
        self._reference: dict[int, Trace] = {}

    @classmethod
    def from_trace(cls, trace: Trace) -> "Experiment":
        cfg = Config.model_validate({**trace.meta["config"], "seed": trace.meta["seed"]})
        return cls(trace.meta["scenario"].removesuffix("_custom"), cfg)

    @property
    def settings(self) -> list[Setting]:
        return settings(self.config)

    def changed(self, s: Setting) -> bool:
        try:
            return s.read(self.config) != s.read(self.start)
        except IndexError:                                    # a flight that the scenario does not have
            return True

    @property
    def modified(self) -> bool:
        """Other settings than the scenario's (the random draw is not a setting of the airport)."""
        return any(self.changed(s) for s in self.settings if s.path != "seed")

    def title(self, lang: str) -> str:
        name = scenario_label(self.name, lang).split(" · ", 1)[1]
        return name + ((" (modifié)" if lang == "fr" else " (modified)") if self.modified else "")

    def choose(self, name: str):
        """Another scenario, with its own settings and the same random draw."""
        seed, self.name, self.start = self.config.seed, name, scenario_config(name)
        self.config = self.start.model_copy(update={"seed": seed})

    def reset(self):
        self.choose(self.name)

    def set(self, s: Setting, value: float) -> bool:
        """Change one setting; False when nothing changes."""
        value = s.snap(value)
        if value == s.read(self.config):
            return False
        data = self.config.to_dict()
        set_param(data, s.path, s.write(value))
        self.config = Config.model_validate(data)
        return True

    def run(self) -> Trace:
        name = f"{self.name}_custom" if self.modified else self.name
        return simulate(self.config.model_copy(update={"name": name}))

    def reference(self) -> Trace:
        """The baseline with the same random draw: the fair comparison."""
        seed = self.config.seed
        if seed not in self._reference:
            self._reference[seed] = simulate(scenario_config("baseline"), seed=seed)
        return self._reference[seed]


# indicator -> (French, English, unit, decimals, smallest difference worth a colour); lower is better for all
RESULTS = {
    "carousel_wait_mean": ("Attente moyenne au tapis", "Average wait at the belt", " min", 1, 0.25),
    "pct_wait_over_10": ("Attendent plus de 10 min", "Wait more than 10 min", " %", 0, 1),
    "passport_wait_mean": ("Attente au passeport", "Wait at passports", " min", 1, 0.25),
    "total_time_mean": ("De l'avion à la sortie", "From aircraft to exit", " min", 1, 0.25),
    "peak_crowd": ("Pic de passagers au tapis", "Peak crowd at a belt", "", 0, 1),
}


def results(trace: Trace) -> dict[str, float | None]:
    k = flat_kpis(compute_kpis(trace))
    return {name: None if k.get(name) is None or k[name] != k[name] else float(k[name]) for name in RESULTS}
