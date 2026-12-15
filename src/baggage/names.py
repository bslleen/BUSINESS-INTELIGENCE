"""French names of the scenarios, shared by the figures, the report, the videos and the dashboard."""

NAMES = {
    "baseline": "Scénario de référence",
    "s1_more_agents": "5 agents de piste",
    "s2_bigger_carts": "Chariots plus grands",
    "s3_priority_first": "Prioritaires d'abord",
    "s4_two_flights_same_belt": "Un seul tapis",
    "s5_two_flights_two_belts": "Deux tapis",
    "s6_fast_passport": "8 guichets",
    "s7_slow_passport": "2 guichets",
    "s8_congested_passport": "Passeport saturé",
    "s9_three_loaders": "3 bagagistes",
}


def scenario_label(name: str, lang: str = "fr") -> str:
    """'s1_more_agents' -> 's1 5 agents de piste' (fr) or 's1 more agents' (en); the baseline is s0."""
    sid, _, words = ("s0_baseline" if name == "baseline" else name).partition("_")
    return f"{sid} {NAMES[name]}" if lang == "fr" and name in NAMES else f"{sid} {words.replace('_', ' ')}".strip()
