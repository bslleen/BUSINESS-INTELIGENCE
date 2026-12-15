"""Title and end cards of the videos, in French.

The end-card numbers are the paired differences and means of `baggage findings`,
computed from the same saved replications. ``check_against_findings`` then
refuses any number that is not written in findings.md, so a card can never
disagree with the report.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import pygame

from baggage.experiment import paired_difference, representative_seed, summarize
from baggage.findings import load_compare

from .projector import SIZE, SOFT, BigFonts, fit_text, number
from .render import BG, BORDER, FLIGHT, GOLD, GREEN, PANEL, RED, TEXT, TITLE, blit_text

# scenario -> short French name (header of each half, title card)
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


@dataclass
class Row:
    """One KPI of an end card. ``scenario`` alone: a mean; with ``versus``: scenario − versus, paired."""

    label: str
    metric: str
    scenario: str
    versus: str | None = None
    unit: str = "min"
    good: bool | None = None       # colour: True green, False red, None neutral


@dataclass
class Story:
    title: str
    scenario: str                  # what is shown
    question: str
    answer: str
    rows: list[Row]
    names: tuple[str, ...] = ()    # headers of the halves, when NAMES is not specific enough


S4, S5, S6 = "s4_two_flights_same_belt", "s5_two_flights_two_belts", "s6_fast_passport"

STORIES: dict[tuple[str, ...], Story] = {
    ("baseline",): Story(
        "Récupération des bagages à l'aéroport",
        "Scénario de référence : un A320, 160 passagers, 6 guichets, 3 agents de piste, 2 bagagistes, 1 tapis",
        "Pourquoi les passagers attendent-ils leurs bagages ?",
        "Le goulot est le déchargement de l'avion, pas la mise sur le tapis.",
        [Row("Attente moyenne au tapis", "carousel_wait_mean", "baseline"),
         Row("Temps total, de l'arrivée de l'avion à la sortie", "total_time_mean", "baseline"),
         Row("Agents de piste occupés, pendant le déchargement", "active_util_agents", "baseline", unit="%"),
         Row("Bagagistes occupés, pendant la mise sur le tapis", "active_util_loaders", "baseline", unit="%")]),
    (S4, S5): Story(
        "Un ou deux tapis ?",
        "Deux vols à 3 min d'écart (A320 + B738), 340 passagers. A : un seul tapis. B : un tapis par vol.",
        "Quand faut-il ouvrir un deuxième tapis ?",
        "Règle : ouvrir un deuxième tapis si les vols arrivent à {gap} min d'écart ou moins.",
        [Row("Attente moyenne au tapis", "carousel_wait_mean", S5, S4, good=True),
         Row("Passagers qui attendent plus de 10 min", "pct_wait_over_10", S5, S4, unit="pts", good=True),
         Row("Durée de blocage, tapis plein", "belt_full_blocking", S5, S4, good=True),
         Row("Temps total jusqu'à la sortie", "total_time_mean", S5, S4, good=True)]),
    ("baseline", S6): Story(
        "Le paradoxe du passeport",
        "Un A320, 160 passagers. A : 6 guichets de passeport. B : 8 guichets.",
        "Un contrôle plus rapide réduit-il l'attente au tapis ?",
        "Non : les passagers arrivent au tapis avant leurs bagages. Mais ils sortent plus tôt.",
        [Row("Attente au passeport", "passport_wait_mean", S6, "baseline", good=True),
         Row("Attente moyenne au tapis", "carousel_wait_mean", S6, "baseline", good=False),
         Row("Pic de foule au tapis", "peak_crowd", S6, "baseline", unit="passagers", good=False),
         Row("Temps total jusqu'à la sortie", "total_time_mean", S6, "baseline", good=True)],
        names=("6 guichets", "8 guichets")),
}


def story_for(metas: list[dict]) -> Story:
    """The story of these scenarios, or a generic one (title card from the config, usual KPIs)."""
    keys = tuple(m["scenario"] for m in metas)
    if keys in STORIES:
        return STORIES[keys]
    metrics = [("Attente moyenne au tapis", "carousel_wait_mean"), ("Attente au passeport", "passport_wait_mean"),
               ("Dernier bagage sur le tapis", "last_bag"), ("Temps total jusqu'à la sortie", "total_time_mean")]
    names = [NAMES.get(k, k) for k in keys]
    if len(keys) == 1:
        return Story(names[0], "Une exécution du modèle", "Combien de temps attendent les passagers ?", "",
                     [Row(label, m, keys[0]) for label, m in metrics])
    return Story(" / ".join(names), f"A : {names[0]}. B : {names[1]}.", "Qu'est-ce qui change pour les passagers ?",
                 "", [Row(label, m, keys[1], keys[0]) for label, m in metrics])


def headers(metas: list[dict]) -> list[str]:
    story = story_for(metas)
    return list(story.names) or [NAMES.get(m["scenario"], m["scenario"]) for m in metas]


# --------------------------------------------------------------------------- #
# Numbers of the end card
# --------------------------------------------------------------------------- #

def card_values(story: Story, compare_dir: Path) -> list[tuple[Row, tuple[float, ...]]]:
    """Per row: (mean, half-width) or (difference, CI low, CI high)."""
    runs = load_compare(compare_dir)
    out = []
    for row in story.rows:
        if row.versus:
            d = paired_difference(runs[row.scenario], runs[row.versus]).loc[row.metric]
            out.append((row, (d["diff_mean"], d["diff_ci_low"], d["diff_ci_high"])))
        else:
            s = summarize(runs[row.scenario], [row.metric]).loc[row.metric]
            out.append((row, (s["mean"], s["half_width"])))
    return out


def run_note(story: Story, compare_dir: Path, seed: int) -> str:
    """Which run the animation shows, and whether it is the one closest to the mean difference."""
    row = story.rows[0]
    if row.versus:
        runs = load_compare(compare_dir)
        r = representative_seed(runs[row.scenario], runs[row.versus])
        if r["seed"] == seed:
            return (f"Animation : run n° {seed}, représentatif de la moyenne des {r['n']} runs "
                    f"(attente au tapis : {number(r['diff'], 'fr', 2, sign=True)} min)")
    return f"L'animation montre une seule exécution (graine {seed}) : ses valeurs diffèrent des moyennes."


def check_against_findings(values, findings: str) -> None:
    """Every number must be written in findings.md, next to its own CI (same rounding)."""
    for row, v in values:
        if row.versus:
            m, lo, hi = (f"{round(x, 2) + 0.0:+.2f}" for x in v)
            unit = "pax" if row.unit == "passagers" else row.unit
            wanted = [f"**{m} {unit}** (95 % CI {lo} {unit} to {hi} {unit})"]
        elif row.unit == "%":
            wanted = [f"{v[0]:.1f} % ± {v[1]:.1f}"]
        else:
            wanted = [f"{v[0]:.2f} min ± {v[1]:.2f}", f"{v[0]:.2f} ± {v[1]:.2f}"]
        if not any(w in findings for w in wanted):
            raise ValueError(f"end card: '{wanted[0]}' ({row.label}) is not in findings.md; run `baggage findings`")


def answer_text(story: Story, findings: str) -> str:
    if "{gap}" not in story.answer:
        return story.answer
    found = re.search(r"flights land (\d+) min apart or less", findings)
    if not found:
        raise ValueError("findings.md has no second-carousel rule; run `baggage findings`")
    return story.answer.format(gap=found.group(1))


# --------------------------------------------------------------------------- #
# Drawing
# --------------------------------------------------------------------------- #

def french(text: str) -> str:
    """No line break before ? : % or between a number and its unit; typographic apostrophe."""
    text = re.sub(r" (?=[?:;%])", "\u00a0", text.replace("'", "\u2019"))
    return re.sub(r"(?<=\d) (?=min|passagers|guichets|agents|bagagistes|tapis)", "\u00a0", text)


def wrap(fonts, text: str, size: int, max_w: int, bold: bool = False) -> list[str]:
    """Fewest lines that fit max_w, then as even as possible (no single word on the last line)."""
    font = fonts.get(size, bold)

    def greedy(width):
        lines = [""]
        for word in text.split(" "):                         # not split(): keep the no-break spaces
            trial = f"{lines[-1]} {word}".strip(" ")
            if font.size(trial)[0] <= width or not lines[-1]:
                lines[-1] = trial
            else:
                lines.append(word)
        return lines

    best = greedy(max_w)
    for width in range(max_w - 20, max_w // 3, -20):
        lines = greedy(width)
        if len(lines) > len(best) or max(font.size(x)[0] for x in lines) > max_w:
            break
        best = lines
    return best


def _paragraph(surf, fonts, text, y, size, color, bold=False, max_w=1600) -> int:
    for line in wrap(fonts, french(text), size, max_w, bold):
        blit_text(surf, fonts, line, (SIZE[0] / 2, y), size, color, bold, anchor="midtop")
        y += int(size * 1.35)
    return y


def title_card(story: Story) -> pygame.Surface:
    surf, f = pygame.Surface(SIZE), BigFonts()
    surf.fill(BG)
    blit_text(surf, f, "Modélisation et simulation", (SIZE[0] / 2, 150), 34, TITLE, anchor="midtop")
    y = _paragraph(surf, f, story.title, 240, 88, TEXT, bold=True)
    pygame.draw.rect(surf, FLIGHT[0], (SIZE[0] / 2 - 90, y + 14, 180, 6), border_radius=3)
    y = _paragraph(surf, f, story.scenario, y + 76, 40, SOFT, max_w=1400)
    blit_text(surf, f, "Question", (SIZE[0] / 2, y + 70), 34, TITLE, anchor="midtop")
    _paragraph(surf, f, story.question, y + 124, 58, GOLD, bold=True)
    return surf


def end_card(story: Story, values, findings: str, note: str, reps: int) -> pygame.Surface:
    surf, f = pygame.Surface(SIZE), BigFonts()
    surf.fill(BG)
    compare = story.rows[0].versus is not None
    fit_text(surf, f, french(story.title), (SIZE[0] / 2, 56), 60, TEXT, 1700, bold=True, anchor="midtop")
    sub = "Écart B − A" if compare else "Résultats"
    blit_text(surf, f, f"{sub}, moyenne de {reps} réplications, avec intervalle de confiance à 95 %",
              (SIZE[0] / 2, 142), 34, SOFT, anchor="midtop")
    y = 216
    for row, v in values:
        box = pygame.Rect(140, y, 1640, 128)
        pygame.draw.rect(surf, PANEL, box, border_radius=14)
        pygame.draw.rect(surf, BORDER, box, 1, border_radius=14)
        digits = 1 if row.unit == "%" else 2
        n = lambda x: number(x, "fr", digits, sign=compare)
        col = {True: GREEN, False: RED, None: TEXT}[row.good]
        fit_text(surf, f, french(row.label), (box.x + 36, box.centery), 38, TEXT, 1000, anchor="midleft")
        ci = f"IC 95 % : [{n(v[1])} ; {n(v[2])}]" if compare else f"± {number(v[1], 'fr', digits)}"
        blit_text(surf, f, f"{n(v[0])} {row.unit}", (box.right - 36, box.y + 12), 54, col, bold=True, anchor="topright")
        blit_text(surf, f, ci, (box.right - 36, box.y + 80), 30, SOFT, anchor="topright")
        y += 146
    y = _paragraph(surf, f, answer_text(story, findings), y + 26, 46, GOLD, bold=True)
    blit_text(surf, f, french(note),
              (SIZE[0] / 2, 1030), 28, SOFT, anchor="midbottom")
    return surf
