"""The French report: fills report/rapport.template.md, then exports PDF and DOCX (pandoc).

No result is typed by hand. The template refers to the files the other commands
write (findings.md, comparison.md, validation.md, formal.md, rngtest.md) and to
the configs, with these directives:

    {{find DOC | REGEX}}                   first group of the regex in DOC
    {{cell DOC | HEADER | ROW | COLUMN}}   a cell of the table that has a HEADER column
    {{diff N | TEXT}}                      paired difference and CI, on the line of finding N that contains TEXT
    {{diff2 N | TEXT}}                     the second difference of that line
    {{gain N | TEXT}}                      the same difference, without sign or CI
    {{param [SCENARIO] PATH}}              a parameter of a config (baseline by default)
    {{table NAME}}                         a table built by this module (function ``t_NAME``)
    {{figure ID | FILE | WIDTH | CAPTION}} a numbered figure
    {{ref ID}}                             "figure 3" / "tableau 2"

An unknown reference stops the build. So does a result that contradicts the
wording of the template (``CLAIMS``).
"""

from __future__ import annotations

import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from .config import Config, load_config
from .experiment import BASELINE_PATH, PROJECT_ROOT, SCENARIOS_DIR
from .findings import PRACTICAL_MIN
from .names import NAMES

REPORT_DIR = PROJECT_ROOT / "report"
NBSP = " "
DOCS = {"findings": "compare/findings.md", "comparison": "compare/comparison.md", "validation": "validation/validation.md",
        "formal": "formal/formal.md", "rngtest": "rngtest/rngtest.md"}

# Sentences of findings.md that the French text relies on: if a result changes sides, the build stops.
CLAIMS = ["(3 → 5, s1) shortens the mean carousel wait", "diminishing returns", "wait **longer** at the carousel than the others",
          "(s3) shortens their carousel wait", "do not significantly change the mean carousel wait",
          "Confirmed: faster passport control makes passengers wait **longer**", "**Rule: open a second carousel",
          "the CI straddles the 15 s threshold", "The bottleneck is aircraft unloading, not belt loading"]


class ReportError(ValueError):
    """The report cannot be built from the current results."""


# --------------------------------------------------------------------------- #
# Reading the generated files
# --------------------------------------------------------------------------- #

@dataclass
class Table:
    header: list[str]
    rows: list[list[str]]

    def cell(self, row: str, column: str) -> str:
        if column not in self.header:
            raise ReportError(f"no column '{column}' in {self.header}")
        k = self.header.index(column)
        for r in self.rows:
            if row in r[: max(k, 1)]:
                return r[k]
        raise ReportError(f"no row '{row}' in the table {self.header[:3]}…")


def split_row(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def read_tables(text: str) -> list[Table]:
    """Every pipe table of a Markdown text."""
    tables, block = [], []
    for line in [*text.splitlines(), ""]:
        if line.startswith("|"):
            # "max |L − λW| / λW" holds bars that are not separators
            block.append(split_row(line.replace("|L − λW|", "L − λW")))
        elif block:
            tables.append(Table(block[0], block[2:]))
            block = []
    return tables


def french(text: str) -> str:
    """Decimal comma, true minus sign, French units, no-break spaces before units."""
    text = re.sub(r"(?<=\d)\.(?=\d)", ",", text)
    text = re.sub(r"(?<![\w-])-(?=\d)", "−", text)
    text = re.sub(r"(?<![\d,])\d{5,}(?![\d,])", lambda m: f"{int(m[0]):,}".replace(",", NBSP), text)
    text = re.sub(r" pax\b", " passagers", re.sub(r" pts\b", " points", text))
    return re.sub(r"(?<=\d) (?=(min|s|points|passagers|%)(?!\w))", NBSP, text)


DIFF = re.compile(r"\*\*([+-][\d.]+) (\w+)\*\* \(95 % CI ([+-][\d.]+) \w+ to ([+-][\d.]+) \w+\)")


# --------------------------------------------------------------------------- #
# The builder
# --------------------------------------------------------------------------- #

@dataclass
class Builder:
    docs: dict[str, str]
    configs: dict[str, Config]
    numbers: dict[str, str] = field(default_factory=dict)      # id -> "figure 3"
    template: str = ""

    # ---- lookups

    def doc(self, name: str) -> str:
        if name not in self.docs:
            raise ReportError(f"unknown document '{name}'")
        return self.docs[name]

    def table_with(self, doc: str, column: str, row: str | None = None) -> Table:
        for t in read_tables(self.doc(doc)):
            if column in t.header and (row is None or any(row in r for r in t.rows)):
                return t
        raise ReportError(f"{doc}: no table with a column '{column}'" + (f" and a row '{row}'" if row else ""))

    def find(self, doc: str, regex: str) -> str:
        m = re.search(regex, self.doc(doc))
        if not m:
            raise ReportError(f"{doc}: nothing matches /{regex}/")
        return french(m[1])

    def cell(self, doc: str, header: str, row: str, column: str) -> str:
        return french(self.table_with(doc, header, row).cell(row, column))

    def _diff(self, finding: str, text: str, k: int) -> tuple[str, ...]:
        section = re.split(r"^### ", self.doc("findings"), flags=re.M)
        body = next((s for s in section if s.startswith(f"{finding}. ")), "")
        for line in body.splitlines():
            if text in line:
                found = DIFF.findall(line[line.index(text):] if k == 0 else line)
                if len(found) > k:
                    return found[k]
        raise ReportError(f"findings.md, conclusion {finding}: no difference on a line with '{text}'")

    def diff(self, finding: str, text: str, k: int = 0) -> str:
        mean, unit, lo, hi = self._diff(finding, text, k)
        return french(f"{mean} {unit} (IC à 95 % : {lo} à {hi})")

    def diff2(self, finding: str, text: str) -> str:
        return self.diff(finding, text, 1)

    def gain(self, finding: str, text: str) -> str:
        mean, unit, _, _ = self._diff(finding, text, 0)
        return french(f"{mean.lstrip('+-')} {unit}")

    def param(self, spec: str) -> str:
        *scenario, path = spec.split()
        node = self.configs[scenario[0] if scenario else "baseline"].to_dict()
        for key in path.split("."):
            node = node[int(key)] if isinstance(node, list) else node[key]
        return french(f"{node:g}" if isinstance(node, float) else str(node))

    # ---- small derived values

    def v_nb_scenarios(self) -> str:
        return str(len(self.configs))

    def v_tour(self) -> str:
        belt = self.configs["baseline"].carousels[0]
        return french(f"{belt.length_m / belt.speed_mps / 60:.1f}")

    def v_agents_utiles(self) -> str:
        return str(int(self.find("findings", r"from the (\d+)th agent on")) - 1)

    def v_nb_lois(self) -> str:
        t = self.table_with("rngtest", "decision")
        if any(r[t.header.index("decision")] != "accept H0" for r in t.rows):
            raise ReportError("rngtest.md: a sampling check is rejected, the text says all are accepted")
        return ["zéro", "une", "deux", "trois", "quatre", "cinq", "six", "sept"][len(t.rows)]

    def v_markov_ecart(self) -> str:
        """4.9e-14 -> 10^-13 (a power of ten that is certainly larger)."""
        exponent = int(re.search(r"closed form within \*\*[\d.]+e-(\d+)", self.doc("formal"))[1])
        return f"$10^{{-{exponent - 1}}}$"

    # ---- tables (each returns header, rows, column weights, caption)

    def t_indicateurs(self):
        return (["Indicateur", "Définition"], [
            ["Attente au tapis", "de l'arrivée du passager au tapis jusqu'à son dernier bagage"],
            ["Part des attentes longues", "passagers qui attendent plus de 5 min ou de 10 min au tapis"],
            ["Attente au passeport", "temps passé dans la file, avant le guichet"],
            ["Temps total", "de l'arrivée de l'avion à la sortie du passager"],
            ["Premier et dernier bagage", "instant où ils sont posés sur le tapis"],
            ["Pic de foule", "nombre maximal de passagers présents au même tapis"],
            ["Blocage", "temps pendant lequel des bagagistes attendent parce que le tapis est plein"],
            ["Utilisation", "part du temps où une ressource travaille"]], (30, 70), "Indicateurs mesurés à chaque simulation.")

    def t_classification(self):
        return (["Critère", "Classe", "Justification"], [
            ["Temps", "Dynamique", "l'état (files, bagages sur le tapis) change au cours du temps"],
            ["Incertitude", "Stochastique", "le nombre de bagages et les durées sont aléatoires"],
            ["Espace d'états", "Discret", "l'état change à des instants précis ; le mouvement continu du tapis est calculé par une formule"],
            ["Frontières", "Système ouvert", "les vols entrent, les passagers sortent avec leurs bagages"]],
            (20, 20, 60), "Classification du système selon les critères du cours.")

    def t_petri(self):
        text = self.doc("formal")
        for claim in ("Bornitude (boundedness):** yes", "every transition can fire at least once", "Réversibilité:** no",
                      "no transition is live", ": **yes**. The process can never get stuck"):
            if claim not in text:
                raise ReportError(f"formal.md no longer says '{claim}'")
        bound = self.find("formal", r"the net is (\d+)-bounded")
        invariants = self.table_with("formal", "P-invariant")
        if any(r[1] != "yes" for r in invariants.rows):
            raise ReportError("formal.md: an invariant does not hold")
        return (["Propriété", "Résultat", "Interprétation"], [
            ["Borné", "oui", f"au plus {bound} jetons par place ; le tapis ne dépasse jamais sa capacité"],
            ["Blocage", "seulement à la fin", "le seul marquage mort est le marquage final"],
            ["Quasi-vivant", "oui", "chaque transition peut être franchie au moins une fois"],
            ["Vivant", "non", "normal : chaque bagage n'est traité qu'une fois"],
            ["Réversible", "non", "normal : le marquage initial ne revient jamais"],
            ["Invariants", f"{len(invariants.rows)} vérifiés", "nombre de bagages, passager, places du tapis, chariots"]],
            (18, 22, 60), "Propriétés du réseau de Petri.")

    def t_lois(self):
        c = self.configs["baseline"].to_dict()
        comments = {}                                     # last key -> T / H, from the comments of baseline.yaml
        for line in BASELINE_PATH.read_text(encoding="utf-8").splitlines():
            m = re.match(r"\s*(?:- )?(\w+):.*#\s*\[(TYPICAL|ASSUMPTION)\]", line)
            if m:
                comments[m[1]] = "T" if m[2] == "TYPICAL" else "H"
        p, belt = c["passengers"], c["carousels"][0]
        bags = " ; ".join(f"{k} : {100 * v:.0f} %" for k, v in p["bags_per_pax"].items())
        rows = [("Passagers", c["flights"][0]["n_pax"], "n_pax"), ("Bagages par passager", bags, "bags_per_pax"),
                ("Part de passagers prioritaires", f"{100 * p['priority_share']:.0f} %", "priority_share"),
                ("Débarquement", f"{p['deplane_rate_per_min']:g} passagers/min", "deplane_rate_per_min"),
                ("Marche vers le passeport", p["walk_to_passport"], "walk_to_passport"),
                ("Marche vers le tapis", p["walk_to_carousel"], "walk_to_carousel"),
                ("Saisie du bagage à chaque passage", p["grab_probability"], "grab_probability"),
                ("Guichets de passeport", c["passport"]["booths"], "booths"),
                ("Contrôle d'un passeport", c["passport"]["service"], "service"),
                ("Ouverture de la soute", c["ramp"]["door_open_delay"], "door_open_delay"),
                ("Agents de piste", c["ramp"]["agents"], "agents"),
                ("Déchargement d'un bagage", c["ramp"]["unload_per_bag"], "unload_per_bag"),
                ("Chariots", c["carts"]["count"], "count"), ("Bagages par chariot", c["carts"]["capacity"], "capacity"),
                ("Trajet vers la salle", c["carts"]["travel_to_hall"], "travel_to_hall"),
                ("Retour à vide", c["carts"]["return_trip"], "return_trip"),
                ("Bagagistes par tapis", c["belt_loading"]["loaders"], "loaders"),
                ("Mise d'un bagage sur le tapis", c["belt_loading"]["load_per_bag"], "load_per_bag"),
                ("Longueur du tapis", f"{belt['length_m']:g} m", "length_m"),
                ("Vitesse du tapis", f"{belt['speed_mps']:g} m/s", "speed_mps"),
                ("Capacité du tapis", f"{belt['capacity_bags']} bagages", "capacity_bags")]
        return (["Paramètre", "Valeur ou loi", "Source"], [[a, self.law(v), comments[k]] for a, v, k in rows],
                (42, 46, 12), "Paramètres du scénario de référence (T : valeur typique, H : hypothèse).")

    @staticmethod
    def law(value) -> str:
        """'tri(60, 90, 150)' -> 'triangulaire (60 ; 90 ; 150)'."""
        m = re.fullmatch(r"(tri|exp|norm)\((.*)\)", str(value))
        if not m:
            return french(str(value))
        args = [a.strip() for a in m[2].split(",")]
        if m[1] == "exp":
            return french(f"exponentielle, moyenne {args[0]}")
        if m[1] == "norm":
            low = next((a.split("=")[1] for a in args if a.startswith("min=")), None)
            return french(f"normale, moyenne {args[0]}, écart-type {args[1]}" + (f", minimum {low}" if low else ""))
        return french("triangulaire (" + " ; ".join(args) + ")")

    def t_outils(self):
        return (["Critère", "SimPy", "Arena", "AnyLogic"], [
            ["Type", "bibliothèque Python", "logiciel à blocs", "logiciel multi-méthode"],
            ["Licence", "libre et gratuite", "commerciale", "commerciale, édition d'apprentissage gratuite"],
            ["Construction du modèle", "code", "schéma de blocs", "schémas et code Java"],
            ["Animation", "à programmer", "intégrée", "intégrée, en 2D et 3D"],
            ["Statistiques", "à programmer", "intégrées", "intégrées"],
            ["Gestion de versions, tests", "naturelle (texte)", "difficile", "partielle"]],
            (25, 22, 22, 31), "Comparaison de trois outils de simulation.")

    def t_rng(self):
        names = {"Chi-square uniformity (100 bins)": "Khi-deux, uniformité", "Kolmogorov-Smirnov vs U(0,1)": "Kolmogorov-Smirnov",
                 "Runs above/below 0.5 (z)": "Suites (indépendance)", "Ljung-Box, autocorrelation lags 1-10": "Ljung-Box, autocorrélation",
                 "Serial test, pairs (32 x 32 cells)": "Test sériel, paires", "Serial test, triples (16 x 16 x 16 cells)": "Test sériel, triplets"}
        rows = []
        for r in self.table_with("rngtest", "RANDU", next(iter(names))).rows:
            cells = []
            for c in r[1:]:
                verdict, p2 = re.match(r"(passes|FAILS) \(.*p₂ = ([\d.]+)\)", c).groups()
                p2 = "$p_2$ < 0,001" if float(p2) < 0.001 else french(f"$p_2$ = {p2}")
                cells.append(("réussi" if verdict == "passes" else "**échec**") + f" ({p2})")
            rows.append([names[r[0]], *cells])
        fails = [(r[0], c) for r in rows for c in r[1:] if "échec" in c]
        if len(fails) != 1 or "triplets" not in fails[0][0] or "échec" not in rows[-1][3]:
            raise ReportError("rngtest.md: the text says that only RANDU fails, on triples only")
        return (["Test", "PCG64", "MINSTD", "RANDU"], rows, (28, 24, 24, 24), "Tests des générateurs de nombres aléatoires.")

    def t_erlang(self):
        names = {"Mean wait in queue Wq (s)": "Attente en file $W_q$ (s)", "Mean time in system W (s)": "Temps dans le système $W$ (s)",
                 "Mean number in queue Lq (pax)": "Nombre en file $L_q$", "Mean number in system L (pax)": "Nombre dans le système $L$",
                 "P(wait > 0) (Erlang C)": "Probabilité d'attendre"}
        rows = [[french(f"{float(r[0]):g}"), names[r[1]], french(r[2]), french(r[3]), {"yes": "oui", "no": "non"}[r[5]]]
                for r in self.table_with("validation", "theory in CI").rows]
        return (["$\\rho$", "Grandeur", "Théorie", "Simulation", "Dans l'IC"], rows, (8, 38, 16, 24, 14),
                "Contrôle des passeports : théorie M/M/c et simulation (moyenne ± demi-largeur de l'IC à 95 %).")

    def t_scenarios(self):
        base = self.configs["baseline"]
        arrow = lambda f, n: f"{f(base)} → {f(self.configs[n])}"
        second = self.configs["s4_two_flights_same_belt"].flights[1]
        changes = {
            "baseline": "aucun",
            "s1_more_agents": "agents de piste : " + arrow(lambda c: c.ramp.agents, "s1_more_agents"),
            "s2_bigger_carts": "chariots : " + arrow(lambda c: c.carts.count, "s2_bigger_carts") + " ; capacité : "
                               + arrow(lambda c: c.carts.capacity, "s2_bigger_carts"),
            "s3_priority_first": "bagages prioritaires déchargés d'abord",
            "s4_two_flights_same_belt": f"second vol ({second.n_pax} passagers) {second.on_blocks_min:g} min après, même tapis",
            "s5_two_flights_two_belts": "comme s4, mais second vol sur un second tapis",
            "s6_fast_passport": "guichets : " + arrow(lambda c: c.passport.booths, "s6_fast_passport"),
            "s7_slow_passport": "guichets : " + arrow(lambda c: c.passport.booths, "s7_slow_passport"),
            "s8_congested_passport": "guichets : " + arrow(lambda c: c.passport.booths, "s8_congested_passport")
                                     + " ; service moyen : " + arrow(lambda c: f"{c.passport.service.mean:g}", "s8_congested_passport") + " s",
            "s9_three_loaders": "bagagistes : " + arrow(lambda c: c.belt_loading.loaders, "s9_three_loaders")}
        kind = {"policy": "levier", "stress": "contrainte"}
        rows = [["s0" if n == "baseline" else n.split("_")[0], NAMES[n], changes[n],
                 "référence" if n == "baseline" else kind[c.kind]] for n, c in self.configs.items()]
        return (["", "Scénario", "Changement par rapport à s0", "Type"], rows, (6, 27, 51, 16), "Scénarios étudiés.")

    KPIS = {"Carousel wait, mean (min)": "Attente au tapis (min)", "Carousel wait, p95 (min)": "Attente au tapis, 95^e^ centile (min)",
            "% waiting > 10 min": "Attentes de plus de 10 min (%)", "Passport wait, mean (min)": "Attente au passeport (min)",
            "Total time, mean (min)": "Temps total (min)", "First bag (min after on-blocks, earliest flight)": "Premier bagage (min)",
            "Last bag (min after on-blocks, latest flight)": "Dernier bagage (min)",
            "Belt-full blocking, real time (min)": "Blocage, tapis plein (min)", "Peak crowd at a carousel": "Pic de foule (passagers)"}

    def _kpis(self, marker: str, caption: str):
        t = self.table_with("comparison", marker, "Carousel wait, mean (min)")
        names = t.header[1:]
        rows = [[fr, *(french(t.cell(en, n)) for n in names)] for en, fr in self.KPIS.items()]
        return ["Indicateur", *names], rows, (28, *[72 / len(names)] * len(names)), caption

    def t_kpi_leviers(self):
        return self._kpis("s1", "Scénarios de type levier : moyenne ± demi-largeur de l'IC à 95 %.")

    def t_kpi_contraintes(self):
        return self._kpis("s7", "Scénarios de type contrainte : moyenne ± demi-largeur de l'IC à 95 %.")

    def t_ecarts(self):
        columns = {"Carousel wait, mean (min)": "Attente au tapis (min)", "Total time, mean (min)": "Temps total (min)",
                   "Last bag (min after on-blocks, latest flight)": "Dernier bagage (min)"}
        tables = [t for t in read_tables(self.doc("comparison")) if t.header[0] == "paired difference (95 % CI)"]
        rows = []
        for t in tables:
            for r in t.rows:
                if not re.search(r"better|worse|n\.s\.", " ".join(r)):
                    continue                                  # stress scenarios: no verdict
                cells = []
                for en in columns:
                    mean, lo, hi, verdict = re.match(r"([+-][\d.]+) \[(.*), (.*)\] (.*)", t.cell(r[0], en)).groups()
                    word = {"✓ better": "mieux", "✗ worse": "moins bien", "n.s.": "n. s."}[verdict]
                    if word != "n. s." and abs(float(mean)) < PRACTICAL_MIN and en != list(columns)[2]:
                        word = "< 15 s"
                    cells.append(french(f"{mean} [{lo} ; {hi}] {word}"))
                rows.append([r[0].replace(" - ", " − ").replace(" vs ", " − "), *cells])
        return (["Écart", *columns.values()], rows, (13, 29, 29, 29),
                "Différences appariées et IC à 95 %, scénarios leviers et s5 − s4 (n. s. : non significatif ; "
                "< 15 s : significatif mais sous le seuil pratique).")

    def _marginal(self, column: str, label: str, caption: str):
        rows = []
        for value, mean, change in self.table_with("findings", column).rows:
            m = DIFF.search(change)
            text = "" if not m else french(f"{m[1]} {m[2]} (IC à 95 % : {m[3]} à {m[4]})" + (", < 15 s" if "not noticeable" in change else ""))
            rows.append([value, french(mean), text])
        return [label, "Attente au tapis", "Écart avec la ligne précédente"], rows, (20, 26, 54), caption

    def t_agents(self):
        return self._marginal("agents", "Agents", "Attente au tapis selon le nombre d'agents de piste.")

    def t_chariots(self):
        return self._marginal("cart capacity (bags)", "Bagages par chariot", "Attente au tapis selon la capacité des chariots.")

    def t_guichets(self):
        rows = [[french(c) for c in r] for r in self.table_with("findings", "booths").rows]
        waits, totals = ([float(r[k].split(" ")[0].replace(",", ".")) for r in rows] for k in (1, 2))
        if waits != sorted(waits) or totals != sorted(totals, reverse=True):
            raise ReportError("findings.md: the booth sweep is no longer monotonic, the text says it is")
        return (["Guichets", "Attente au tapis (min)", "Temps total (min)"], rows, (30, 35, 35),
                "Effet du nombre de guichets de passeport (moyenne ± demi-largeur de l'IC à 95 %).")

    def t_ecart_vols(self):
        rows = []
        for gap, wait, total, verdict in self.table_with("findings", "gap between flights (min)").rows:
            word = ("pas d'écart significatif" if verdict.startswith("no") else
                    "significatif, mais < 15 s" if "not noticeable" in verdict else "deux tapis : mieux")
            found = [DIFF.search(wait), DIFF.search(total)]
            cells = [french(f"{m[1]} {m[2]} [{m[3]} ; {m[4]}]") for m in found]
            if found[0][2] == "min" and float(found[0][3]) < -PRACTICAL_MIN < float(found[0][4]):
                word = "cas limite, autour de 15 s"
            rows.append([gap, *cells, word])
        return (["Écart entre les vols (min)", "Attente au tapis : s5 − s4", "Temps total : s5 − s4", "Verdict sur l'attente"], rows,
                (16, 29, 29, 26), "Intérêt d'un second tapis selon l'écart entre les deux vols (IC à 95 % entre crochets).")

    def t_utilisation(self):
        t = next(t for t in read_tables(self.doc("findings")) if any("Belt loaders busy" in r[0] for r in t.rows))
        names = {"Ramp agents busy (own active period)": "Agents de piste", "Belt loaders busy (own active period)": "Bagagistes"}
        return (["Part du temps occupé", "s0", "s1", "s9"], [[names[r[0]], *map(french, r[1:])] for r in t.rows], (34, 22, 22, 22),
                "Occupation du personnel pendant sa période d'activité (moyenne ± demi-largeur de l'IC à 95 %).")

    # ---- assembly

    def table(self, name: str) -> str:
        header, rows, weights, caption = getattr(self, f"t_{name}")()
        esc = lambda c: str(c).replace("|", "\\|").replace(" < ", " \\< ").replace(" > ", " \\> ")
        # pandoc reads the widths from the dashes; columns of numbers are centred, text is on the left
        numeric = [sum(bool(re.match(r"[-+−±\d]", str(r[k]))) for r in rows) > len(rows) / 2 for k in range(len(header))]
        dashes = [":" + "-" * max(round(w * 1.2) - 2, 3) + (":" if n else "-") for w, n in zip(weights, numeric)]
        lines = ["| " + " | ".join(map(esc, header)) + " |", "|" + "|".join(dashes) + "|",
                 *("| " + " | ".join(map(esc, r)) + " |" for r in rows)]
        number = self.numbers[f"t:{name}"]
        return f"*{number[0].upper()}{number[1:]}. {caption}*\n\n" + "\n".join(lines)

    def figure(self, key: str, file: str, width: str, caption: str) -> str:
        if not (REPORT_DIR / "figures" / file).is_file():
            raise ReportError(f"missing figure report/figures/{file}; run `baggage all`")
        number = self.numbers[key]
        number = number[0].upper() + number[1:]
        return f'![{number}](figures/{file} "{width}")\n\n*{number}. {caption}*'

    def ref(self, key: str) -> str:
        if key not in self.numbers:
            raise ReportError(f"unknown reference '{key}'")
        return self.numbers[key].replace(" ", NBSP)

    def _number(self) -> None:
        count = {"figure": 0, "table": 0}
        for kind, key in re.findall(r"\{\{(figure|table) ([\w:]+)", self.template):
            count[kind] += 1
            self.numbers[key if kind == "figure" else f"t:{key}"] = f"{'figure' if kind == 'figure' else 'tableau'} {count[kind]}"

    def _directive(self, text: str) -> str:
        name, _, rest = text.partition(" ")
        if name in ("find", "cell", "diff", "diff2", "gain", "param", "table", "figure", "ref"):
            return getattr(self, name)(*(a.strip() for a in re.split(r"\s+\|\s+", rest)))
        if hasattr(self, f"v_{name}"):
            return getattr(self, f"v_{name}")()
        raise ReportError(f"unknown directive '{{{{{text}}}}}'")

    def build(self, template: str) -> str:
        missing = [c for c in CLAIMS if c not in self.doc("findings")]
        if missing:
            raise ReportError("the conclusions changed, the French text must be rewritten. No longer in findings.md: " + " / ".join(missing))
        needed = self.table_with("comparison", "R needed (5 %)")
        if any(float(r[2].rstrip(" %")) > 5 for r in needed.rows):
            raise ReportError("comparison.md: a relative half-width is above 5 %, the text says none is")
        self.template = template
        self._number()
        text = re.sub(r"\{\{(.+?)\}\}(?!\})", lambda m: self._directive(m[1].strip()), template)
        # French typography: no line break before : ; ? ! % » nor after «
        text = re.sub(r"(?<=[\w)\]*$»]) (?=[:;?!»%](\s|$))", NBSP, text, flags=re.M)
        text = re.sub(r"(?<=\d) (?=(min|s|m|m/s|%|passagers|bagages|agents|guichets)\b|%)", NBSP, text)
        return text.replace("« ", f"«{NBSP}")


def load_builder(outputs: Path) -> Builder:
    missing = [p for p in DOCS.values() if not (outputs / p).is_file()]
    if missing:
        raise ReportError(f"missing in {outputs}/: {', '.join(missing)}; run `baggage all`")
    return Builder({k: (outputs / p).read_text(encoding="utf-8") for k, p in DOCS.items()},
                   {"baseline": load_config(BASELINE_PATH), **{p.stem: load_config(p) for p in sorted(SCENARIOS_DIR.glob("*.yaml"))}})


# --------------------------------------------------------------------------- #
# Export
# --------------------------------------------------------------------------- #

def export_pdf(md: Path, out: Path) -> None:
    """Markdown -> Typst (pandoc) -> PDF. Typst comes as a Python package: no LaTeX needed."""
    import pypandoc
    import typst

    source = pypandoc.convert_file(str(md), "typst", format="markdown", extra_args=[
        "--standalone", f"--template={REPORT_DIR / 'template.typ'}", f"--lua-filter={REPORT_DIR / 'filter.lua'}"])
    with tempfile.NamedTemporaryFile("w", suffix=".typ", dir=md.parent, delete=False, encoding="utf-8") as f:
        f.write(source)                                 # next to the report, so that figures/ is found
    try:
        typst.compile(f.name, output=str(out), root=str(md.parent))
    finally:
        Path(f.name).unlink()


def write_report(outputs: Path = PROJECT_ROOT / "outputs", out_dir: Path = REPORT_DIR) -> list[Path]:
    from .report_docx import export_docx

    template = (REPORT_DIR / "rapport.template.md").read_text(encoding="utf-8")
    md, pdf, docx = (out_dir / f"rapport.{ext}" for ext in ("md", "pdf", "docx"))
    md.write_text(load_builder(outputs).build(template), encoding="utf-8")
    export_pdf(md, pdf)
    export_docx(md, docx)
    return [md, pdf, docx]
