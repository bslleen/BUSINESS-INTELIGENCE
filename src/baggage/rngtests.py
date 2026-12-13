"""Random number generator tests (course Ch. III), PLAN.md §8.

Generators compared:

* PCG64   - NumPy's default generator, the one the model uses.
* MINSTD  - the "minimal standard" linear congruential generator (Park & Miller):
            x_{n+1} = 16807 x_n mod (2^31 - 1). A simple, decent LCG.
* RANDU   - the infamous IBM LCG: x_{n+1} = 65539 x_n mod 2^31. It looks fine in
            one dimension, but since 65539 = 2^16 + 3, consecutive triples satisfy
            x_{n+2} = 6 x_{n+1} - 9 x_n (mod 2^31): every triple lies on one of
            15 parallel planes in the unit cube.

Tests on U(0,1) samples (H0: the numbers are i.i.d. uniform), alpha = 0.05:

* chi-square uniformity (k equal bins)
* Kolmogorov-Smirnov against U(0,1)
* runs test above/below 0.5 (Wald-Wolfowitz), for independence
* autocorrelation at lags 1..10 (each r_k ~ N(0, 1/n)) and the Ljung-Box Q over lags 1..10
* serial test on non-overlapping pairs (d x d cells) and triples (d x d x d cells):
  chi-square on the cell counts; this is the test RANDU fails.

Second-level test (Knuth, "test of the tests"). At alpha = 0.05 even a perfect
generator rejects H0 in about 1 test out of 20, so ONE sample per test cannot
rank generators: a single p = 0.048 means nothing. Each test is therefore run
on R independent samples (R = 30 by default). If the generator is good, the R
p-values are themselves uniform on (0, 1): a Kolmogorov-Smirnov test on them
is the second-level test. A generator FAILS a test when that second-level
p-value is below ALPHA_2 = 0.01 (stricter than 0.05 because 18
generator x test decisions are made at once). The number of first-level
rejections (expected about R x 0.05) is reported as well.

Sampling checks ("échantillonnage"): the project's own samplers (inverse
transform for exp and tri, NumPy normal for norm, rejection for truncation)
are tested with KS against the theoretical CDF.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from .distributions import RandomStreams, parse_distribution

ALPHA = 0.05          # first level: one test on one sample
ALPHA_2 = 0.01        # second level: KS on the R p-values of a test


# --------------------------------------------------------------------------- #
# Generators
# --------------------------------------------------------------------------- #

@dataclass
class LCG:
    """x_{n+1} = (a x_n + c) mod m; u_n = x_n / m."""

    name: str
    a: int
    c: int
    m: int
    seed: int

    def integers(self, n: int) -> np.ndarray:
        x = self.seed
        out = np.empty(n, dtype=np.int64)
        a, c, m = self.a, self.c, self.m
        for i in range(n):
            x = (a * x + c) % m
            out[i] = x
        return out

    def uniforms(self, n: int) -> np.ndarray:
        return self.integers(n) / self.m


def minstd(seed: int = 1) -> LCG:
    return LCG("MINSTD (LCG, a = 16807, m = 2^31 - 1)", 16807, 0, 2 ** 31 - 1, seed)


def randu(seed: int = 1) -> LCG:
    if seed % 2 == 0:
        raise ValueError("RANDU needs an odd seed")
    return LCG("RANDU (LCG, a = 65539, m = 2^31)", 65539, 0, 2 ** 31, seed)


PCG64_NAME = "PCG64 (NumPy, used by the model)"


def generators(n: int, seed: int = 1) -> dict[str, np.ndarray]:
    """One sample of n numbers from each generator. RANDU needs an odd seed: 2*seed - 1."""
    return {
        PCG64_NAME: RandomStreams(seed)["rngtest.pcg64"].random(n),
        minstd(seed).name: minstd(seed).uniforms(n),
        randu(2 * seed - 1).name: randu(2 * seed - 1).uniforms(n),
    }


# --------------------------------------------------------------------------- #
# Tests
# --------------------------------------------------------------------------- #

def chi_square_uniformity(u: np.ndarray, k: int = 100) -> tuple[float, float]:
    counts = np.histogram(u, bins=k, range=(0.0, 1.0))[0]
    r = stats.chisquare(counts)
    return float(r.statistic), float(r.pvalue)


def ks_uniform(u: np.ndarray) -> tuple[float, float]:
    r = stats.kstest(u, "uniform")
    return float(r.statistic), float(r.pvalue)


def runs_test(u: np.ndarray) -> tuple[float, float]:
    """Runs above / below 0.5: z statistic, two-sided p-value."""
    above = u >= 0.5
    n1, n2 = int(above.sum()), int((~above).sum())
    runs = 1 + int(np.count_nonzero(above[1:] != above[:-1]))
    n = n1 + n2
    mean = 2 * n1 * n2 / n + 1
    var = 2 * n1 * n2 * (2 * n1 * n2 - n) / (n * n * (n - 1))
    z = (runs - mean) / math.sqrt(var)
    return z, float(2 * stats.norm.sf(abs(z)))


def autocorrelations(u: np.ndarray, lags: int = 10) -> np.ndarray:
    x = u - u.mean()
    denom = float(np.dot(x, x))
    return np.array([float(np.dot(x[:-k], x[k:])) / denom for k in range(1, lags + 1)])


def ljung_box(u: np.ndarray, lags: int = 10) -> tuple[float, float]:
    n = len(u)
    r = autocorrelations(u, lags)
    q = n * (n + 2) * float(np.sum(r ** 2 / (n - np.arange(1, lags + 1))))
    return q, float(stats.chi2.sf(q, df=lags))


def serial_test(u: np.ndarray, dim: int, d: int) -> tuple[float, float]:
    """Chi-square on non-overlapping dim-tuples counted in d^dim equal cells."""
    n_tuples = len(u) // dim
    cells = np.floor(u[: n_tuples * dim] * d).astype(int).clip(0, d - 1).reshape(n_tuples, dim)
    index = np.ravel_multi_index(cells.T, (d,) * dim)
    counts = np.bincount(index, minlength=d ** dim)
    r = stats.chisquare(counts)
    return float(r.statistic), float(r.pvalue)


def test_battery(u: np.ndarray) -> list[dict]:
    """All tests on one sample. Each row: test, statistic, p-value, decision at alpha."""
    rows = [
        ("Chi-square uniformity (100 bins)", *chi_square_uniformity(u, 100)),
        ("Kolmogorov-Smirnov vs U(0,1)", *ks_uniform(u)),
        ("Runs above/below 0.5 (z)", *runs_test(u)),
        ("Ljung-Box, autocorrelation lags 1-10", *ljung_box(u, 10)),
        ("Serial test, pairs (32 x 32 cells)", *serial_test(u, 2, 32)),
        ("Serial test, triples (16 x 16 x 16 cells)", *serial_test(u, 3, 16)),
    ]
    return [{"test": t, "statistic": s, "p_value": p, "decision": "accept H0" if p >= ALPHA else "REJECT H0"}
            for t, s, p in rows]


def randu_plane_check(u: np.ndarray) -> float:
    """Fraction of triples for which 9 u_n - 6 u_{n+1} + u_{n+2} is an integer
    (up to float rounding). 1.0 for RANDU (all triples on 15 planes), ~0 otherwise."""
    w = 9 * u[:-2] - 6 * u[1:-1] + u[2:]
    return float(np.mean(np.abs(w - np.round(w)) < 1e-6))


def run_rng_tests(n: int = 100_000, reps: int = 30, first_seed: int = 1
                  ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, np.ndarray]]:
    """Returns (summary over `reps` samples, detail of every sample, autocorrelations of
    the first sample, the first sample of each generator for the figures)."""
    detail, acf, first = [], [], None
    for r in range(reps):
        seed = first_seed + r
        samples = generators(n, seed)
        if first is None:
            first = samples
            for name, u in samples.items():
                for lag, rk in enumerate(autocorrelations(u, 10), start=1):
                    z = rk * math.sqrt(n)
                    acf.append({"generator": name, "lag": lag, "r": rk, "z": z,
                                "p_value": float(2 * stats.norm.sf(abs(z)))})
        for name, u in samples.items():
            for row in test_battery(u):
                detail.append({"generator": name, "sample": r + 1, "seed": seed, **row})
    detail = pd.DataFrame(detail)
    rows = []
    for (gen, test), part in detail.groupby(["generator", "test"], sort=False):
        pv = part["p_value"].to_numpy()
        p2 = float(stats.kstest(pv, "uniform").pvalue)
        rows.append({"generator": gen, "test": test, "samples": len(pv),
                     "rejections_at_0.05": int((pv < ALPHA).sum()), "expected_by_chance": len(pv) * ALPHA,
                     "median_p": float(np.median(pv)), "second_level_p": p2,
                     "verdict": "FAILS" if p2 < ALPHA_2 else "passes"})
    return pd.DataFrame(rows), detail, pd.DataFrame(acf), first


# --------------------------------------------------------------------------- #
# Sampling checks
# --------------------------------------------------------------------------- #

SAMPLING_CASES = {
    # spec in the config -> theoretical distribution (scipy)
    "exp(75)": ("inverse transform: x = -m ln(1 - U)", stats.expon(scale=75)),
    "tri(60, 90, 150)": ("inverse transform, two branches", stats.triang(c=(90 - 60) / 90, loc=60, scale=90)),
    "tri(3, 4, 6)": ("inverse transform, two branches", stats.triang(c=1 / 3, loc=3, scale=3)),
    "norm(5, 1.5)": ("NumPy normal (no closed-form inverse)", stats.norm(5, 1.5)),
    "norm(300, 90, min=60)": ("normal + rejection (truncation)",
                              stats.truncnorm(a=(60 - 300) / 90, b=np.inf, loc=300, scale=90)),
}


def sampling_checks(n: int = 50_000, seed: int = 1) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    rows, samples = [], {}
    for spec, (method, dist) in SAMPLING_CASES.items():
        x = parse_distribution(spec).sample_many(RandomStreams(seed)[f"rngtest.sampling.{spec}"], n)
        r = stats.kstest(x, dist.cdf)
        samples[spec] = x
        rows.append({"distribution": spec, "method": method, "n": n, "KS statistic": float(r.statistic),
                     "p_value": float(r.pvalue), "decision": "accept H0" if r.pvalue >= ALPHA else "REJECT H0",
                     "sample mean": float(x.mean()), "theoretical mean": float(dist.mean())})
    return pd.DataFrame(rows), samples


# --------------------------------------------------------------------------- #
# Report (`baggage rngtest`)
# --------------------------------------------------------------------------- #

def run_rngtest_report(n: int, reps: int, out_dir, fig_dir, lang: str = "fr") -> tuple[pd.DataFrame, list]:
    from pathlib import Path

    from . import figures
    from .comparison import markdown

    out_dir, fig_dir = Path(out_dir), (Path(fig_dir) if fig_dir is not None else None)
    summary, detail, acf, first = run_rng_tests(n, reps)
    sampling, samples = sampling_checks()
    planes = {name: randu_plane_check(u) for name, u in first.items()}

    out_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out_dir / "rng_summary.csv", index=False)
    detail.to_csv(out_dir / "rng_every_sample.csv", index=False)
    acf.to_csv(out_dir / "rng_autocorrelation.csv", index=False)
    sampling.to_csv(out_dir / "sampling_checks.csv", index=False)

    short = lambda g: g.split(" (")[0]
    tbl = summary.assign(cell=[f"{v} ({r}/{s}, p₂ = {p:.3f})" for v, r, s, p in zip(
        summary["verdict"], summary["rejections_at_0.05"], summary["samples"], summary["second_level_p"])])
    grid = tbl.pivot_table(index="test", columns="generator", values="cell", aggfunc="first", sort=False)
    grid.columns = [short(c) for c in grid.columns]
    first_sample = detail[detail["sample"] == 1].assign(
        cell=lambda d: [f"{s:.4g} (p = {p:.3f}) {'✓' if p >= ALPHA else '✗'}" for s, p in zip(d["statistic"], d["p_value"])])
    one = first_sample.pivot_table(index="test", columns="generator", values="cell", aggfunc="first", sort=False)
    one.columns = [short(c) for c in one.columns]
    samp = sampling[["distribution", "method", "KS statistic", "p_value", "decision", "sample mean",
                     "theoretical mean"]].copy()
    samp["KS statistic"] = samp["KS statistic"].map(lambda x: f"{x:.4f}")
    samp["p_value"] = samp["p_value"].map(lambda x: f"{x:.3f}")
    samp["sample mean"] = samp["sample mean"].map(lambda x: f"{x:.3f}")
    samp["theoretical mean"] = samp["theoretical mean"].map(lambda x: f"{x:.3f}")
    fails = summary[summary["verdict"] == "FAILS"]

    text = "\n".join([
        "# Random number generator tests (Phase 4b)\n",
        f"Three generators, {reps} independent samples of n = {n} numbers each. H0: the numbers are i.i.d. U(0,1).\n",
        "- **PCG64**: NumPy's generator, used by every random stream of the model.",
        "- **MINSTD**: the minimal-standard LCG, x ← 16807·x mod (2³¹ − 1).",
        "- **RANDU**: x ← 65539·x mod 2³¹. Since 65539 = 2¹⁶ + 3, x_{n+2} = 6x_{n+1} − 9x_n (mod 2³¹): "
        "consecutive triples lie on 15 planes.\n",
        "## Verdict over all samples (second-level test)\n",
        "At α = 0.05, even a perfect generator rejects one test in twenty, so a single p-value cannot rank "
        f"generators. Each test is run on the {reps} samples; for a good generator the {reps} p-values are "
        "uniform on (0, 1). A Kolmogorov-Smirnov test on them gives the second-level p-value p₂, and the "
        "generator **fails** the test if p₂ < 0.01. Cells: verdict (first-level rejections at 0.05 / samples, "
        f"p₂). About {reps * ALPHA:.1f} rejections are expected by chance.\n",
        markdown(grid.rename_axis("test")),
        "\n**Failures:** " + ("; ".join(f"{short(g)}: {t}" for g, t in zip(fails["generator"], fails["test"]))
                               if len(fails) else "none") + ".\n",
        "RANDU passes every one-dimensional test (uniformity, runs, autocorrelation) and every test on pairs. It "
        "fails only on triples, where its 15 planes leave most of the 16 × 16 × 16 cells empty. Share of "
        "triples with 9u_n − 6u_{n+1} + u_{n+2} an integer: "
        + ", ".join(f"{short(g)} {100 * v:.0f} %" for g, v in planes.items())
        + " (figure `rng_planes.png`).\n",
        "## First sample in detail (statistic, p-value, ✓ = H0 accepted at 0.05)\n",
        markdown(one.rename_axis("test")),
        "\nAutocorrelations at lags 1-10 of this first sample (`rng_autocorrelation.png`): values outside "
        "±1.96/√n per generator: " + ", ".join(
            f"{short(g)} {int((d['p_value'] < ALPHA).sum())}/10" for g, d in acf.groupby("generator", sort=False))
        + f". With 10 lags, about 0.5 per generator is expected outside the band by chance, and isolated points "
        f"outside are not evidence of a defect: the Ljung-Box test over the {reps} samples (table above) shows "
        f"none for any generator.\n",
        "## Sampling checks (échantillonnage)\n",
        "The project's own samplers (distributions.py), driven by PCG64, against the theoretical CDF "
        "(Kolmogorov-Smirnov, n = 50 000). Exponential: inverse transform x = −m·ln(1 − U). Triangular: "
        "inverse transform with two branches, split at F(mode) = (mode − min)/(max − min). Truncated normal: "
        "rejection (redraw until inside the bounds), which gives the exact truncated law.\n",
        markdown(samp.set_index("distribution")),
    ]) + "\n"
    (out_dir / "rngtest.md").write_text(text, encoding="utf-8")
    files = [out_dir / f for f in ("rngtest.md", "rng_summary.csv", "rng_every_sample.csv",
                                   "rng_autocorrelation.csv", "sampling_checks.csv")]
    if fig_dir is not None:
        files.append(figures.rng_planes(first, fig_dir / "rng_planes.png", lang))
        files.append(figures.rng_autocorr(acf, n, fig_dir / "rng_autocorrelation.png", lang))
        files.append(figures.sampling_check(samples, SAMPLING_CASES, fig_dir / "sampling_check.png", lang))
    return summary, files
