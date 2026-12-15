"""Command-line interface: ``baggage <command> ...``."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

from . import __version__
from .config import ConfigError, load_config
from .distributions import DistributionError, RandomStreams, parse_distribution

# --------------------------------------------------------------------------- #
# Implemented commands
# --------------------------------------------------------------------------- #

def cmd_config(args: argparse.Namespace) -> int:
    """Load a config (resolving 'extends'), validate it, print the result."""
    config = load_config(args.path)
    print(f"# {config.name}: {config.description}" if config.description else f"# {config.name}")
    print(f"# OK - {len(config.flights)} flight(s), {sum(f.n_pax for f in config.flights)} passengers, "
          f"{len(config.carousels)} carousel(s)")
    print(yaml.safe_dump(config.to_dict(), sort_keys=False, allow_unicode=True), end="")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    """One replication: write the trace and the KPI JSON, print a summary."""
    from .kpis import compute_kpis, format_summary
    from .model import simulate

    config = load_config(args.config)
    seed = config.seed if args.seed is None else args.seed
    trace = simulate(config, seed=seed)
    kpis = compute_kpis(trace)

    out = Path(args.out)
    stem = f"{config.name}_seed{seed}"
    trace_path = trace.save(out / f"{stem}.{args.format}")
    kpi_path = out / f"{stem}_kpis.json"
    kpi_path.write_text(json.dumps(kpis, indent=2), encoding="utf-8")

    print(format_summary(kpis))
    print()
    print(f"trace : {trace_path}  ({len(trace.events)} events)")
    print(f"KPIs  : {kpi_path}")
    return 0 if trace.completed else 3


def _print_table(title: str, df) -> None:
    import pandas as pd

    print(f"\n{title}")
    with pd.option_context("display.width", 250, "display.max_columns", None, "display.max_colwidth", 60):
        print(df.to_string())


def cmd_compare(args: argparse.Namespace) -> int:
    """R replications per scenario (CRN), CIs, paired differences, figures."""
    from .comparison import TABLE_TITLES, run_compare

    tables = run_compare(args.scenarios, args.reps, args.jobs, Path(args.out),
                         None if args.no_figures else Path(args.figures), baseline=Path(args.baseline))
    for key, title in TABLE_TITLES:
        _print_table(title, tables[key])
    print("\nfiles:\n  " + "\n  ".join(str(f) for f in tables["files"]))
    return 0


def cmd_findings(args: argparse.Namespace) -> int:
    """Write the main conclusions, with their numbers, from saved compare + sweep results."""
    from .findings import write_findings

    path = write_findings(Path(args.compare_dir), Path(args.sweeps_dir), Path(args.out))
    print(path.read_text(encoding="utf-8"))
    print(f"\nwritten: {path}")
    return 0


def cmd_representative(args: argparse.Namespace) -> int:
    """The seed whose paired difference B - A is closest to the mean over all replications."""
    from .experiment import representative_seed
    from .findings import load_compare

    runs = load_compare(Path(args.compare_dir))
    for name in (args.a, args.b):
        if name not in runs:
            print(f"error: no scenario '{name}' in {args.compare_dir}; choose from {', '.join(runs)}", file=sys.stderr)
            return 1
    r = representative_seed(runs[args.b], runs[args.a])
    print(f"seed {r['seed']}: carousel wait B - A = {r['diff']:+.2f} min (mean of {r['n']} runs: {r['mean_diff']:+.2f} min)")
    return 0


def cmd_formal(args: argparse.Namespace) -> int:
    """State machines on every trace, Petri net properties, Markov chain, diagrams."""
    from .formal.report import run_formal

    result = run_formal(args.reps, args.jobs, Path(args.out), None if args.no_figures else Path(args.figures))
    print(result.files[0].read_text(encoding="utf-8"))
    print("files:\n  " + "\n  ".join(str(f) for f in result.files))
    return 0 if int(result.fsm["rejected"].sum()) == 0 else 4


def cmd_rngtest(args: argparse.Namespace) -> int:
    """PCG64 vs MINSTD vs RANDU test battery, and the sampling checks."""
    from .rngtests import run_rngtest_report

    lang = load_config(Path("configs/baseline.yaml")).lang if Path("configs/baseline.yaml").is_file() else "fr"
    summary, files = run_rngtest_report(args.n, args.reps, args.out, None if args.no_figures else args.figures, lang)
    print(files[0].read_text(encoding="utf-8"))
    print("files:\n  " + "\n  ".join(str(f) for f in files))
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    """M/M/c sub-model vs Erlang C, Little's law on the model's traces, face validity."""
    from .validation import run_validation

    result = run_validation(args.reps, args.customers, args.warmup, args.jobs, Path(args.out),
                            None if args.no_figures else Path(args.figures), rhos=args.rho)
    print(result.files[0].read_text(encoding="utf-8"))
    print("files:\n  " + "\n  ".join(str(f) for f in result.files))
    misses = int((~result.mmc_table["theory_in_ci"]).sum())
    print(f"\nVérification all passed: {result.all_verification_passed}. "
          f"Erlang C inside the simulation's 95 % CI: {len(result.mmc_table) - misses}/{len(result.mmc_table)}; "
          f"max Little's-law relative error: {result.little['rel_error'].max():.1e}")
    return 0


def cmd_sweep(args: argparse.Namespace) -> int:
    """One-at-a-time sensitivity sweeps (presets from PLAN.md §7, or a custom one)."""
    from .comparison import run_custom_sweep, run_sweeps, sweep_table
    from .experiment import SWEEP_PRESETS

    out, figs = Path(args.out), None if args.no_figures else Path(args.figures)
    if args.param:
        if not args.values:
            print("error: --param needs --values", file=sys.stderr)
            return 1
        values = [yaml.safe_load(v) for v in args.values]       # "3" -> 3, "0.4" -> 0.4
        df = run_custom_sweep(Path(args.config), args.param, values, args.reps, args.jobs, out, figs)
        _print_table(f"Sweep {args.param} ({args.reps} replications, 95 % CI)", sweep_table(df))
        return 0
    presets = list(SWEEP_PRESETS) if args.preset == "all" else [args.preset]
    for name, df in run_sweeps(presets, args.reps, args.jobs, out, figs).items():
        _print_table(f"Sweep '{name}' ({args.reps} replications, 95 % CI)", sweep_table(df))
    print(f"\nCSV in {out}/" + (f", figures in {figs}/" if figs else ""))
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    """report/rapport.md, .pdf and .docx, with every number read from the result files."""
    from .report import ReportError, write_report

    try:
        files = write_report(Path(args.results), Path(args.out))
    except ReportError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except ImportError as exc:
        print(f"error: 'baggage report' needs the report extra: pip install -e \".[report]\" ({exc})", file=sys.stderr)
        return 1
    print("files:\n  " + "\n  ".join(str(f) for f in files))
    return 0


def cmd_all(args: argparse.Namespace) -> int:
    """Regenerate every table, figure, video and the report."""
    from .pipeline import run_all

    return run_all(videos=not args.skip_videos)


def cmd_sample(args: argparse.Namespace) -> int:
    """Draw from a distribution string and compare sample vs theoretical moments."""
    dist = parse_distribution(args.spec)
    rng = RandomStreams(args.seed)["cli_sample"]
    x = dist.sample_many(rng, args.n)

    print(f"distribution : {dist}")
    print(f"samples      : n = {args.n}, seed = {args.seed}")
    print(f"sample mean  : {x.mean():.4f}")
    print(f"sample sd    : {x.std(ddof=1):.4f}")
    print(f"min / max    : {x.min():.4f} / {x.max():.4f}")
    label = " (untruncated)" if dist.is_truncated else ""
    print(f"theory mean  : {dist.mean:.4f}{label}")
    print(f"theory sd    : {np.sqrt(dist.variance):.4f}{label}")
    if args.show:
        print("first values :", ", ".join(f"{v:.3f}" for v in x[: args.show]))
    return 0


# --------------------------------------------------------------------------- #
# Parser
# --------------------------------------------------------------------------- #

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="baggage",
        description="Airport baggage-claim discrete-event simulation (SimPy).",
    )
    parser.add_argument("--version", action="version", version=f"baggage-sim {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="<command>")

    p = sub.add_parser("config", help="validate a config/scenario file and print the merged result")
    p.add_argument("path", help="YAML file, e.g. configs/scenarios/s1_more_agents.yaml")
    p.set_defaults(func=cmd_config)

    p = sub.add_parser("run", help="run one simulation -> trace + KPI JSON + summary")
    p.add_argument("--config", default="configs/baseline.yaml", help="YAML config (default: configs/baseline.yaml)")
    p.add_argument("--seed", type=int, default=None, help="seed (default: the config's seed)")
    p.add_argument("--out", default="outputs", help="output folder (default: outputs/)")
    p.add_argument("--format", choices=["parquet", "json"], default="parquet", help="trace format")
    p.set_defaults(func=cmd_run)

    from .experiment import SWEEP_PRESETS, default_jobs

    p = sub.add_parser("compare", help="compare scenarios over R replications (CRN, CIs, paired diffs, figures)")
    p.add_argument("--scenarios", nargs="+", default=sorted(str(f) for f in Path("configs/scenarios").glob("*.yaml")),
                   help="scenario files (default: configs/scenarios/*.yaml); the baseline is always included")
    p.add_argument("--baseline", default="configs/baseline.yaml")
    p.add_argument("--reps", type=int, default=40, help="replications per scenario (default 40)")
    p.add_argument("--jobs", type=int, default=default_jobs(), help="parallel processes (results do not depend on it)")
    p.add_argument("--out", default="outputs/compare", help="CSV / markdown output folder")
    p.add_argument("--figures", default="report/figures", help="figure folder")
    p.add_argument("--no-figures", action="store_true")
    p.set_defaults(func=cmd_compare)

    p = sub.add_parser("sweep", help="sensitivity sweeps (presets: " + ", ".join(SWEEP_PRESETS) + ", all)")
    p.add_argument("--preset", choices=[*SWEEP_PRESETS, "all"], default="all")
    p.add_argument("--config", default="configs/baseline.yaml", help="config for a custom sweep (--param)")
    p.add_argument("--param", help="custom parameter path, e.g. ramp.agents or carousels[*].speed_mps")
    p.add_argument("--values", nargs="+", help="values for --param")
    p.add_argument("--reps", type=int, default=40)
    p.add_argument("--jobs", type=int, default=default_jobs())
    p.add_argument("--out", default="outputs/sweeps")
    p.add_argument("--figures", default="report/figures")
    p.add_argument("--no-figures", action="store_true")
    p.set_defaults(func=cmd_sweep)

    p = sub.add_parser("validate", help="validation: M/M/c vs Erlang C, Little's law, face validity")
    p.add_argument("--reps", type=int, default=40, help="replications (default 40)")
    p.add_argument("--customers", type=int, default=20_000, help="customers per M/M/c replication")
    p.add_argument("--warmup", type=int, default=2_000, help="customers deleted at the start (warm-up)")
    p.add_argument("--rho", type=float, nargs="+", default=[0.5, 0.7, 0.9], help="utilizations to test")
    p.add_argument("--jobs", type=int, default=default_jobs())
    p.add_argument("--out", default="outputs/validation")
    p.add_argument("--figures", default="report/figures")
    p.add_argument("--no-figures", action="store_true")
    p.set_defaults(func=cmd_validate)

    # `baggage viz ...` is handed to the viz package (pygame), imported only then:
    # the engine itself never imports pygame.
    sub.add_parser("viz", help="animated replay of a trace (pygame); see `baggage viz --help`", add_help=False)
    sub.add_parser("video", help="export a replay to MP4 (1080p); see `baggage video --help`", add_help=False)
    sub.add_parser("stills", help="replay screenshots and the README GIF; see `baggage stills --help`", add_help=False)

    p = sub.add_parser("report", help="build report/rapport.md, .pdf and .docx from the saved results")
    p.add_argument("--results", default="outputs", help="folder of the results (default outputs/)")
    p.add_argument("--out", default="report", help="output folder; it must hold figures/ (default report/)")
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("all", help="regenerate everything: tables, figures, videos and report")
    p.add_argument("--skip-videos", action="store_true", help="do not export the three MP4 files (the slowest step)")
    p.set_defaults(func=cmd_all)

    p = sub.add_parser("formal", help="state machines on every trace, Petri net, Markov chain, diagrams")
    p.add_argument("--reps", type=int, default=40, help="replications per scenario (default 40)")
    p.add_argument("--jobs", type=int, default=default_jobs())
    p.add_argument("--out", default="outputs/formal")
    p.add_argument("--figures", default="report/figures")
    p.add_argument("--no-figures", action="store_true")
    p.set_defaults(func=cmd_formal)

    p = sub.add_parser("rngtest", help="random number generator tests: PCG64 vs MINSTD vs RANDU, sampling checks")
    p.add_argument("--n", type=int, default=100_000, help="numbers per sample (default 100000)")
    p.add_argument("--reps", type=int, default=30, help="independent samples per test (default 30)")
    p.add_argument("--out", default="outputs/rngtest")
    p.add_argument("--figures", default="report/figures")
    p.add_argument("--no-figures", action="store_true")
    p.set_defaults(func=cmd_rngtest)

    p = sub.add_parser("findings", help="write the main conclusions (with CIs) from saved compare + sweep results")
    p.add_argument("--compare-dir", default="outputs/compare")
    p.add_argument("--sweeps-dir", default="outputs/sweeps")
    p.add_argument("--out", default="outputs/compare/findings.md")
    p.set_defaults(func=cmd_findings)

    p = sub.add_parser("representative", help="seed whose difference B - A is closest to the mean (to choose a video)")
    p.add_argument("a", help="scenario A, e.g. s4_two_flights_same_belt")
    p.add_argument("b", help="scenario B, e.g. s5_two_flights_two_belts")
    p.add_argument("--compare-dir", default="outputs/compare")
    p.set_defaults(func=cmd_representative)

    p = sub.add_parser("sample", help="draw from a distribution string, e.g. \"tri(3,4,6)\"")
    p.add_argument("spec", help='distribution, e.g. "norm(300, 90, min=60)"')
    p.add_argument("--n", type=int, default=100_000, help="number of draws (default 100000)")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--show", type=int, default=0, metavar="K", help="also print the first K values")
    p.set_defaults(func=cmd_sample)

    return parser


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] in (["viz"], ["video"], ["stills"]):
        try:
            if argv[0] == "viz":
                from viz.app import main as viz_main
            else:
                import imageio_ffmpeg  # noqa: F401  (part of the viz extra)
                import pygame  # noqa: F401

                if argv[0] == "video":
                    from viz.video import main as viz_main
                else:
                    from viz.stills import main as viz_main
        except ImportError as exc:
            print(f"error: 'baggage {argv[0]}' needs the viz extra: pip install -e \".[viz]\" ({exc})", file=sys.stderr)
            return 1
        return viz_main(argv[1:])
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        parser.print_help()
        return 0
    try:
        return args.func(args)
    except (ConfigError, DistributionError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
