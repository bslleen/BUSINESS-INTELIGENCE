"""Command-line interface: ``baggage <command> ...``.

Commands that belong to later phases are already listed (so ``--help`` shows
the full plan) but print which phase will add them.
"""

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

# Commands not implemented yet -> (phase, one-line help)
PLANNED = {
    "compare": ("3", "compare scenarios over R replications"),
    "viz": ("5", "animated replay of a trace (pygame)"),
    "video": ("7", "export an MP4 of a trace"),
    "formal": ("4b", "FSM, Petri net and Markov diagrams + checks"),
    "rngtest": ("4b", "random number generator test report"),
}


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


def _planned(name: str):
    phase, _ = PLANNED[name]

    def handler(_args: argparse.Namespace) -> int:
        print(f"'baggage {name}' is not implemented yet (planned for Phase {phase}, see PLAN.md §11).",
              file=sys.stderr)
        return 2

    return handler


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

    p = sub.add_parser("sample", help="draw from a distribution string, e.g. \"tri(3,4,6)\"")
    p.add_argument("spec", help='distribution, e.g. "norm(300, 90, min=60)"')
    p.add_argument("--n", type=int, default=100_000, help="number of draws (default 100000)")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--show", type=int, default=0, metavar="K", help="also print the first K values")
    p.set_defaults(func=cmd_sample)

    for name, (phase, help_text) in PLANNED.items():
        p = sub.add_parser(name, help=f"{help_text}  [Phase {phase}]")
        p.set_defaults(func=_planned(name))

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    # Planned commands accept any arguments for now (so the documented syntax
    # reaches the "not implemented yet" message); the others are strict.
    args, extra = parser.parse_known_args(argv)
    if extra and args.command not in PLANNED:
        parser.error(f"unrecognized arguments: {' '.join(extra)}")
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
