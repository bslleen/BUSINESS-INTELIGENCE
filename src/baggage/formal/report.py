"""`baggage formal`: state-machine conformity on every trace, Petri net analysis,
Markov chain vs closed form vs simulation, and all the diagrams."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from ..config import Config, load_config
from ..experiment import BASELINE_PATH, SCENARIOS_DIR, _map, t_interval
from ..model import simulate
from ..theory import arrival_rate_for
from . import diagrams
from .fsm import BAG, CART, FLIGHT, LOADER, PASSENGER, check_trace
from .markov import compare_closed_form
from .petri import analyse, baggage_claim_net, final_marking

MARKOV_RHO = 0.8
MARKOV_KMAX = 25


def _fsm_job(args):
    config, seed = args
    table = check_trace(simulate(config, seed=seed))
    table.insert(0, "seed", seed)
    table.insert(0, "scenario", config.name)
    return table


def fsm_conformity(configs: Sequence[Config], reps: int, jobs: int) -> pd.DataFrame:
    parts = _map(_fsm_job, [(c, c.seed + r) for c in configs for r in range(reps)], jobs)
    return pd.concat(parts, ignore_index=True)


def _markov_job(args):
    from ..validation import mmc_submodel

    lam, mu, c, n, warmup, seed = args
    return mmc_submodel(lam, mu, c, n, warmup, seed, state_kmax=MARKOV_KMAX)["time_in_state"]


def markov_check(mu: float, c: int, reps: int, n_customers: int, warmup: int, jobs: int) -> pd.DataFrame:
    lam = arrival_rate_for(MARKOV_RHO, mu, c)
    table = compare_closed_form(lam, mu, c, n_max=400).iloc[: MARKOV_KMAX + 1].copy()
    hists = np.array(_map(_markov_job, [(lam, mu, c, n_customers, warmup, 1 + r) for r in range(reps)], jobs))
    cis = [t_interval(hists[:, k]) for k in range(MARKOV_KMAX + 1)]
    # the last simulated bin is "k >= KMAX": compare it with the closed-form tail
    tail = compare_closed_form(lam, mu, c, n_max=400)["pi_closed_form"].iloc[MARKOV_KMAX:].sum()
    closed = table["pi_closed_form"].to_numpy().copy()
    closed[-1] = tail
    table["pi_closed_form_binned"] = closed
    table["sim_mean"] = [ci["mean"] for ci in cis]
    table["sim_half_width"] = [ci["half_width"] for ci in cis]
    table["closed_in_ci"] = [ci["ci_low"] <= p <= ci["ci_high"] for ci, p in zip(cis, closed)]
    table.attrs.update({"lam": lam, "mu": mu, "c": c, "rho": MARKOV_RHO, "reps": reps})
    return table


@dataclass
class FormalResult:
    fsm: pd.DataFrame
    petri: dict
    markov: pd.DataFrame
    files: list


def report_markdown(r: FormalResult, reps: int) -> str:
    from ..comparison import markdown

    f = r.fsm
    agg = f.groupby(["scenario", "machine"], sort=False).agg(
        runs=("seed", "nunique"), entities=("entities", "sum"), events=("events", "sum"),
        rejected=("rejected", "sum")).reset_index()
    pivot = agg.pivot_table(index="scenario", columns="machine", values="entities", sort=False)
    fsm_md = pd.DataFrame({
        m: [f"{int(pivot.loc[s, m])}" for s in pivot.index] for m in pivot.columns
    }, index=pd.Index(pivot.index, name="scenario (entities checked)"))
    fsm_md["events replayed"] = [f"{int(agg[agg.scenario == s]['events'].sum())}" for s in pivot.index]
    fsm_md["rejected"] = [f"{int(agg[agg.scenario == s]['rejected'].sum())}" for s in pivot.index]

    a = r.petri
    net = a["net"]
    bounds_md = pd.DataFrame({"place": list(a["bounds"]), "meaning": [net.place_labels[p] for p in a["bounds"]],
                              "max tokens": list(a["bounds"].values())}).set_index("place")
    inv_md = pd.DataFrame({"P-invariant": list(a["invariants"]),
                           "holds in every reachable marking": ["yes" if ok else "**NO**" for ok, _ in a["invariants"].values()],
                           "value": [v for _, v in a["invariants"].values()]}).set_index("P-invariant")
    trans = pd.DataFrame({"transition": list(a["quasi_live"]),
                          "quasi-live (fires at least once)": ["yes" if v else "no" for v in a["quasi_live"].values()],
                          "live (can always fire again)": ["yes" if v else "no" for v in a["live"].values()]}
                         ).set_index("transition")

    m = r.markov
    mk_md = pd.DataFrame({
        "k": m["k"].astype(str).where(m["k"] < MARKOV_KMAX, f"≥ {MARKOV_KMAX}"),
        "π_k closed form": m["pi_closed_form_binned"].map(lambda x: f"{x:.5f}"),
        "π_k from πQ = 0": m["pi_ctmc"].map(lambda x: f"{x:.5f}").where(m["k"] < MARKOV_KMAX, "(tail)"),
        "simulated share of time (mean ± 95 % CI)": [f"{x:.5f} ± {h:.5f}" for x, h in zip(m["sim_mean"], m["sim_half_width"])],
        "closed form in CI": m["closed_in_ci"].map(lambda b: "yes" if b else "**no**"),
    }).set_index("k")
    at = m.attrs
    diff = m["abs_diff"].iloc[:MARKOV_KMAX].max()

    return "\n".join([
        "# Formal models (Phase 4b)\n",
        "## 1. Finite state machines (automates finis): conformity of every trace\n",
        "Machines: passenger, bag, cart, flight, belt loader (diagrams `fsm_*.png`). Every row of every trace is "
        "replayed through its entity's machine; an event with no enabled transition (guard included) rejects "
        "the trace, and a completed run must leave every passenger in EXITED and every bag in PICKED. "
        f"{reps} replications per scenario. Cells: number of entities checked.\n",
        markdown(fsm_md),
        f"\n**{int(f['rejected'].sum())} rejected entities out of {int(f['entities'].sum())}, "
        f"{int(f['events'].sum())} events replayed.**\n",
        "## 2. Petri net (réseau de Petri) of the core synchronization\n",
        "One passenger with 2 bags; one agent, one cart, one loader, one booth; belt capacity 1 (so that the "
        "belt-capacity constraint is active). Resources are places whose tokens are taken and returned (dashed, "
        "orange in `petri_net.png`). `pick` needs a bag on the belt **and** its owner waiting; `exit` needs both "
        "bags picked (arc weight 2). Untimed net; a cart carries one bag per trip.\n",
        f"Reachability graph (`petri_reachability.png`): **{a['n_markings']} markings, {a['n_edges']} arcs**.\n",
        "### Properties (course vocabulary)\n",
        f"- **Bornitude (boundedness):** yes, the graph is finite; the net is {a['k_bound']}-bounded (no place "
        f"ever holds more than {a['k_bound']} tokens). The belt never holds more than its capacity: "
        f"**{'yes' if a['belt_within_capacity'] else 'NO'}** (max {a['bounds']['P_belt']}).",
        f"- **Blocage (deadlock):** the only dead marking is the final one "
        f"(`{a['dead_markings']}`): **{'yes' if a['only_dead_marking_is_final'] else 'NO'}**. The process can "
        "never get stuck before the passenger has left with both bags.",
        "- **Quasi-vivacité:** every transition can fire at least once. **Vivacité (liveness):** no transition "
        "is live in the strict sense (able to fire again from every reachable marking). This is expected: the "
        "net describes one terminating process (each bag is handled once), not a cyclic one.",
        f"- **Réversibilité:** {'yes' if a['reversible'] else 'no'}. The initial marking cannot be reached again "
        "once a bag has left the hold: bags are not put back into the aircraft and the passenger does not "
        "return. Again expected for a terminating process; a cyclic version (a new flight resetting the "
        "marking) would be needed for reversibility.\n",
        markdown(trans),
        "\n### Bounds and P-invariants\n",
        markdown(bounds_md),
        "\n",
        markdown(inv_md),
        "\n## 3. Markov chain (chaîne de Markov) of passport control\n",
        f"Birth-death chain of the M/M/c queue: state k = passengers in passport control, births λ, deaths "
        f"min(k, c)·μ (`markov_chain.png`). c = {at['c']}, mean service {1 / at['mu']:g} s, ρ = {at['rho']}. "
        f"π solved numerically from the generator Q (truncated at 400 states) matches the closed form within "
        f"**{diff:.1e}**. Simulated share of time in each state: passport-only sub-model, {at['reps']} "
        f"replications, warm-up deleted. The closed form is inside the simulation's 95 % CI for "
        f"**{int(m['closed_in_ci'].sum())} of {len(m)}** states.\n",
        markdown(mk_md),
    ]) + "\n"


def run_formal(reps: int, jobs: int, out_dir: Path, fig_dir: Path | None, n_customers: int = 20_000,
               warmup: int = 2_000, log=print) -> FormalResult:
    from .. import figures

    configs = [load_config(p) for p in [BASELINE_PATH, *sorted(SCENARIOS_DIR.glob("*.yaml"))]]
    log(f"state machines: {len(configs)} scenarios x {reps} replications")
    fsm = fsm_conformity(configs, reps, jobs)

    log("Petri net: reachability graph")
    net = baggage_claim_net(n_bags=2, belt_capacity=1)
    petri = analyse(net, n_bags=2, belt_capacity=1)
    petri["net"] = net

    base = load_config(BASELINE_PATH)
    mu, c = 1.0 / base.passport.service.mean, base.passport.booths
    log(f"Markov chain: M/M/{c}, rho = {MARKOV_RHO}, {reps} replications")
    markov = markov_check(mu, c, reps, n_customers, warmup, jobs)

    out_dir.mkdir(parents=True, exist_ok=True)
    fsm.to_csv(out_dir / "fsm_conformity.csv", index=False)
    markov.to_csv(out_dir / "markov.csv", index=False)
    g = petri["graph"]
    pd.DataFrame([{"marking": f"M{i}", **net.as_dict(mk)} for i, mk in enumerate(g.markings)]).fillna(0).to_csv(
        out_dir / "petri_markings.csv", index=False)
    result = FormalResult(fsm, petri, markov, [])
    (out_dir / "formal.md").write_text(report_markdown(result, reps), encoding="utf-8")
    files = [out_dir / f for f in ("formal.md", "fsm_conformity.csv", "petri_markings.csv", "markov.csv")]

    if fig_dir is not None:
        fr = base.lang == "fr"
        for machine, title in [(PASSENGER, "Automate du passager" if fr else "Passenger state machine"),
                               (BAG, "Automate du bagage" if fr else "Bag state machine"),
                               (CART, "Automate du chariot" if fr else "Cart state machine"),
                               (FLIGHT, "Automate du vol" if fr else "Flight state machine"),
                               (LOADER, "Automate du bagagiste (chargement du tapis)" if fr else "Belt loader")]:
            rankdir = "TB"      # vertical: labels sit beside the edges, never on them
            files += diagrams.save(diagrams.fsm_diagram(machine, title, rankdir), fig_dir, f"fsm_{machine.name}")
        files += diagrams.save(diagrams.petri_diagram(net, "Réseau de Petri : 1 passager, 2 bagages" if fr
                                                      else "Petri net: 1 passenger, 2 bags"), fig_dir, "petri_net")
        final = [i for i, mk in enumerate(g.markings) if net.as_dict(mk) == final_marking(net, 2)][0]
        files += diagrams.save(diagrams.reachability_diagram(
            g, (f"Graphe des marquages accessibles ({len(g.markings)} marquages)" if fr
                else f"Reachability graph ({len(g.markings)} markings)"), final), fig_dir, "petri_reachability")
        files += diagrams.save(diagrams.markov_diagram(c, 9, ("Chaîne de Markov M/M/6 du contrôle passeport\n(orange : les 6 guichets sont occupés, k ≥ 6)" if fr
                                                              else "M/M/6 Markov chain of passport control\n(orange: all 6 booths busy, k ≥ 6)")),
                               fig_dir, "markov_chain")
        files.append(figures.markov_pi(markov, fig_dir / "markov_pi.png", base.lang))
    result.files = files
    return result
