# baggage-sim

Discrete-event simulation (SimPy) of an airport baggage claim, from aircraft
on-blocks to the passenger leaving with their bags. Project for the
*Modélisation et simulation* module. The full design is in [PLAN.md](PLAN.md).

**Research question:** which operational changes (staff, carts, priority
handling, carousel allocation, passport capacity) reduce average and
worst-case waiting time at baggage claim, and by how much?

## Install

Python 3.11 or newer.

```bash
cd baggage-sim
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"          # engine + tests
# later phases:  pip install -e ".[all]"   (pygame-ce, streamlit, graphviz, ...)
```

## Usage

```bash
baggage run                                      # baseline, seed from the config -> outputs/
baggage run --config configs/scenarios/s6_fast_passport.yaml --seed 3
baggage run --format json                        # JSON trace instead of Parquet
baggage --help                                   # list all commands
baggage config configs/baseline.yaml             # validate + print a config
baggage config configs/scenarios/s4_two_flights_same_belt.yaml   # scenario merged onto baseline
baggage sample "tri(3, 4, 6)"                    # sample a distribution, compare with theory
baggage sample "norm(300, 90, min=60)" --n 50000 --show 5
pytest                                           # run the tests
```

### Config files

- `configs/baseline.yaml` is the reference case (s0). Every parameter has a
  comment giving its source (`[TYPICAL]` or `[ASSUMPTION]`).
- `configs/scenarios/s1…s8` only list what changes, and start with
  `extends: ../baseline.yaml`. Mappings are merged key by key; **lists
  (flights, carousels) replace the baseline list entirely**.
- Distributions are strings: `const(x)`, `unif(a,b)`, `exp(mean)`,
  `tri(min,mode,max)`, `norm(mean,sd)`, with optional truncation
  `min=` / `max=`.
- Unknown keys, impossible values and durations that could be negative are
  rejected at load time, with every problem listed:

  ```
  error: invalid config my.yaml (2 problem(s)):
    - passengers.walk_to_carousel: norm(90, 30): a duration cannot be negative (add a bound, e.g. 'norm(300, 90, min=60)')
    - ramp.agnets: Extra inputs are not permitted
  ```

## Status

| Phase | Content | State |
|---|---|---|
| 0 | Setup: package, CLI entry point, pytest | ✅ done |
| 1 | Config (pydantic + YAML + scenario merge), distributions, RNG streams | ✅ done |
| 2 | Core SimPy model + trace | ✅ done |
| 3 | KPIs and experiments | ⏳ next |
| 4 | Validation (Erlang C, Little's law) | — |
| 4b | Formal models (FSM, Petri, Markov) and RNG tests | — |
| 5–7 | Pygame visualization, split-screen, video | — |
| 8 | Streamlit dashboard | — |
| 9 | Report and final package | — |

**Phase 0 added:** `pyproject.toml` (core dependencies plus extras `viz`,
`dashboard`, `formal`, `dev`), the `src/baggage` package, the `baggage` CLI
(argparse). Commands for later phases are listed in `--help` and say which
phase adds them.

**Phase 1 added:**

- `src/baggage/distributions.py`: distribution string parser; inverse-transform
  sampling for `exp`, `tri` and the discrete distribution; truncation by
  rejection; `RandomStreams`, one PCG64 generator per named stream, seeded from
  `(seed, name)` only (needed for common random numbers).
- `src/baggage/config.py`: pydantic models for every section of PLAN.md §4.4,
  YAML loader, `extends` chains with deep merge, cross-checks (unique ids, each
  flight's carousel exists, `timer` dispatch needs `dispatch_after_s`), clear
  error messages.
- `configs/baseline.yaml` and the 7 scenario files.
- CLI: `baggage config <file>`, `baggage sample "<dist>"`.
- Tests: `tests/test_distributions.py` (parsing, moments, KS tests of the
  samplers, truncation, streams), `tests/test_config.py` (loading, all
  scenarios, merge rules, invalid configs), `tests/test_cli.py`.

**Phase 2 added** (conventions in PLAN.md §4.4.2 and §5):

- `src/baggage/carousel.py`: analytic belt, `position()` and `next_pass_time()`.
- `src/baggage/entities.py`: Flight, Passenger, Bag, Cart.
- `src/baggage/model.py`: SimPy processes (deplaning, passport, ramp agents,
  cart dispatcher, cart trips, belt loaders with blocking, bags on the belt,
  grabs). Random streams have fixed names (`model.Streams`). Per-passenger and
  per-bag values are drawn when the entity is created, for common random numbers.
- `src/baggage/trace.py`: event recorder, Parquet/JSON save and load. The
  metadata (config, layout, passengers, bags) is stored inside the file.
- `src/baggage/kpis.py`: per-passenger and per-bag tables, and KPIs: waits,
  first/last bag vs reference targets, utilizations, belt peak/average,
  belt-full blocking, crowd, passport queue. Also the terminal summary.
- Config: new `ramp.hold_order` option; `passengers.position_on_belt` also
  accepts a distribution in metres; `bags_per_pax` is replaced whole when
  merging a scenario.
- CLI: `baggage run` writes `outputs/<scenario>_seed<N>.parquet` and
  `outputs/<scenario>_seed<N>_kpis.json`, then prints a summary.
- Tests: `tests/test_carousel.py` (pass times over several laps, float
  rounding, a property check), `tests/test_model.py` (a fully deterministic
  config checked by hand; a passenger before / after the bag; missed grabs;
  belt-full blocking; timer and full-cart dispatch; priority first; passengers
  with no bags; conservation, event order, capacity and correct owner on every
  scenario; reproducibility; CRN; frozen stream names), `tests/test_trace.py`.
