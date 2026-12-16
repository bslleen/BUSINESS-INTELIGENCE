# baggage-sim

![Animated baseline: bags go from the aircraft through the wall to the belt, passengers wait around it](report/figures/demo_baseline.gif)

*Top: the airside, where bags leave the aircraft. Bottom: the baggage hall. People waiting
for a bag turn from yellow to red (20 min); green ones leave with their suitcase.*

Discrete-event simulation (SimPy) of an airport baggage claim, from the aircraft's
arrival to the passenger leaving with their bags. Project for the *Modélisation et
simulation* module, Université 8 Mai 1945 Guelma.

**Question:** which changes (staff, carts, priority handling, carousels, passport
booths) reduce the wait at baggage claim, and by how much?

**Report (French):** [PDF](report/rapport.pdf) · [Word](report/rapport.docx) · [Markdown](report/rapport.md)
&nbsp; **Videos:** [release v0.7-videos](https://github.com/bslleen/BUSINESS-INTELIGENCE/releases/tag/v0.7-videos)
&nbsp; **Design:** [PLAN.md](PLAN.md)

## Findings

Averages over 40 paired replications per scenario. Baseline wait at the carousel: 3.71 min.

1. **More ramp agents help, less and less:** 3 → 5 agents cut the wait by 0.44 min; from the 5th on, each adds under 15 s.
2. **Unloading priority bags first is a good trade:** priority passengers wait 3.56 min less, the others 0.11 min more.
3. **Bigger and more carts do not change the average wait:** the first bag comes 1.00 min later, the last 1.59 min earlier.
4. **Passport paradox:** 6 → 8 booths make the carousel wait 0.41 min longer, but the whole trip 1.82 min shorter.
5. **Open a second carousel when two flights land 6 min apart or less;** from 8 min on, one is enough.
6. **The bottleneck is unloading the aircraft,** not loading the belt: a third belt loader saves only 0.12 min.

## Install

Python 3.11 or newer, and Graphviz for the diagrams.

```bash
git clone https://github.com/bslleen/BUSINESS-INTELIGENCE.git baggage-sim
cd baggage-sim
brew install graphviz            # Linux: sudo apt install graphviz
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[all]"          # engine, animation, dashboard, report, tests
```

## Run

```bash
baggage all                                      # everything below: tables, figures, 3 videos, report (about 3 min)
baggage all --skip-videos                        # the same without the videos (about 1.5 min)
pytest                                           # the tests
streamlit run dashboard/streamlit_app.py         # dashboard, http://localhost:8501
baggage viz                                      # simulation window: choose a scenario, change the settings, watch
```

`baggage all` writes the tables to `outputs/`, the figures to `report/figures/`, the
videos to `outputs/videos/` and the report to `report/rapport.{md,pdf,docx}`. Seeds are
fixed, so the numbers are the same on every run. The report takes every result from the
generated files. To put your name on it, edit the `author` line of
`report/rapport.template.md`, then run `baggage report`.

One step at a time:

```bash
baggage run                                      # baseline, seed from the config -> outputs/
baggage run --config configs/scenarios/s6_fast_passport.yaml --seed 3
baggage compare                                  # baseline + all scenarios, 40 replications each
baggage sweep                                    # every sensitivity sweep (--preset flight_gap for one)
baggage sweep --param ramp.agents --values 2 4 8 # a custom sweep
baggage findings                                 # outputs/compare/findings.md: the 6 conclusions
baggage validate                                 # vérification + validation report
baggage formal                                   # state machines on every trace, Petri net, Markov chain
baggage rngtest                                  # PCG64 vs MINSTD vs RANDU, sampling checks
baggage stills                                   # screenshots and the GIF above (seed-1 runs of s0, s4, s5, s6 first)
baggage report                                   # the report, from the saved results
baggage viz --compare A.parquet B.parquet        # split screen, one shared clock
baggage video --trace T.parquet --out v.mp4      # MP4, 1080p, 80 s (or --compare A B)
baggage config configs/scenarios/s4_two_flights_same_belt.yaml   # validate + print a config
baggage sample "norm(300, 90, min=60)" --n 50000 # sample a distribution, compare with theory
baggage --help                                   # every command
```

### Config files

- `configs/baseline.yaml` is the reference case (s0). Every parameter has a
  comment giving its source (`[TYPICAL]` or `[ASSUMPTION]`).
- `configs/scenarios/s1…s9` only list what changes, and start with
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
| 3 | KPIs and experiments | ✅ done |
| 4 | Validation (Erlang C, Little's law) | ✅ done |
| 4b | Formal models (FSM, Petri, Markov) and RNG tests | ✅ done |
| 5 | Pygame visualization v1 (layout, motion, controls) | ✅ done |
| 6 | Visualization polish (charts, click, heatmap, flight highlight) | ✅ done |
| 7 | Split-screen and video export | ✅ done |
| 8 | Streamlit dashboard | ✅ done |
| 9 | Report and final package | ✅ done |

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

**Phase 3 added** (definitions in PLAN.md §4.4.2, §4.5 and §7):

- `src/baggage/experiment.py`: replications (replication r uses seed
  `config.seed + r` in every scenario: common random numbers), Student-t 95 %
  CIs, the "is R enough?" check (relative half-width ≤ 5 %, R needed),
  paired differences vs baseline with a better / worse / n.s. verdict,
  one-at-a-time sweeps with presets (`agents`, `cart_capacity`, `booths`,
  `belt_speed`, `flight_gap`). Optional parallel runs (`--jobs`); the results
  do not depend on it.
- `src/baggage/comparison.py`: the tables, CSV files and figures behind
  `baggage compare` and `baggage sweep`.
- `src/baggage/figures.py`: report figures (labels follow `lang`, default
  French): `compare_means_ci`, `compare_paired_diff`, `compare_wait_boxplots`,
  `priority_split`, `sweep_<preset>`, all in `report/figures/`.
- KPI changes: belt-full blocking is now real time (the sum over loaders is
  kept as `loader_blocked_min`); utilization of every resource uses one
  common window (first on-blocks → last exit), with busy time and the
  utilization over each resource's own active period alongside; "> 5 min"
  replaces "> 20 min"; every passenger KPI is also split into priority and
  non-priority passengers.
- Model: each bag has its own grab sequence (`substream("belt.grab", k)`), so
  bag k's luck is the same in every scenario.
- Scenarios: in s4 and s5 the second flight lands 3 min after the first (was 10).
- Outputs: `outputs/compare/` (`replications.csv`, `summary.csv`,
  `paired_vs_baseline.csv`, `comparison.md`) and `outputs/sweeps/sweep_*.csv`.
- Tests: `tests/test_experiment.py` (t-interval checked by hand, R needed,
  verdicts, pairing by seed, parameter paths, reproducibility with and without
  parallel runs, zero difference under CRN, CLI). New model tests: blocking
  with 2 loaders checked by hand (60 s real time vs 85 s summed), utilization
  by hand, > 5 / > 10 min thresholds, priority split, per-bag grab luck
  identical across all 8 scenarios.

**After Phase 3** (results presentation):

- Default replications raised to **40** (`baggage compare`, `baggage sweep`).
- Each scenario file has `kind: policy | stress`. Tables and figures are
  split: policy scenarios vs baseline with ✓/✗ verdicts, stress scenarios vs
  baseline without verdicts, plus **s5 vs s4** (same demand, one vs two
  carousels) with verdicts. Figures: `compare_means_policy`,
  `compare_means_stress`, `compare_paired_policy` (incl. s5 vs s4),
  `compare_paired_stress`.
- `baggage findings` (`src/baggage/findings.py`) writes
  `outputs/compare/findings.md` from the saved replications: agents,
  priority trade-off, carts, passport paradox, second-carousel rule.
  A significant change under 15 s is flagged as negligible.
- Sweeps also save every replication (`outputs/sweeps/sweep_<preset>_replications.csv`).

**Phase 4 added** (method in PLAN.md §8):

- `src/baggage/theory.py`: M/M/c formulas (Erlang B by stable recursion,
  Erlang C, ρ, P0, Lq, Wq, W, L) and the stationary distribution π_k.
- `src/baggage/validation.py`: the passport-only M/M/c sub-model (same SimPy
  resource and samplers as the main model; R independent replications,
  warm-up deletion), Little's-law check on the main model's traces, face
  validity of first/last bag.
- CLI: `baggage validate` → `outputs/validation/` (`validation.md`, CSVs) and
  `report/figures/validation_mmc.png`, `validation_little.png`.
- Result: Erlang C is inside the simulation's 95 % CI in 15/15 checks
  (ρ = 0.5, 0.7, 0.9 × Wq, W, Lq, L, P(wait)); Little's law holds to
  ~5e-16 relative error in every replication; baseline first/last bag are
  within the reference targets in 100 % of replications.
- KPI code: time averages are no longer rounded internally (only in the KPI
  JSON), which the exact Little's-law check needs.
- Tests: `tests/test_validation.py` (Erlang B/C by hand, a textbook M/M/3
  example, M/M/1 closed forms, π_k consistency, unstable queues, sub-model
  vs theory, exact Little's law on traces, CLI).

**After Phase 4** (method and report changes):

- The 15 s threshold is now a stated part of the method: a finding must be
  statistically significant (CI on one side of 0) **and** practically
  significant (≥ 15 s for a waiting time, the smallest change a passenger
  would notice). PLAN.md §7 and `findings.md` say so.
- Flight-gap sweep: gaps 0, 3, 5, 6, 7, 8, 9, 10, 15 min. Conclusion #5 is
  CI-aware: clearly worth a second carousel up to 6 min, borderline at 7 min,
  not noticeable from 8 min.
- `validation.md` has two parts: **Vérification** (deterministic case by hand,
  conservation / ordering / capacity / state machines on 9 scenarios × 40
  runs, Little's law explained as a consistency check) and **Validation**
  (Erlang C, face validity). The deterministic case lives in
  `src/baggage/verification.py` and is shared with the tests.

**Phase 4b added** (PLAN.md §4.7–4.9, §8):

- `formal/fsm.py`: passenger, bag, cart, flight and loader state machines
  with guards; every row of every trace is replayed (928 554 events of 360
  runs: 0 rejected). Machines adjusted so one trace event = one transition
  (`ALL_BAGS`, `ON_GROUND`; recorded in PLAN.md §4.7).
- `formal/petri.py`: Petri net engine (firing rule, reachability graph,
  bounds, dead markings, quasi-liveness / liveness, reversibility,
  P-invariants) and the baggage-claim net (1 passenger, 2 bags, belt
  capacity 1): 46 markings; bounded, belt within capacity, only the final
  marking is dead, quasi-live but not live and not reversible (terminating
  process), 4 invariants hold.
- `formal/markov.py`: M/M/c birth-death generator Q, πQ = 0 solved
  numerically (matches the closed form within 5e-14), time-in-state of the
  simulation (closed form inside the 95 % CI for 26/26 states).
- `formal/diagrams.py`: Graphviz `.dot`, `.png`, `.svg` for the five state
  machines, the Petri net, its reachability graph and the Markov chain.
- `rngtests.py`: PCG64, MINSTD and RANDU; chi-square, KS, runs, Ljung-Box,
  serial pairs and triples, judged by a second-level test over 30 samples.
  Only RANDU fails, and only on triples (its 15 planes). Sampling checks of
  the project's own samplers (inverse transform, rejection) by KS.
- CLI: `baggage formal` → `outputs/formal/formal.md`; `baggage rngtest` →
  `outputs/rngtest/rngtest.md`; figures in `report/figures/`.
- Tests: `tests/test_formal.py`, `tests/test_rngtests.py` (including
  Park & Miller's published check value, a corrupted trace being rejected,
  hand-checked time-in-state and Petri firing).

**Phase 5 added** (PLAN.md §6, notes in §6.3b):

- `viz/` package: `layout.py` (zones, stands, snake queue, booths, carousels
  as arc-length-exact stadiums, cart roads), `interpolate.py` (every
  position as a function of t from the trace; bags on the belt at the exact
  analytic position), `render.py` (dark theme, anti-aliased shapes, moving
  belt texture, aircraft, carts with their load, passengers coloured by
  state with the 0–20 min wait gradient), `hud.py` (clock, speed, counters,
  first/last bag vs targets, legend, controls; debug overlay with the real
  FPS on G), `labels.py` (French by default, English with `lang: en`),
  `app.py` (loop and controls).
- Controls: Space pause, Left/Right ±30 s, Up/Down speed (1–120×),
  G debug overlay, S screenshot, R restart.
- Performance on the s4 trace (two flights, 340 passengers): about 2 ms per
  frame (~700 FPS possible headless); the real loop holds 60 FPS.
- Screenshots: `report/figures/viz_bags_arriving.png` (T+10:30),
  `viz_peak_crowd.png` (T+14:10, 36 passengers at the belt), `viz_end.png`.
- Tests: `tests/test_viz.py` (engine never loads pygame, stadium geometry,
  bag drawn at its owner's belt position at pick time, counts match the
  trace, queue order, frames depend only on t, labels, headless screenshot
  and benchmark > 60 FPS).

**Scenario s9** (`s9_three_loaders.yaml`, policy): belt loaders 2 → 3. Paired
vs s0 (40 replications): first bag −0.001 min [−0.002, −0.000] and carousel
wait −0.118 min [−0.141, −0.095]. Both are statistically significant but
below the 15 s practical threshold. The last bag comes 0.33 min (20 s)
earlier; loader utilization drops from 60 % to 41 %.

**Phase 6 added** (PLAN.md §6.2–6.5, notes in §6.3c):

- HUD rewritten: 3 mini-charts over 30 simulated minutes (passengers at the
  belt, bags on the belt, passport queue), counters in two columns, the
  0–20 min wait colour scale in the legend, controls in two columns.
- Click a passenger: white ring, link lines to their bags, timeline tooltip
  placed clear of the belts. Keys 1–4: highlight one flight. H: crowd
  heatmap. Belt dashes scroll at the belt's real speed. Flight livery stripe
  and nose light; gold outline on priority bags.
- Headless options `--select P0024`, `--flight N`, `--heatmap`.
- Performance on s4 with everything on: 2.5 ms per frame; the loop holds 60 FPS.
- Screenshots: `report/figures/viz_polish_baseline_peak.png`,
  `viz_polish_s4.png`, `viz_polish_clicked.png`.
- Tests: chart series equal the frame counts, timeline of P0024, bag
  owners, click selection, flight keys, tooltip never covers a belt,
  every feature drawn together.

**Conclusion 6 in `findings.md`**: the bottleneck is aircraft unloading, not
belt loading (s1 vs s9), with the utilization of agents and loaders.

**Phase 7 added** (PLAN.md §6.6–6.7, notes in §6.7b):

- `viz/projector.py`: 1920 × 1080 views (one scenario, or two on one shared
  clock with the live B − A difference in the middle). No text under 24 px:
  a smaller size raises an error.
- `viz/cards.py`: French title card and end card. The end-card numbers are
  checked against `findings.md`; a mismatch stops the export.
- `viz/video.py`: headless MP4 export. `viz/app.py`: `--compare` window.
- Tests: `tests/test_video.py`.

Each comparison video shows the run whose difference in carousel wait is
closest to the 40-run mean (`baggage representative`): run 24 for s4 vs s5,
run 22 for s0 vs s6.

`baggage all` makes the three videos again, in `outputs/videos/`.

**Redesign of the animation** (PLAN.md §6.8; it replaces the layout and look described
under Phases 5 and 6):

- A map seen from above: airside, wall, baggage hall, with numbered steps ① to ⑥,
  arrows for both routes, recognizable icons (`viz/sprites.py`) and bags that go
  through the wall onto the belt. Engine, traces and belt positions are unchanged.
- A label over the person who has waited longest, captions at the key moments, an
  introduction during the first 5 s.
- Everything works with the mouse: a bar (play, timeline, speed) and a **Réglages** panel
  with the ten scenarios and every setting (passengers, booths, agents, carts, belt…).
  Each change runs the simulation again and shows the results against the baseline;
  **Comparer** plays both side by side (PLAN.md §6.9).
- Keys: Tab settings, V compare, Space pause, Left/Right ±30 s, Up/Down speed, click a passenger, 1–4 one
  flight, C curves, H crowd density, I help, S screenshot, G debug, R restart.
  Curves and density are hidden by default (`--charts`, `--heatmap` to start with them).

**Phase 8 added** (PLAN.md §9, notes in §9b): `streamlit run dashboard/streamlit_app.py`

- **Single run:** parameters in the sidebar, KPI cards (compared with the
  baseline, same seed), histogram, timeline, per-flight table, button to open
  the animation of this run.
- **Comparison:** scenarios and R to choose; means with CI, box plots, paired
  differences with the 15 s rule, table of every KPI.
- **Sensitivity:** one parameter over a range, with its CI band.
- **Validation:** Erlang C, Little's law, Markov steady state, random number
  tests with the RANDU planes in 3D. Run `baggage validate`, `formal` and
  `rngtest` first, or use the button on the page.
- **Formal models:** Petri net player (fire, undo, random, to the end), the five
  state machines, the Markov chain.
- **Bag Gantt:** one row per bag, one colour per stage.
- Every chart has its data table and CSV / PNG / SVG exports. PNG and SVG need
  Google Chrome (charts) and Graphviz (diagrams).
- Tests: `tests/test_dashboard.py` opens every page and tab, in French and
  English, and runs every scenario.

**Phase 9 added** (PLAN.md §10, notes in §10b):

- `report/rapport.template.md`: the French report. Results are references such as
  `{{diff 1 | Last bag}}`, filled by `src/baggage/report.py` from the generated files.
  The build stops if a reference is missing or if a conclusion changes sides.
- `baggage report`: Markdown → PDF (pandoc + Typst, no LaTeX) and Word
  (`report_docx.py`). Both tools are installed by pip.
- `baggage all` (`pipeline.py`) and `baggage stills` (`viz/stills.py`).
- Every figure and screenshot of the report is now in French, with decimal commas.
- Tests: `tests/test_report.py`.
