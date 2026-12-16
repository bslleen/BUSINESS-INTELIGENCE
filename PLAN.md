# PLAN.md: Airport Baggage Claim, Modeling & Simulation Project

## How to use this file with Claude Code

- Create an empty folder, put this file in it as PLAN.md, then open Claude Code there.
- Start with: "Read PLAN.md. Implement Phase 0 and Phase 1 only, then stop and show me how to run it."
- Do one phase at a time: "Implement Phase N from PLAN.md." Check the acceptance criteria before you continue.
- If Claude Code wants to change a design decision, have it update this file first.

## 1. Goal

Model the full chain from aircraft on-blocks to passenger leaving with their bags. Use discrete-event simulation to find out why passengers wait at the carousel and which changes reduce that wait.

**Research question:** Which operational changes (staff, carts, priority handling, carousel allocation, passport capacity) reduce average and worst-case passenger waiting time at baggage claim, and by how much?

**Deliverables:**

- A SimPy simulation engine with configurable parameters (YAML)
- A high-quality animated visualization (2D top-down airport) that replays the simulation
- An analysis dashboard (Streamlit) to run scenarios, replications and charts
- Validation against queueing theory (M/M/c / Erlang C, Little's law)
- Formal models from the course (Chapter I tools): finite state machines, a Petri net, a Markov chain and a queueing model of the system, each with a diagram and a small executable version
- Random number generator tests (course Chapter III): chi-square, Kolmogorov–Smirnov, runs and autocorrelation
- Exported figures, an MP4 demo video, and a report skeleton that follows the course's modeling method

### Course alignment

This project is for the *Modélisation et simulation* module (Pr. M. N. Kouahla, Université 8 Mai 1945 Guelma, 4th year engineering, AI track). The project must visibly use the course's vocabulary and structure:

| Course item | Where it appears in this project |
|---|---|
| Ch. I: Definitions (système, modèle, simulation) | Report §1, with the baggage hall as the système |
| Ch. I: Classification (static/dynamic, deterministic/stochastic, discrete/continuous/hybrid) | §4.6 and report §2 |
| Ch. I: Modeling method (6 iterative steps) | Report outline follows the 6 steps exactly (§10) |
| Ch. I: Modeling tools: automates finis, chaînes de Markov, réseaux de Petri, files d'attente | §4.7 to §4.10, `src/baggage/formal/` |
| Ch. I: Bank queue example (p. 19) | Passport control is modeled the same way, as M/M/c |
| Ch. II: Performance evaluation (math methods vs simulation) | Compare Erlang C results with simulation results (§8) |
| Ch. III: Discrete-event simulation, sampling, PRNG, PRNG tests, analysis and validation | Engine, `distributions.py`, `rngtests.py`, §7 and §8 |
| Ch. IV: Graphics and simulation | Pygame animation (§6) |
| Ch. V: Simulation language | SimPy (Python), with a comparison table to Arena/AnyLogic in the report |

## 2. Tech stack

| Purpose | Choice |
|---|---|
| Language | Python 3.11+ |
| Simulation engine | simpy |
| Randomness | `numpy.random.Generator`, one stream per process (common random numbers) |
| Data | pandas |
| Stats | scipy.stats (t-intervals, paired tests) |
| Animation | pygame-ce (replays a recorded event trace) |
| Video export | imageio[ffmpeg] |
| Dashboard | streamlit + plotly |
| Static figures | matplotlib |
| Config | pyyaml + pydantic (validated configs) |
| Tests | pytest |

**Key architecture decision:** the simulation and the visualization are decoupled. The engine writes an event trace (JSON/Parquet). The visualizer replays it with smooth interpolation, so the animation never slows down the model and can be paused, sped up or rewound.

```
config.yaml ──► SimPy engine ──► trace.parquet + kpis.json
                                   │
                ┌──────────────────┼──────────────────┐
                ▼                  ▼                  ▼
        Pygame animation    Streamlit dashboard    Report figures
```

## 3. Repository structure

```
baggage-sim/
├── PLAN.md
├── README.md
├── pyproject.toml
├── configs/
│   ├── baseline.yaml
│   └── scenarios/
│       ├── s1_more_agents.yaml
│       ├── s2_bigger_carts.yaml
│       ├── s3_priority_first.yaml
│       ├── s4_two_flights_same_belt.yaml
│       ├── s5_two_flights_two_belts.yaml
│       ├── s6_fast_passport.yaml
│       ├── s7_slow_passport.yaml
│       └── s8_congested_passport.yaml
├── src/baggage/
│   ├── __init__.py
│   ├── config.py          # pydantic models + YAML loader + scenario merge (override baseline)
│   ├── distributions.py   # parse "tri(3,4,6)", "exp(75)", "norm(5,1.5)", "const(2)"
│   ├── entities.py        # Flight, Passenger, Bag, Cart dataclasses
│   ├── carousel.py        # analytic conveyor-loop model
│   ├── model.py           # SimPy processes (ramp, carts, belt, passport, passengers)
│   ├── trace.py           # event recorder → DataFrame → parquet/json
│   ├── kpis.py            # compute KPIs from a trace
│   ├── experiment.py      # replications, CRN, confidence intervals, scenario comparison
│   ├── theory.py          # Erlang C, M/M/c formulas for validation
│   ├── rngtests.py        # chi-square, KS, runs, autocorrelation tests on the generators
│   ├── formal/
│   │   ├── fsm.py         # passenger & bag finite state machines (states, events, transition table)
│   │   ├── petri.py       # small Petri net engine + the baggage-claim net
│   │   ├── markov.py      # birth–death CTMC for passport control, steady-state solver
│   │   └── diagrams.py    # export FSM / Petri / Markov diagrams (Graphviz .dot → PNG/SVG)
│   └── cli.py             # `baggage run|compare|viz|video|formal|rngtest`
├── viz/
│   ├── app.py             # pygame entry point
│   ├── layout.py          # coordinates of apron, roads, booths, carousels
│   ├── interpolate.py     # entity position at time t, from the trace
│   ├── sprites.py         # icons: aircraft, tractor, suitcase, person
│   ├── render.py          # drawing: the map, then everything that moves
│   ├── settings.py        # scenario and settings of the window, new runs
│   ├── controls.py        # mouse controls: bar, settings panel, results
│   ├── hud.py             # clock, counters, captions, introduction, curves
│   └── assets/            # fonts (e.g. Inter), optional icons
├── dashboard/
│   ├── streamlit_app.py   # entry point and navigation
│   ├── ui.py              # language, number format, exports
│   ├── charts.py          # Plotly charts
│   └── views/             # one file per page
├── tests/
├── outputs/               # traces, figures, videos (gitignored)
└── report/
    ├── report_outline.md
    └── figures/
```

CLI commands to provide:

```
baggage run --config configs/baseline.yaml --seed 1           # one run → trace + KPIs
baggage compare --scenarios configs/scenarios/*.yaml --reps 30
baggage viz --trace outputs/baseline_seed1.parquet            # animated replay
baggage viz --compare A.parquet B.parquet                     # split-screen
baggage video --trace ... --out outputs/demo.mp4 --speed 30
baggage formal --out report/figures/                          # FSM, Petri net, Markov diagrams + checks
baggage rngtest --n 100000                                    # PRNG test report
streamlit run dashboard/streamlit_app.py
```

Extra dependency: graphviz (Python package + system binary) for the formal-model diagrams.

## 4. Conceptual model

### 4.1 Process flow

```
BAG SIDE
Aircraft on-blocks → door/hold opening delay → agents unload bags into carts
  → cart full (or hold empty) → tractor drives cart to baggage hall
  → loaders put bags on carousel (blocked if belt full) → bag circulates
  → owner picks it up (or misses it → goes around again)

PASSENGER SIDE
Aircraft on-blocks → deplaning (rate-limited, 1 door) → walk to passport control
  → queue + service at c booths → walk to assigned carousel
  → wait at a random spot along the belt → pick up all own bags → exit
  (passengers with 0 bags skip the carousel)
```

### 4.2 Entities and attributes

- **Flight:** id, aircraft type, on-blocks time, n_pax, assigned carousel, color
- **Passenger:** id, flight, n_bags, priority flag, timestamps for every state change, belt position
- **Bag:** id, owner, flight, priority flag, timestamps (unloaded, on cart, cart departs, arrives in hall, on belt, picked)
- **Cart:** id, capacity, bags, trips
- **Resources:** ramp agents (`simpy.Resource`), tractors/carts, belt loaders, passport booths, belt capacity (`simpy.Container` or counter)

### 4.3 Carousel model (important, keep it analytic)

The carousel is a closed loop of length L (m) moving at speed v (m/s), with a loading point at position 0 and a max number of bags `belt_capacity`.

- A bag loaded at time t0 is at position x(t) = ((t - t0) * v) mod L.
- A passenger stands at position p (uniform on the loop, or cluster near the entrance: configurable).
- The next time the bag passes p after time t is computed exactly. When it passes and the owner is there, the owner picks it up with probability `p_grab` (default 0.85). Otherwise it goes round again.
- When the owner arrives after the bag is already on the belt, schedule an event at the next pass.
- If the belt is full, loaders wait (blocking). This should appear in the KPIs.

Because positions are analytic, the visualizer can draw every bag on the belt exactly, with no need to log each step.

### 4.4 Default parameters (baseline.yaml)

All values are configurable. Put the source or assumption next to each one in the YAML comments, and use them in the report's data section.

```yaml
seed: 1
sim:
  horizon_min: 180
  time_unit: seconds
flights:
  - id: AH1001
    aircraft: A320
    on_blocks_min: 0
    n_pax: 160
    carousel: 1
passengers:
  bags_per_pax: {0: 0.25, 1: 0.55, 2: 0.20}   # discrete distribution
  priority_share: 0.10
  deplane_rate_per_min: 18
  walk_to_passport: "norm(300, 90)"           # s, truncated at 60
  walk_to_carousel: "tri(60, 90, 150)"        # s
  grab_probability: 0.85
  position_on_belt: uniform                    # or 'near_entrance'
passport:
  booths: 6                                   # rebalanced after Phase 2 (was 4, now s8)
  service: "exp(45)"                          # s, mean (was exp(75), now s8)
ramp:
  door_open_delay: "tri(120, 180, 300)"       # s after on-blocks
  agents: 3
  unload_per_bag: "tri(5, 8, 14)"             # s per bag per agent
  priority_first: false
carts:
  count: 3
  capacity: 40
  travel_to_hall: "tri(180, 240, 360)"        # s
  return_trip: "tri(150, 200, 300)"
  dispatch_rule: full_or_hold_empty           # or 'timer' with dispatch_after_s
belt_loading:
  loaders: 2
  load_per_bag: "tri(3, 4, 6)"                # s
carousels:
  - id: 1
    length_m: 70
    speed_mps: 0.45
    capacity_bags: 120
```

#### 4.4.1 Config conventions (decided in Phase 1)

- **Distribution strings.** Supported forms: `const(x)`, `unif(a, b)`, `exp(mean)`, `tri(min, mode, max)`, `norm(mean, sd)`. Any of them can take optional keyword bounds `min=` / `max=` for truncation, e.g. `"norm(300, 90, min=60)"`. Truncation is done by rejection sampling (resample until the value is inside the bounds), which gives an exact truncated distribution. `exp` and `tri` are sampled by the inverse-transform method (course Ch. III, échantillonnage).
- **Scenario inheritance.** A scenario file starts with `extends: ../baseline.yaml` (path relative to the scenario file), plus `name` and `description`. The loader deep-merges the scenario on top of its parent: mappings are merged key by key, while **lists replace the parent list entirely** (so a scenario that changes `flights` or `carousels` must list all of them). A discrete distribution such as `bags_per_pax` (a mapping with integer keys) is also replaced whole.
- **Strict keys.** Unknown keys are rejected (a typo such as `agnets: 5` is an error, not silently ignored).
- **Extra top-level fields:** `name`, `description`, `lang` (`fr` | `en`, default `fr`) and `targets` (reference first-bag / last-bag times, §4.5).
- **RNG streams.** `RandomStreams(seed)` gives one independent `numpy.random.Generator` per named stream (`"deplane"`, `"passport_service"`, …). Each stream's seed is derived from `(seed, name)` only, so adding a new stream never shifts the numbers of the others (needed for common random numbers, §7).

#### 4.4.2 Model conventions (decided in Phase 2)

- **Fixed stream names.** The names are constants in `model.Streams` (`pax.n_bags`, `passport.service`, `belt.grab`, …) and must never be renamed: a new name gives different numbers. Later phases add new names; they do not reuse old ones.
- **Pre-drawn attributes (better CRN).** Every per-passenger value (bags, priority, walk times, passport service time, belt position) and every per-bag value (unload time, belt-loading time) is drawn when the entity is created, in id order, one stream per attribute. So passenger k gets the same values in every scenario, whatever order the events happen in. Only door-opening (per flight) and cart trip times are drawn while the simulation runs.
- **Per-bag grab luck (Phase 3).** Bag k (k = 1, 2, …) has its own grab sequence, `streams.substream("belt.grab", k)`, which depends only on (seed, "belt.grab", k). So the number of misses before bag k is picked is the same in every scenario, whatever the order of the passes. The name `belt.grab` is unchanged.
- **Deplaning:** one door. Passenger number k (k = 0, 1, …) leaves the aircraft at on_blocks + (k+1)·60/`deplane_rate_per_min`. Priority passengers leave first.
- **Ramp, per flight:** each flight has its own team of `ramp.agents` and its own `carts.count` carts, because each aircraft is on its own stand. Agents put unloaded bags next to the aircraft. One dispatcher fills the cart that is at the stand and sends it when the dispatch rule says so. If no cart is at the stand, bags wait on the ground. A cart is emptied into the hall as soon as it arrives, then returns empty.
- **Shared resources:** passport booths are shared by all flights. Each carousel has its own `belt_loading.loaders`.
- **Belt loading:** a loader takes the next bag in the hall (first in, first out) and handles it (`load_per_bag`). If the belt is full, the loader then waits for a free place (blocking). The bag goes on the belt at the loading point, x = 0.
- **New config options:** `ramp.hold_order: random | passenger` (`passenger` is for deterministic tests) and `passengers.position_on_belt` accepts `uniform`, `near_entrance` (= `tri(0, 0, L/2)`, crowd near the start of the belt) or a distribution in metres (e.g. `const(30)`).
- **Termination:** the run stops when the last passenger exits. `sim.horizon_min` is only a safety stop, and the trace metadata then says `completed: false`.

### 4.5 KPIs

Per passenger:

- **Wait at carousel** = time of last bag picked − arrival at carousel (main KPI)
- **Total time** = exit − on-blocks
- Bag-wait vs passport-wait share (which bottleneck dominates)

Per flight:

- First-bag time and last-bag time (from on-blocks). Compare with typical service targets: first bag ≈ 15 min, last bag ≈ 25–30 min for a narrow-body. Keep these targets in the config and call them "reference targets", not official standards.
- % of passengers waiting > 5 min / > 10 min (changed in Phase 3: > 20 min was almost always 0)

System:

- Utilization of agents, carts, loaders and booths
- Peak and average bags on the belt; belt-full blocking time
- Peak crowd around each carousel (passengers waiting at once)
- Passport queue: average length, average wait
- Every passenger KPI also split into priority / non-priority passengers

**Definitions fixed in Phase 3** (see `kpis.py`):

- **Belt-full blocking** = real time during which the belt is full and at least one loader is waiting (the union of the loaders' blocked intervals). The sum over loaders is kept as a separate value, `loader_blocked_min`.
- **Utilization** = busy time / (servers × common window). The common window is the same for every resource: first on-blocks → last passenger exit. **Active utilization** = busy time / each resource's own active period: agents from door open to hold empty; carts from first departure to last return (or end of run); loaders from first bag in the hall to last bag on the belt; booths from first passenger in the queue to last end of service. Busy time (server-minutes) is reported too. Busy means: agents unloading, carts away from the stand, loaders handling a bag (not while blocked), booths serving.

### 4.6 Classification of the system (course Ch. I)

| Criterion | Class | Justification |
|---|---|---|
| Time | Dynamic | The state (queues, bags on belt, people waiting) changes over time |
| Uncertainty | Stochastic | Number of bags, service times, walking times and unloading times are random |
| State space | Discrete (event-driven), with a hybrid element | State changes happen at precise instants (bag on belt, pickup, end of service). The carousel moves continuously, but we treat it analytically, so the simulation stays discrete-event. |
| Boundaries | From aircraft on-blocks to passenger exit | Check-in, departure flows and transfers are outside the system |

Inputs: flight schedule, number of passengers, bags per passenger, resources (agents, carts, loaders, booths, carousels), time distributions. State variables: passport queue length, bags in hold / on carts / on belt, passengers waiting, busy resources. Outputs: the KPIs in §4.5.

### 4.7 Finite state machines (automates finis)

**Passenger FSM**

```
ON_BOARD --deplane--> WALKING_TO_PASSPORT --arrive--> IN_QUEUE --start--> AT_BOOTH
AT_BOOTH --end_service--> WALKING_TO_CAROUSEL --arrive--> WAITING_BAGS
WALKING_TO_CAROUSEL --[n_bags = 0]--> EXITED
WAITING_BAGS --pick [remaining > 1]--> WAITING_BAGS
WAITING_BAGS --pick [remaining = 1]--> EXITED
```

**Bag FSM**

```
IN_HOLD --unload--> ON_CART --dispatch--> IN_TRANSIT --arrive--> IN_HALL
IN_HALL --load--> ON_BELT --pass [owner absent or missed]--> ON_BELT
ON_BELT --pass [owner present, grab]--> PICKED
```

**As implemented (Phase 4b).** Two changes so that every trace event is exactly one FSM input:

- Passenger: the last pick does not end the passenger; it leads to `ALL_BAGS`, and the trace's `exit` event leads to `EXITED` (one passenger event = one transition). Events: `deplaned`, `arrive_passport_queue`, `start_passport`, `end_passport`, `arrive_carousel` [n_bags > 0], `exit` [n_bags = 0] from `WALKING_TO_CAROUSEL`, `pick` (a bag `picked` row whose ref is the passenger).
- Bag: the model puts an unloaded bag next to the aircraft before a cart takes it (Phase 2), so there is a state `ON_GROUND` between `IN_HOLD` and `ON_CART`. Passes while the owner is absent are not events (the belt is analytic): only `missed` [owner present, no grab] and `picked` [owner present, grab] appear.

```
Passenger: ON_BOARD -deplaned-> WALKING_TO_PASSPORT -arrive_passport_queue-> IN_QUEUE -start_passport-> AT_BOOTH
           -end_passport-> WALKING_TO_CAROUSEL -arrive_carousel [n_bags>0]-> WAITING_BAGS
           WALKING_TO_CAROUSEL -exit [n_bags=0]-> EXITED
           WAITING_BAGS -pick [remaining>1]-> WAITING_BAGS ;  WAITING_BAGS -pick [remaining=1]-> ALL_BAGS -exit-> EXITED
Bag:       IN_HOLD -unloaded-> ON_GROUND -on_cart-> ON_CART -cart_depart-> IN_TRANSIT -arrive_hall-> IN_HALL
           -on_belt-> ON_BELT -missed-> ON_BELT ;  ON_BELT -picked-> PICKED
```

Three more machines cover the remaining trace rows, so that **every row of every trace** is checked: cart (`AT_STAND → TO_HALL → AT_HALL → EMPTY → TO_APRON → AT_STAND`), flight (`APPROACHING → ON_STAND → UNLOADING → HOLD_EMPTY`) and belt loader (`WORKING ⇄ BLOCKED`).

Implementation:

- `fsm.py` defines states, events and a transition table for each.
- Cross-check: replay every trace through the FSMs. Any illegal transition fails the test. This is a strong verification argument for the report.
- Export both as Graphviz diagrams.

### 4.8 Petri net (réseaux de Petri)

Model the core synchronization: a bag can only be picked when the bag is on the belt AND its owner is waiting.

Places: P_hold, P_cart, P_hall, P_belt, P_pax_passport, P_pax_waiting, P_picked, P_exit, plus resource places R_agents, R_carts, R_loaders, R_booths, R_belt_free (belt capacity). Transitions: unload, dispatch, arrive_hall, load_belt, passport_service, walk_to_belt, pick (inputs: P_belt + P_pax_waiting), exit.

Implementation:

- `petri.py`: a small Petri net engine (marking, enabled transitions, firing, reachability graph for a tiny instance).
- A coloured/simplified version for the report: use 1 passenger with 2 bags and 1 agent, so the reachability graph stays small enough to draw.
- Check and report the course's properties on the small instance: bornitude (boundedness) (belt never above capacity), vivacité (liveness) / no deadlock until the final marking, and réversibilité (the net does not return to the initial marking, which is expected for a terminating process; explain why in the report).
- Optional: a stochastic Petri net version fired with exponential delays, to show the link with Markov chains.

### 4.9 Markov chain (chaîne de Markov)

Passport control with Poisson arrivals (rate λ) and c booths with exponential service (rate μ) is a birth–death continuous-time Markov chain (M/M/c):

- States k = 0, 1, 2, … (number of passengers in passport control)
- Births λ, deaths min(k, c)·μ
- `markov.py` builds the truncated generator matrix Q, solves πQ = 0, and compares π with the closed-form M/M/c solution and with the simulation's time-in-state histogram.
- Diagram of the state graph (first ~8 states) for the report.

### 4.10 Queueing model (files d'attente)

- Passport control: M/M/c (Kendall notation), as in the course's bank example. Compute ρ, P(wait) (Erlang C), Wq, W, Lq, L analytically.
- Carousel: explain why it is not a standard queue (service depends on the bag arriving, a fork–join synchronization), which is why simulation is needed. This is the key argument for "why simulate instead of using math" (course Ch. II).

## 5. Event trace format

One row per event (store as Parquet, with a JSON export for small runs):

| column | type | example |
|---|---|---|
| t | float (s) | 742.3 |
| entity | str | bag / pax / cart / flight |
| id | str | B0123 |
| event | str | see list below |
| flight | str | AH1001 |
| ref | str | owner pax id, cart id, booth id, carousel id |
| x | float | belt position, or other numeric detail |

Events:

- flight: `on_blocks`, `door_open`, `hold_empty`
- bag: `unloaded`, `on_cart`, `cart_depart`, `arrive_hall`, `on_belt`, `missed`, `picked`
- cart: `depart_to_hall`, `arrive_hall`, `unloaded`, `depart_to_apron`, `arrive_apron`
- pax: `deplaned`, `arrive_passport_queue`, `start_passport`, `end_passport`, `arrive_carousel`, `exit`
- loader: `block_start`, `block_end` (belt full, the loader is waiting; added in Phase 2)

`ref` and `x` by event (fixed in Phase 2):

| event | ref | x |
|---|---|---|
| bag `unloaded` | agent id | unload duration (s) |
| bag `on_cart`, `cart_depart` | cart id | |
| bag `arrive_hall`, `on_belt` | carousel id | `on_belt`: loading duration (s); the bag is at position 0 |
| bag `missed`, `picked` | owner pax id | owner's belt position (m) |
| pax `start_passport`, `end_passport` | booth id | |
| pax `arrive_carousel` | carousel id | belt position (m) |
| cart `*` | carousel id | `depart_to_hall`: number of bags |
| loader `block_*` | carousel id | |

A trace header (metadata JSON) stores the config, the seed, and layout hints (carousel lengths and speeds), so the visualizer needs nothing else. It also lists every passenger (flight, n_bags, priority, belt position) and every bag (owner, flight, priority). In Parquet it is stored in the file's schema metadata, so one file is enough.

## 6. Visualization spec (the "wow" part)

**The drawing was redesigned after Phase 9: §6.8 replaces the layout (§6.1), style (§6.2) and HUD (§6.4).** The motion rules of §6.3 still hold.

### 6.1 Window and layout (1600×900, scalable)

Top-down, left to right, following the flow:

```
┌───────────────┬─────────────────────┬─────────────────────────────┬──────────┐
│ APRON         │ SERVICE ROAD        │ TERMINAL                    │ HUD      │
│ aircraft      │ carts drive along   │ passport booths + queue     │ clock    │
│ silhouette,   │ a curved path       │ (snake queue)               │ speed    │
│ open hold,    │                     │                             │ counters │
│ agents        │                     │ BAGGAGE HALL                │ mini-    │
│ unloading     │                     │ 1–2 oval carousels,         │ charts   │
│ into carts    │                     │ bags moving, passengers     │ legend   │
│               │                     │ around them, exit door      │          │
└───────────────┴─────────────────────┴─────────────────────────────┴──────────┘
```

### 6.2 Visual style

- Flat, modern, dark theme. Background `#0F172A`, zones as rounded panels with a slightly lighter fill and a soft 1px border, zone titles in small caps.
- Color by flight (up to 4 flights, a distinct accessible palette). Priority bags get a gold outline.
- Bags: small rounded rectangles that rotate to follow the belt's direction.
- Passengers: circles, filled by state:
  - walking: light gray
  - in passport queue: blue
  - waiting at carousel: amber, getting redder as the wait grows (gradient from 0 to 20 min)
  - got all bags / exiting: green, fading out at the exit
- Carousel: an oval track with an animated moving texture (dashes scrolling at belt speed), and a fill bar showing occupancy.
- Carts: a tractor with 1–2 trailers. The stacked-bag icon grows with the load. Carts follow a smooth Bézier path.
- Aircraft: a simple A320 silhouette drawn from polygons, with the hold door that opens. Agents are small dots moving between the hold and the cart.
- Anti-aliased shapes (`pygame.gfxdraw`), smooth interpolation, 60 FPS target.
- Optional "heat" overlay around carousels showing crowd density.

### 6.3 Motion and interpolation

- `interpolate.py` builds, for each entity, a list of time segments (state, start, end, from_xy, to_xy) from the trace.
- Position at time t uses ease-in-out between waypoints. Queue positions are computed from the queue order at time t.
- Bags on the belt use the analytic formula from §4.3.
- Passengers at the carousel stand on a ring just outside the belt at their p position, with small jitter so they don't overlap.

### 6.3b Implementation notes (Phase 5)

- `viz/` is a second package (declared in pyproject.toml). The engine never imports it; `baggage viz …` hands its arguments to `viz.app` and imports pygame only then (a test checks that running the engine leaves pygame unloaded).
- Every position is a pure function of t computed from the trace (`viz/interpolate.py`), so seek and rewind are exact. Bags on the belt use x = ((t − t0)·v) mod L mapped linearly onto the drawn stadium. A test checks that at pick time each bag is drawn at its owner's belt position.
- Visual-only choices, not model data: the walk from the belt to the exit after the last bag (45 s), and the routes passengers follow (around the belts, below the booth desks).
- Crowded places show at most a fixed number of icons and a count: the hall pile (40, "en attente : N"), the ground pile by the aircraft (24) and each cart (12, plus the load number).
- Frame pacing uses `Clock.tick_busy_loop(60)`; `tick()` overshoots on macOS (54 FPS measured).
- Headless modes: `--screenshot T …` and `--benchmark N` (SDL dummy driver).

### 6.3c Implementation notes (Phase 6)

- Mini-charts are exact counts from the trace on a 10 s grid (`Scene.series`), with a fixed y scale per chart (maximum over the run). The window is T+0 to T+30 min until 30 minutes have passed, then slides.
- Heatmap (H): Gaussian kernel per waiting passenger on a 6 px grid (σ = 3.5 cells), one hue (orange) whose opacity grows with density, saturating at about 5 people close together. Drawn under the belt and the passengers.
- Click tooltip: the passenger's full timeline from the trace (deplaning, queue, booth, belt, each bag on/off the belt with missed passes, exit). Future events are greyed out. The box is placed where it covers no belt, with a leader line to the passenger.
- Keys 1–4 dim the other flights to 22 % of their colour; the same key again clears it.

### 6.4 HUD

- Sim clock `T+00:12:34` and real clock (e.g. 02:12) based on on-blocks time
- Speed indicator (1×, 5×, 10×, 30×, 60×, 120×)
- Counters: pax deplaned / in passport / waiting / exited; bags unloaded / on belt / picked
- Live mini-charts (drawn in pygame, last 30 sim-minutes): passengers waiting at carousel, bags on belt, passport queue length
- First-bag / last-bag markers once reached, green if within target and red if not
- Legend panel

### 6.5 Controls

| Key | Action |
|---|---|
| Space | pause / play |
| ← / → | seek −/+ 30 s sim time (rewind works because it is a replay) |
| ↑ / ↓ | speed up / slow down |
| 1–4 | highlight flight N (dim others) |
| Click a passenger | highlight that passenger and their bags (draw link lines), show their timeline tooltip |
| C | show / hide the curves (hidden by default) |
| H | show / hide the crowd density (hidden by default) |
| I | show / hide the explanation of the map and the keys |
| G | toggle grid/debug overlay (ids, coordinates) |
| S | screenshot to outputs/ |
| R | restart |

### 6.6 Split-screen comparison

`baggage viz --compare baseline.parquet s1.parquet` renders two scenarios side by side on the same clock, with a header label on each and the live KPI difference shown in the middle. This is the strongest visual for the presentation.

### 6.7 Video export

Headless render (SDL dummy driver) to MP4 at 30 fps for a given speed, with optional title card and end card showing the KPIs. Use it in the presentation.

### 6.7b Implementation notes (Phase 7)

- The split screen and the videos use their own 1920 × 1080 layout (`viz/projector.py`) with no text under 24 px. Each half shows passport control and the baggage hall.
- Live carousel wait = wait accumulated so far / number of passengers with bags. It ends at the KPI. The mean over passengers already at the belt was rejected: people who have just arrived lower it, so the scenario that brings them sooner (s6) looked better at the peak.
- Colours of the difference B − A: green = lower, red = higher; neutral for bags on the belt and for waits less than 15 s apart.
- The replay shows one run: seed 1 for the demo, and for a comparison the run whose paired difference is closest to the 40-run mean (`baggage representative`). The end card gives the 40-replication means and CIs and names the run. Its numbers must appear in `findings.md`, otherwise the export stops.

### 6.8 Redesign: understood in 5 seconds

Goal: someone who has never seen the animation can tell, in 5 seconds, where the bags come from, where people wait, and who has been waiting long. The engine, the trace format and the belt formula are unchanged.

- **Map.** Top: CÔTÉ PISTE (asphalt: aircraft, ramp, marked road). A wall across the screen. Bottom: HALL DES BAGAGES (light floor: passport control, belt, exit). Orange arrows on the ground = bags, blue arrows = passengers. Two numbered series of labels, each next to what it names: B1 Avion, B2 Déchargement, B3 Transport, B4 Tapis (orange, bags) and P1 Débarquement, P2 Contrôle passeports, P3 Attente au tapis, P4 Sortie (blue, passengers).
- **Belt.** The loop stays entirely in the hall, so people can stand all around it. A short conveyor goes through the wall (rubber flaps, sign ARRIVÉE DES BAGAGES) and joins the loop at belt position 0. The ride on this conveyor (12 s) is drawn before the `on_belt` event, so belt positions stay exact.
- **Icons** (`viz/sprites.py`): vector shapes drawn 4 times too large, reduced and cached. The pile on the airside shows at most 40 bags (24 in a half screen with two flights) and the true number in words.
- **One colour rule for people:** blue to red = waits for a bag (0 to 20 min); green = leaves with it; grey = everyone else. Orange and yellow are kept for the bags (one colour per flight). The scale is written inside the loop, and the person who has waited longest has a label « attend depuis N min ».
- **Passengers:** the passport queue starts under the arrival corridor, so the path reads corridor, queue, booths, hall. People who wait stand at the edge of the belt, in one or two rows; only people who walk are elsewhere. The exit is a door in the right wall.
- **Drawing-only durations:** an unloaded bag rests about 25 s on a pile by the aircraft (at most 24 drawn), though the model puts it straight on the cart. A picked bag slides to its owner in 9 s, then the owner walks out in 70 s, pulling it.
- **Bar:** clock, title, three counters. At each key moment a caption replaces the title for 3 s of real time (aircraft arrived, first bags, peak with its exact number, last bag). « Attente moyenne » is the mean wait so far of the passengers who reached the belt; it ends at the KPI. The split screen keeps the accumulated wait per passenger, for the reason given in §6.7b.
- **Introduction:** for the first 5 s of a replay, arrows name the zones.
- **Text:** one 1920 × 1080 canvas for the window, the screenshots and the videos; no text under 24 px. The window opens centred, at a size that fits the screen, can be moved and resized, and the picture is scaled to it.

### 6.9 Scenario and settings in the simulation window

- `baggage viz` opens the window without a trace file: it simulates the baseline. `--trace` still opens a saved run, with its own settings.
- **Bar** (under the picture): play, start, timeline (click or drag), speed, Comparer, Courbes, Foule, Aide, Réglages.
- **Panel** (Réglages or Tab): the ten scenarios, then every setting as − / slider / +. The picture is reduced to 1280 × 720 while the panel is open, so nothing hides it; its text is then smaller than 24 px.
- A change runs the engine again (about 10 ms) and the window stays at the same simulated time. A slider runs it once, when released. Same configuration + same seed = the trace of `baggage run` (tested).
- The results compare this run with the baseline under the same random draw. It is one replication: the window says so, and the 40-replication comparisons of §7 remain the evidence.
- `viz/settings.py` has the settings and runs the engine, without drawing; `viz/controls.py` draws the bar and the panel and handles the mouse. Videos and report images do not have the bar.

## 7. Experiments and statistics

- **Terminating simulation:** one "flight bank" per run, ending when all passengers have exited. No warm-up needed.
- **Replications:** R = 30 per scenario by default (*raised to R = 40 after Phase 3*, so that every scenario's mean carousel wait has a relative half-width under 5 %). Report mean ± 95% CI (t-distribution). Add a check for whether R is enough: compute the half-width relative to the mean, with a target under 5%, and suggest R if it isn't met.
- **Common random numbers:** replication r uses the same seed across scenarios. Use separate RNG streams per process (arrivals, service, unloading…) so that changing one parameter doesn't shift the other streams. *Implemented:* replication r (r = 0 … R−1) uses seed = `config.seed` + r, so seeds 1…30 by default, in every scenario.
- **Comparison:** paired differences vs baseline with a CI. A scenario counts as "significantly better" if the CI is entirely below 0.
- **Policy vs stress (added after Phase 3).** Each scenario file has `kind: policy | stress`. *Policy* scenarios are levers the airport controls (s1, s2, s3, s6): compared with the baseline **with** a ✓/✗ verdict. *Stress* scenarios impose more demand or worse conditions (s4, s5, s7, s8): their difference from the baseline is shown with its CI but **without** a verdict, since being worse is the imposed effect, not a finding. One extra pair with the same demand gets a verdict: **s5 vs s4** (one vs two carousels).
- **Findings.** `baggage findings` writes `outputs/compare/findings.md`: the six main conclusions, each with its paired differences and CIs, regenerated from the saved replications (no number typed by hand).
- **Decision rule: statistical and practical significance.** A difference is a finding only if it is (1) *statistically significant*: the 95 % CI of the paired difference lies entirely on one side of 0; and (2) *practically significant*: for a waiting time, |difference| ≥ **15 s**, the smallest change a passenger would notice. The threshold is part of the method, fixed before reading the results' wording. Both conditions are needed because 40 paired replications with common random numbers detect differences of about one second, which are real for the model but meaningless for passengers. Differences under 15 s are still shown, marked as below the threshold.
- **Sensitivity analysis:** one-at-a-time sweeps (agents 2→6, cart capacity 20→60, booths 2→8, belt speed 0.3→0.6) with line plots of mean wait and CI bands. *Added in Phase 3:* the gap between the two flights (0, 3, 5, 6, 7, 8, 9, 10, 15 min; 6–9 added to locate the cut-off to the minute) for the same-carousel (s4) and two-carousel (s5) setups.
- **Bottleneck insight** to show in the report: speeding up passport control can increase carousel wait, because passengers arrive before their bags. The model should demonstrate this (scenarios s6 vs s7).

### Scenarios

| id | change vs baseline | question |
|---|---|---|
| s0 | baseline | reference |
| s1 | ramp agents 3 → 5 | Does adding staff help? |
| s2 | cart capacity 40 → 60, carts 3 → 4 | Is transport the bottleneck? |
| s3 | priority_first: true | Effect on priority vs others |
| s4 | 2nd flight (B738, 180 pax) 3 min later, same carousel (was 10 min before Phase 3) | Congestion, mixed bags |
| s5 | same as s4, but on carousel 2 | Value of carousel allocation |
| s6 | passport booths 6 → 8 | Faster passport: does carousel wait rise? |
| s7 | passport booths 6 → 2 | Slower passport |
| s8 | passport 6 booths × exp(45) → 4 booths × exp(75) (the pre-rebalance baseline) | What happens when passport is the bottleneck? |
| s9 | belt loaders 2 → 3 (policy, added after Phase 5) | Is putting bags on the belt a bottleneck? |

*Baseline rebalanced after Phase 2:* with 4 booths and exp(75) service, passport control needed about 50 min of work for 160 passengers and dominated every wait. The baseline now uses 6 booths and exp(45). The old values are kept as s8.

## 8. Verification and validation

**Vérification vs validation (Phase 4 report structure).** `outputs/validation/validation.md` has two parts. *Vérification* (is the model built right?): the deterministic case computed by hand, conservation / ordering / capacity / state-machine conformity on every run of every scenario, and Little's law, a consistency check that holds exactly on any finite run (it tests the code's two ways of computing the same quantity, not the realism of the model). *Validation* (is it the right model?): the M/M/c sub-model vs Erlang C, and face validity of first/last bag.

**Unit tests (pytest):**

- Conservation: every bag is picked, every passenger exits, and no bag is picked by a non-owner
- Timestamps are increasing for every entity
- Belt never exceeds capacity
- Deterministic mode (all distributions `const`): KPIs match hand-computed values
- Same seed gives an identical trace (reproducibility)

**Validation (`theory.py` + a notebook/script):** implemented in Phase 4 as `baggage validate` (`theory.py`, `validation.py`). Conventions:

- The M/M/c sub-model uses the baseline passport (c = 6, mean service 45 s) at ρ = 0.5, 0.7, 0.9; R = 40 independent replications of 20 000 customers each, the first 2 000 deleted (warm-up, since the queue starts empty); 95 % t-intervals. Unlike the main model, this sub-model is a steady-state (non-terminating) simulation, which is why the Erlang C formulas apply to it and not directly to one flight bank.
- Little's law is checked on traces of the main model (baseline, s4, s8, 40 replications) for the passport queue, the passport hall and the carousel area. Every passenger enters and leaves inside the window, so L = λW holds exactly on each run; this checks that the time-average counters (KPI code) agree with the individual times.
- Face validity: first and last bag of the baseline vs the reference targets.


- Passport control vs M/M/c: run a long passport-only sub-model with Poisson arrivals and exponential service, then compare average wait and queue length with the Erlang C formulas. They should agree within the CI.
- Little's law on the passport queue and on the carousel waiting area: L = λW, checked against the trace.
- Face validity: first-bag and last-bag times are in realistic ranges, and the animation "looks right".
- FSM conformity: every trace is accepted by the passenger and bag FSMs (§4.7).
- Markov check: steady-state π from `markov.py` matches the simulated time-in-state distribution.

**Random number generator tests (`rngtests.py`, course Ch. III):**

- Generator used: NumPy's PCG64. Also implement a simple linear congruential generator (LCG) as a teaching comparison, including a deliberately bad one (e.g. RANDU) that fails the tests.
- Tests on U(0,1) samples: chi-square (uniformity, k bins), Kolmogorov–Smirnov, runs test (independence), autocorrelation at lags 1–10, and a 2D/3D scatter of consecutive pairs/triples (RANDU's planes show up clearly).
- Sampling checks (course "échantillonnage"): verify the exponential, triangular and normal samplers with KS tests against the theoretical CDF. Show the inverse transform method for exponential and triangular in the report.
- Output: a results table (statistic, p-value, accept/reject at α = 0.05) and figures.
- *As implemented (Phase 4b):* the simple LCG is MINSTD (x ← 16807·x mod 2³¹ − 1). Because a perfect generator still rejects about 1 test in 20 at α = 0.05, the verdict is a **second-level test**: each test is run on 30 independent samples of 100 000 numbers, and a Kolmogorov–Smirnov test checks that the 30 p-values are uniform; a generator fails a test if that second-level p-value is below 0.01. The serial test on triples uses 16 × 16 × 16 cells: the grid must be fine compared with the spacing of RANDU's 15 planes.

## 9. Dashboard (Streamlit)

Pages:

1. **Single run:** parameter sliders in the sidebar (pre-filled from baseline), Run button, KPI cards, wait histogram, timeline chart (bags on belt, waiting pax, passport queue), per-flight first/last bag, and a "Open animation" button that launches the pygame replay for this trace.
2. **Scenario comparison:** choose scenarios and R, then run. Shows a table of mean ± CI, a bar chart with CI error bars, box plots of waits, and paired difference vs baseline.
3. **Sensitivity:** choose a parameter and range, then see the line plot with a CI band.
4. **Validation:** Erlang C vs simulated passport results, the Little's law check, the Markov steady state, and the PRNG test table with the RANDU scatter.
   4b. **Formal models:** the FSM, Petri net and Markov diagrams. Include a step-by-step Petri net player for the small instance (click "fire" and watch tokens move).
5. **Bag Gantt:** one row per bag, bars for each stage (hold → cart → transit → belt → picked), colored by stage. This shows instantly where time goes.

Export buttons: CSV of KPIs, and PNG/SVG of every chart (also saved to `report/figures/`).

### 9b Implementation notes (Phase 8)

- Pages are in `dashboard/views/`, the Plotly charts in `dashboard/charts.py` (no Streamlit call, so they can be tested), language, number format and exports in `dashboard/ui.py`. French by default, English from the sidebar.
- Pages 1, 2, 3 and 5 simulate live. Page 4 reads the files of `baggage validate`, `formal` and `rngtest`; its button runs the command again.
- Comparison uses the method of §7: green / red only for policy scenarios and s5 − s4, and a significant change under 15 s is grey.
- The comparison box plots use every passenger of every run; whiskers are the 5th and 95th percentiles.
- The Gantt has a fifth stage, "in the hall, before the belt", so the stages add up exactly to on-blocks → pickup. A tick shows when the owner reaches the belt.
- The server only listens on `localhost` (`.streamlit/config.toml`).
- PNG / SVG are made on request and saved as `report/figures/dash_*`.

## 10. Report skeleton (report/report_outline.md)

Write the report in French by default, using the course's terms. Its structure follows the course's 6-step modeling method:

1. **Introduction:** système, modèle, simulation (course definitions applied to the baggage hall), and why simulate (experiment without risk, test scenarios without disturbing the real airport)
2. **Définition du problème:** objective and research question, KPIs
3. **Modèle conceptuel:**
   - System boundaries, inputs / state variables / outputs
   - Classification of the system (§4.6 table)
   - Flowchart (Mermaid)
   - Outils de modélisation: automates finis (passenger and bag), réseau de Petri (with its properties), chaîne de Markov, file d'attente M/M/c
4. **Formalisation mathématique:** probability distributions with justification (table from baseline.yaml), the carousel formula, the M/M/c / Erlang C formulas, and why the carousel needs simulation
5. **Implémentation:** SimPy architecture, trace and replay, comparison of simulation tools (SimPy vs Arena vs AnyLogic), random numbers (PRNG + tests, inverse transform sampling)
6. **Vérification et validation:** unit tests, FSM conformity, Erlang C, Markov, Little's law, face validity
7. **Expérimentation et analyse:** scenarios, replications, CRN, confidence intervals, sensitivity, screenshots of the animation, main findings (including the passport paradox)
8. **Conclusion:** recommendations, limitations, future work

UI labels in the viz and dashboard can be switched with `lang: fr|en` in the config. Default: fr.

### 10b. Implementation notes (Phase 9)

- `report/rapport.template.md` holds the French text. Every result is a reference to a generated file (`findings.md`, `comparison.md`, `validation.md`, `formal.md`, `rngtest.md`) or to a config. `baggage report` fills it and writes `report/rapport.md`, `.pdf` and `.docx`.
- The build stops if a reference matches nothing, or if a conclusion in `findings.md` no longer says what the French text says.
- PDF: pandoc, then Typst. Both are pip packages, so LaTeX is not needed. Word: pandoc, then python-docx for the title page, the table style and the contents.
- The Word contents list has links but no page numbers until the field is updated in Word. Only Word knows the page numbers, and asking it to update the field by itself makes it show a question on every opening.
- The flowchart is drawn with Graphviz, like the other diagrams, instead of Mermaid: one tool, and it works offline.
- `baggage all` runs every step in order, from an empty `outputs/`. It checks first that Graphviz and the Python packages are installed.

## 11. Implementation phases (one Claude Code session each)

**Phase 0: Setup**
pyproject.toml, package layout, README.md, .gitignore, pytest config, `baggage` CLI entry point (Typer or argparse).
*Done when:* `pip install -e .` works and `baggage --help` and `pytest` run.

**Phase 1: Config and distributions**
Pydantic models for §4.4, YAML loading, scenario files that override baseline (deep merge), distribution string parser with RNG streams.
*Done when:* tests cover parsing, truncation and merging, and an invalid config gives a clear error.

**Phase 2: Core SimPy model**
Ramp, carts, belt loading, carousel (analytic), passport, passengers. Record the trace.
*Done when:* `baggage run` writes a trace and a KPI JSON, and the conservation, ordering, capacity and reproducibility tests pass.

**Phase 3: KPIs and experiments**
`kpis.py`, `experiment.py` (replications, CRN, CIs, paired comparison, sensitivity), `baggage compare`, matplotlib figures saved to `report/figures/`.
*Done when:* `baggage compare` over all scenarios prints a results table with CIs and saves the figures.

**Phase 4: Validation**
`theory.py` (Erlang C), the M/M/c sub-model experiment, the Little's law checks.
*Done when:* a validation figure and table are produced and simulated values are within the CI of the theory.

**Phase 4b: Formal models and RNG tests**
`formal/fsm.py`, `formal/petri.py`, `formal/markov.py`, `formal/diagrams.py`, `rngtests.py`, CLI commands `baggage formal` and `baggage rngtest`.
*Done when:* all baseline traces pass FSM conformity; the small Petri net's reachability graph is drawn and its boundedness and liveness are reported; the Markov π matches the closed form; the PRNG table shows PCG64 passing and RANDU failing; all diagrams are saved to `report/figures/`.

**Phase 5: Visualization v1 (layout and motion)**
Pygame app, layout, interpolation, drawing of all zones and entities, play/pause/speed/seek.
*Done when:* the baseline trace replays smoothly at 60 FPS with correct carousel motion.

**Phase 6: Visualization v2 (polish)**
Styling from §6.2, wait-time color gradient, HUD with mini-charts, click-to-highlight, heatmap, flight highlight, screenshots.
*Done when:* it looks presentation-ready. Ask Claude Code to take screenshots and critique them itself, and to iterate at least twice.

**Phase 7: Split-screen and video export**
`--compare` mode, headless MP4 export with title and end cards.
*Done when:* `outputs/videos/` holds `demo_baseline.mp4`, `compare_s4_s5.mp4` (decision rule) and `compare_s0_s6.mp4` (passport paradox), 60–90 s each. (Was: one video, baseline vs s1.)

**Phase 8: Dashboard**
All pages from §9.
*Done when:* every page runs on the baseline and the scenarios without errors.

**Phase 9: Report and final package**
Fill `report_outline.md` with real results, figures and screenshots, and add the Mermaid flowcharts. Add a "How to reproduce everything" section to the README (single command: `make all` or `baggage all`).
*Done when:* a fresh clone runs end to end and regenerates all figures and the video.

## 12. Rules for Claude Code

- Keep the engine free of any pygame/streamlit imports. Visualization reads traces only.
- Use simulation time in seconds internally, and display minutes.
- Use no global RNG. Pass `np.random.Generator` streams explicitly.
- Every new parameter goes into the config schema and baseline.yaml with a comment.
- Write or extend tests in the same phase as the feature.
- After each phase, update the README's "Status" section and list how to run what was added.
- Prefer clarity over cleverness: this code will be read by a professor.
