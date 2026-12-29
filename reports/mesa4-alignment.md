# Mesa 4.0 and mesa-frames: what "in sync" should mean

Checked 2026-12-28 against Mesa main `028b5fb8` (4.0.0a4.dev, 34 commits after a3), Mesa 3.5.5 and mesa-frames main `8abb26f`. Scripts: `scripts/mesa4-alignment/`. Clones with prototypes: `src/mesa4-alignment` (4-line patch), `src/mesa4-alignment-sub` (Model as subclass).

## Conclusion

1. **Release mesa-frames as an independent package whose `Model` is a strict subset of Mesa 4's `Model`: same names, same behaviour, fewer features.** Don't depend on Mesa 4 yet: it is an alpha, has no date, and the parts we would build on (recording, scenarios) are still experimental and were renamed between a2 and a3.
2. **mesa-frames now follows an API that Mesa 4 removed**: `seed`, `model.random` as the only generator, `steps`, `running`, `run_model()`, calling `model.step()`, `reset_randomizer()`. A stable release with these names would have to break them again soon.
3. **"Extension of Mesa" is not true today.** Of the Mesa 4 tools I tried, none that takes a model works with a mesa-frames `Model`, apart from a Mesa `DataCollector` with only model reporters (section 3).
4. **The gap is small.** With 4 changed lines (read `model.rng` instead of `model.random`), mesa-frames AgentSets and Grid run inside a real Mesa 4 `Model`, with events, recorders, parameter sweeps and the SolaraViz step button. That makes a later bridge or subclass realistic, if the names are right now.
5. **Mesa 4 has its own vectorised agent state**: `AgentColumn` and `model.agent_tables` (NumPy, experimental). mesa-frames needs a clear answer to "why not that".
6. Two bugs came up that matter more than naming: neighbourhoods with radius above 1 are wrong, and `place_to_empty` crashes on a default Grid.

## 1. Mesa 4.0 now

**Status and schedule.** a0 2026-03-14, a1 2026-11-30, a2 2026-12-22, a3 2026-12-27 ([releases](https://github.com/mesa/mesa/releases)). I found no date for 4.0 in the milestones (there is no 4.0 milestone), tracking issue [#3132](https://github.com/mesa/mesa/issues/3132), or discussions [#2972](https://github.com/mesa/mesa/discussions/2972), [#4977](https://github.com/mesa/mesa/discussions/4977), [#4484](https://github.com/mesa/mesa/discussions/4484), [#1944](https://github.com/mesa/mesa/discussions/1944), [#3483](https://github.com/mesa/mesa/discussions/3483). There is an order: "3.5.x patches and 4.0 alphas until the first 4.0 beta, then 3.6 with the remaining deprecation warnings, then 4.0 final" ([comment, 2026-12-22](https://github.com/mesa/mesa/issues/3132)). Before beta: finish batch runs and data collection, then adapt SolaraViz.

| Area | Mesa 4 main | Settled? |
|---|---|---|
| Model and time | `run_for`, `run_until`, `stop`, `stopped`, read-only float `time`. `step()` only says what happens in a step; calling it outside a run raises. No nested runs. | Mostly. Open in #4977: `close()`, `run_while`, start time, whether every model gets a default step |
| Events | `schedule_event`, `schedule_recurring`, `Schedule`, `EventGenerator` in stable `mesa.time` | Yes |
| RNG | `rng=` only. `model.rng` is a NumPy Generator (a copy of what you pass), `model.random` is Python's `random.Random` | Yes |
| Agents | `AgentSet`: `select`, `do`, `shuffle_do`, `map`, `agg`, `get`, `set`, `groupby`, `select_random`. Methods return a new set by default | Yes |
| Spaces | `mesa.discrete_space` (grids, `Network`, `VoronoiGrid`), property layers are NumPy arrays. `mesa.space` is removed | Mostly. `ContinuousSpace` is experimental |
| Data | `DataCollector` still exists; whether it goes in 4.0 or 5.0 is undecided. New: `model.states` plus `Recorder`, `ParquetRecorder`, `SQLRecorder`, `JSONRecorder` | Experimental. `data_registry` became `states` in a3 |
| Experiments | `batch_run` removed; `Scenario`, `RunConfiguration`, `run_scenarios`, `DiskStore` | Experimental |
| Signals | `mesa_signals`; `Model` itself is built on it | Experimental, but in use inside `Model` |
| Visualization | `SpaceRenderer`, SolaraViz; a threaded replacement is proposed in [#5015](https://github.com/mesa/mesa/pull/5015) | No. Plots will take their own snapshots instead of reading `DataCollector` (#4484) |
| Install | Python >= 3.12; numpy, pandas, scipy, tqdm, pyarrow | |

**What overlaps with mesa-frames:**

- **`AgentColumn` and `model.agent_tables`** ([#4600](https://github.com/mesa/mesa/pull/4600), `mesa/experimental/data_collection/agent_columns.py`): declared attributes live in one NumPy array per class; `table.update(lambda t: {"wealth": t["wealth"] + 1})` changes all agents. Every agent stays a Python object. quaquel, who leads data collection, linked it to "mesa frames ideas" in #1944.
- **Snapshots are Arrow** (`snapshot.py`): one `pyarrow.RecordBatch` per recording, so a Polars column can be handed over without a loop. `ParquetRecorder` and `DiskStore` write Parquet.
- Mesa has no Polars dependency. A proposal to replace pandas with Polars is open ([#3716](https://github.com/mesa/mesa/issues/3716)); a maintainer pointed there to overlap with mesa-frames.

VERIFIED, `bench.py`, locked env, one run on a laptop with other work going on, so read it as orders of magnitude:

| Agents | Create, ms: objects / AgentColumn / mesa-frames | One bulk update of a column, ms: object loop / AgentColumn / mesa-frames |
|---|---|---|
| 10,000 | 20 / 67 / 3.8 | 0.3 / 0.02 / 0.04 |
| 100,000 | 200 / 454 / 5.4 | 3.0 / 0.85 / 0.12 |
| 1,000,000 | 2908 / 5437 / 103 | 50.7 / 11.3 / 1.7 |

So Mesa 4 can now do fast bulk updates too. What it can't do is create or hold very many agents cheaply, join and group agents, or move many agents through a grid at once. That is the honest pitch: *Mesa when agents act one by one, with columns where you need them; mesa-frames when the whole model is written as operations on tables.* "10x faster than Mesa" alone is no longer a good summary.

## 2. Concept by concept

Verdict: **fix now** (Mesa removed it or it misleads), **justified** (follows from working on tables), **decide**.

| Concept | Mesa 3.5 | Mesa 4 | mesa-frames main | Verdict |
|---|---|---|---|---|
| Seed | `rng=` (`seed=` warns) | `rng=`; `seed=` raises | `seed=`; `rng=` raises TypeError | fix now |
| `model.random` | Python `Random` | Python `Random` | NumPy `Generator`; `randint`, `sample`, `choices` fail | fix now |
| `model.rng` | NumPy Generator | NumPy Generator | missing | fix now |
| Clock | `time`, `steps` | `time` (float, read-only) | `steps` (int) | fix now |
| Advance | `run_for`, `run_until`, `step()` | `run_for`, `run_until`; `step()` raises | `step()`, own loops | fix now |
| End a run | `running = False` | `stop()`, `stopped` | `running`, `run_model()` | fix now |
| Reseed | `reset_rng` | removed | `reset_randomizer`, settable `seed` | remove |
| `current_id` | removed in 3.0 | none | set in `Model.__init__`, never used | remove |
| Agent id | int from 1 | int from 1 | random UInt64; about half don't fit Int64 | fix now |
| Agents of a model | `model.agents` | `model.agents` | `model.sets` | justified: a set is a table, not a list of agents |
| Behaviour | method per agent | method per agent | method per set | justified |
| `select(...)` | returns a subset | returns a subset | marks rows as active, in place, and returns the whole set | decide |
| `sort`, `shuffle` | returns a copy, descending | returns a copy, descending | in place, ascending; `registry.shuffle` returns a copy | decide |
| Random activation | `shuffle_do` | `shuffle_do` | none | justified; say so in the docs |
| Place and move | `agent.cell = ...` | `agent.cell = ...` | `place_agents`, `move_agents` (names of the removed `mesa.space`) | justified: bulk operations |
| Neighbourhood | `cell.get_neighborhood(radius=1)` | same | `get_neighborhood(radius, pos/agents)`; other cells for radius > 1 | names justified, result is a bug |
| Hex coordinates | offset (even-r) | offset (even-r) | axial | decide; other cells for the same coordinate |
| Unlimited capacity | `None` | `None` | `None`, stored as `np.inf` | bug |
| Property layers | NumPy layers | NumPy arrays | columns in `grid.cells` | justified |
| Data | `DataCollector` | recorder, or `DataCollector` | own `DataCollector` with another signature | keep for now, mark as provisional |
| Events, scenarios | yes | yes | none | fine; say so |

## 3. Does anything interoperate?

VERIFIED with `interop.py` and `viz.py`, a plain mesa-frames `Model`, Mesa 4 main:

```text
isinstance mesa.Model: False
OK    mesa.DataCollector, model reporter: {'total': [10, 20]}
FAIL  mesa.DataCollector, agent reporter: AttributeError: 'MM' object has no attribute 'time'
FAIL  mesa.Agent(mf_model): AttributeError: 'MM' object has no attribute 'register_agent'
FAIL  RunConfiguration(mf Model): TypeError: model_class must be a subclass of Model
FAIL  mf Model(scenario=...): TypeError: MM.__init__() got an unexpected keyword argument 'scenario'
FAIL  Recorder(mf_model): AttributeError: 'MM' object has no attribute 'observe'
FAIL  EventGenerator(mf_model): AttributeError: 'MM' object has no attribute '_event_list'
FAIL  SpaceRenderer(mf_model): ValueError: Unsupported space type: Grid. ...
FAIL  SolaraViz(mf_model) + line plot: AttributeError: 'MM' object has no attribute 'datacollector'
MM ShowSteps AttributeError 'MM' object has no attribute 'time'
MM ModelController AttributeError 'MM' object has no attribute 'stopped'
```

On Mesa 3.5.5, `DataCollector`, `batch_run`, `SpaceRenderer` and the time display fail as well (mostly on `time`). `SolaraViz(model, components=[])` returns without an error in my headless test, but only because the sidebar isn't rendered there; its parts fail.

**The other way round works.** `bridge.py` puts mesa-frames AgentSets and a Grid in a subclass of Mesa 4's `Model`. mesa-frames needed 4 changed lines; its own test suite still passes with them (144 passed, 1 skipped, same as main). Output, on Python 3.13/Polars 1.36.1 and Python 3.15/Polars 2.2.0:

```text
time 10.0 event ran at 2.5 total 100 placed 100
time: double / uid: string / wealth: int64    300 rows   (Mesa Recorder, from Polars columns)
same seed, same result: True
sweep: 2 succeeded, 0 failed                             (run_scenarios)
SolaraViz Step button -> time 1.0 total 100              (newest env only)
```

Drawing a mesa-frames Grid in `SpaceRenderer` still needs its own drawer. In the newest env I stubbed `beartype`, `psycopg2` and `boto3` to get past the import (#209).

## 4. Options

| Option | Cost | Risk | What users get |
|---|---|---|---|
| A. Release as is, only reword the claim | None | High: the names are of Mesa 3, and break later | An install that works, a confusing port from Mesa 4 |
| **B. Independent, `Model` is a subset of Mesa 4's** (recommended) | Small: my draft of the run control is about 50 lines, plus docs, examples and tests | Low. Mesa may still change `step()` or add a start time before 4.0 | Code that reads like Mesa 4, no extra dependencies, no second break when C or D comes |
| C. B plus a documented way to host AgentSets in a Mesa 4 `Model` | B plus one CI job on Mesa pre-releases and an example | Medium: breaks when Mesa's alphas change. Label it experimental | Events, recording, sweeps and run controls from Mesa |
| D. `mesa_frames.Model` subclasses `mesa.Model` | Small in code: in my prototype 133 tests pass and 10 fail, all on `steps`, `step()` or `random` | High now: a stable release on top of an alpha, Python 3.11 dropped, pandas and scipy added, experimental modules underneath | Everything in C by default, and "extension of Mesa" becomes true |

**Recommendation: B for this release, prepared so that D stays possible. C only as an example, if somebody has time. Decide on D after Mesa 4.0 final.** With B, D is later mostly a change of base class. I wouldn't build events, scenarios or a new recorder in mesa-frames: Mesa has them.

"In sync with Mesa 4.0" then means: a Mesa 4 user finds the same names for the same things; the docs compare with Mesa 4 code; and the release says which Mesa features don't work with it. It doesn't need the same release day, so mesa-frames doesn't have to wait for 4.0.

`model_draft.py` has the run control. I ran 9 call sequences on it and on Mesa 4 (`model_draft_check.py`): 8 give the same log, time, state and errors. The ninth is running to a time in the past, where Mesa warns and the draft raises.

## Findings by grade

### BLOCKER

**B1. `get_neighborhood` and `get_neighbors` leave out cells for radius > 1.** VERIFIED, `nbh.py`. `abstract/space.py:1386-1405` multiplies the direct offsets by the radius, so only straight lines are included. On a 10 by 10 grid around (4, 4):

```text
moore        r=2 mesa=24 frames=16 unique=16
von_neumann  r=2 mesa=12 frames= 8 unique= 8
hexagonal    r=2 mesa=18 frames=18 unique=15     (3 cells double, 3 missing)
hexagonal    r=3 mesa=36 frames=36 unique=29
```

Mesa 3.5.5's old `MultiGrid` also gives 24 and 12. No error is raised and I found nothing in the docs that says so; the Moore test uses a 3 by 3 grid, where the difference can't show. The Sugarscape example needs the straight lines (vision along the axes), so a fix should keep that as an explicit choice. The hex duplicates are wrong in any coordinate system.

**B2. Placing agents on a Grid without a capacity crashes.** VERIFIED, `grid_default.py`: `Grid(model, [10, 10])` followed by `place_to_empty` or `place_to_available` raises `TypeError: Cannot cast array data from dtype('float64') to dtype('int64')`. With `capacity=1` or `5` it works. Cause: `np.inf` in `concrete/space.py:86-91`, used as a repeat count at line 137. `None` is the default, and the user guide does exactly this (`1_classes.md`, GridWorld).

**B3. `Model` has the run and seed API that Mesa 4 removed.** VERIFIED (table above). It's a blocker only because the release promises a stable API: afterwards every user model breaks. Change `seed` to `rng` (also on AgentSet, registry and Space), `steps` to `time`, add `run_for`, `run_until`, `stop`, `stopped`, and remove `running`, `run_model`, `reset_randomizer`, `current_id`. The DataCollector's `step` and `seed` columns follow from this.

### SHOULD

- **S1. Agent ids: sequential Int64 instead of random UInt64.** VERIFIED, `ids.py`: 493 of 1000 ids are above the Int64 maximum, so Mesa's recorder refuses them ("Integer value 9441442522235856126 not in range"). Random ids also use up draws from the model's generator, so adding agents shifts later results. A counter on the model solves both. Ids end up in saved data, so this is hard to change later. INFERRED: that nothing relies on ids being random; the test suite would show it.
- **S2. Decide on `select`, `sort` and `shuffle`.** VERIFIED, `silent.py`: `r = agents.select(mask)` returns the same object with all 4 agents, 2 of them active; Mesa returns a new set of 2. `sort("w")` sorts in place and ascending, Mesa returns a copy and sorts descending. None gives an error. Minimum: a clear table in the docs. Better: settle the `inplace` default once, since `registry.shuffle` already differs from `AgentSet.shuffle`.
- **S3. Change the claim.** README, `pyproject.toml` and `__init__.py` say "extension". Suggested: "DataFrame-based agent-based modelling in the style of Mesa. A separate package: Mesa's visualization, data recording and experiment tools don't work with it yet."
- **S4. Compare with Mesa 4 in the docs.** The "mesa" tabs in `0_getting-started.md` use the Mesa 2 scheduler (`RandomActivation`, `schedule.agents`, `Agent(unique_id, model)`), and one uses `self.model.sets`, which never existed in Mesa.
- **S5. Mark `DataCollector` as provisional.** Mesa's own replacement isn't settled, and matching a moving target now is wasted work.
- **S6. Hex grids: mark as experimental or leave them out.** They use other coordinates than Mesa and have the duplicates of B1.
- **S7. Mesa's own docs are outdated** (upstream): `docs/mesa_extension.md:61-95` tells users to use `AgentSetPandas`, `AgentSetPolars` and `ModelDF`, which no longer exist, and mentions a pandas backend.

### LATER

- Option C as a tested example, then D after Mesa 4.0 final.
- Ask Mesa to let `RunConfiguration` accept any class with the right methods; the `issubclass` check is the only thing that keeps a standalone model with `time`, `run_until`, `stop` and a `scenario` argument out (INFERRED from `runner.py:100-166`).
- Require Python 3.12 like Mesa 4. Only needed for C and D.

### DROP

- Own event scheduling (mesa-frames #9), a decorator that converts Mesa models (#2), and refactoring Mesa's visualization (#3): Mesa 4 covers the first and third, and the second is a research project.

### Good as it is

`model.sets`, methods per set, bulk placing and moving, and cell properties as columns differ from Mesa for a good reason.

## Not checked

- Network and continuous spaces (mesa-frames has none), and the unmerged `performance-improvement-sugarscape` branch.
- SolaraViz in a browser; I only rendered components headless.
- Whether B1 changes published benchmark results or the Sugarscape tutorial beyond the point above.
- mesa-frames' own bugs in general; see the other reports. `agents.do(..., mask=...)` right after the first `add` fails with a ShapeError; it works on PR #212 (VERIFIED, `silent.py`).
- `DiskStore`, parallel sweeps and pickling with the bridge.
