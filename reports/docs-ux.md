# Documentation and first use

Reviewed on 2026-12-28: mesa-frames `main` 8abb26f, Mesa main 4.0.0a4.dev. Scripts and saved output are in `scripts/docs-ux/`. The draft README is in the pull request that rewrites the README.

## Conclusion

The idea is good and the "Coming from Mesa" page with tabs is the best part of the docs. But a new user can't get from the docs to a correct model yet. While writing three small models and probing the calls they need, I ran into six ways to get a crash or a silently wrong result from documented use (D1 to D6). Three of the four API reference examples fail. The performance story also needs correcting: the introductory tutorial compares against a Mesa model with an accidental quadratic loop.

The docs work for 0.2.0 is small: fix the examples and run them in CI, correct the speed claims, add one page on limits and one on births and deaths, and replace the README. The wrong results have to be fixed in code; documenting them is only a fallback.

Environments used: `1` is the locked env with main; `1f` is the locked env with main plus the package changes of #206, #210, #211 and #212; `2f` is the new env (Polars 2.2.0) with the same four fixes. In `2f` I stubbed `boto3` and `psycopg2`, which are not installed there but are imported at start-up. Plain main can't be imported in the new env (#209).

## BLOCKER: wrong results or crashes a new user meets

All VERIFIED. Except where noted, the four open PRs don't fix them. Other reports cover the code side in more depth.

### D1. Updating with repeated ids duplicates agents

`self[receivers["unique_id"], "wealth"] += 1` is the natural way to write "give each receiver a coin". When a receiver occurs twice, its row is duplicated, without an error. `dup.py`, same output in 1, 1f and 2f:

```text
agents: 10 distinct ids: 10 total wealth: 10
agents: 14 distinct ids: 10 total wealth: 24
agents: 72 distinct ids: 10 total wealth: 209
agents: 103002 distinct ids: 10 total wealth: 411998
```

One step later the first version of this script segfaulted in 1 and 1f. Fix: raise on duplicate ids in a mask when writing. The docs never say that you have to aggregate first; they only do it.

### D2. A torus grid loses neighbours

`get_neighborhood` removes duplicates on the cell position only, not on position and centre (`mesa_frames/abstract/space.py`, "Remove duplicates" in `AbstractGrid.get_neighborhood`). So when two agents share a neighbouring cell, only one of them gets it. `torus1.py`: positions `[[5,5],[5,6]]` give 12 cells on a torus, 16 without one; 16 is correct. In `core_probe.py` a Conway blinker dies after one step with `torus=True` and is right with `torus=False`. Mesa's Conway example uses a torus.

### D3. A radius of 2 or more is not a Moore or Von Neumann neighbourhood

Offsets are multiplied by the radius, which gives rays. `radius2.py`, next to Mesa main:

| Radius | Moore, mesa-frames | Moore, Mesa | Von Neumann, mesa-frames | Von Neumann, Mesa |
| --: | --: | --: | --: | --: |
| 1 | 8 | 8 | 4 | 4 |
| 2 | 16 | 24 | 8 | 12 |
| 3 | 24 | 48 | 12 | 24 |

Hexagonal has the right number of rows but repeats cells: 15 unique of 18 at radius 2. Rays are what Sugarscape needs, and `tests/test_grid.py` encodes them for a radius of `[1, 2]`, so this may be deliberate. It is not documented, and the names promise something else. Decision for the maintainers: change it, or give rays their own name.

### D4. Births and deaths don't work as documented

- On main, `remove()` right after filling a set raises `ShapeError: filter's length: 0 differs from that of the series: 20`, unless `select()` ran first. #212 fixes this.
- Removed agents stay on the grid and `get_neighbors` still returns them (`birth.py`: 5 removed, 5 still on the grid).
- Agents added to a registered set are unknown to the registry until the surrounding `sets.do()` ends, so placing a newborn raises `ValueError: Some agents are not present in the model`. The only ways out I found are `sets.replace({name: self})` or `sets[name] = self`.

### D5. Grids without a `capacity` can't place agents at random

`capacity=None` is the default, and every Grid example in the docs uses it. All six helpers (`place_to_empty`, `place_to_available`, `move_to_empty`, `move_to_available`, `random_pos`, `sample_cells`) then raise `TypeError: Cannot cast array data from dtype('float64') to dtype('int64')` (`cap.py`).

### D6. Collected data disappears if the folder doesn't exist

The introductory tutorial and the user guide write to `./data` and never create it. `flush()` writes in a background thread, drops the exception and clears memory. `dc.py`: `folder exists: False | still in memory: 0`, no warning. The S3 and PostgreSQL cells in the tutorial "succeed" the same way without credentials or a server.

## Wrong in the docs, in order of importance

### W1. Speed claims (fix before release, VERIFIED)

- **The introductory tutorial's Mesa model is quadratic.** It calls `random.choice(self.model.agents)`, which rebuilds a list of all agents for every draw. For 2,000 agents and 100 steps, Mesa 3.3.1 took 12.8 s as printed and 0.11 s with the agent list cached (`tutfair.py`). The model in `examples/` caches the list, so the benchmark plots don't have this problem.
- **With the cached list, Mesa wins at the tutorial's own sizes.** Best of three, in seconds, other work was running on the machine (`side.py`):

| Agents | Mesa, list cached | mesa-frames concise | mesa-frames native |
| --: | --: | --: | --: |
| 1,000 | 0.05 | 0.41 | 0.15 |
| 2,000 | 0.10 | 0.43 | 0.22 |
| 5,000 | 0.26 | 0.50 | 0.17 |
| 10,000 | 0.52 | 0.49 | 0.18 |
| 20,000 | 1.12 | 0.61 | 0.23 |

- The tutorial concludes "10.86x to 17.60x". Its own live output shows mesa-frames slower at 100 agents (0.15 s against 0.06 s) and 78 times faster at 2,000 (0.18 s against 14.05 s).
- "10x faster on 10k+ agents": the published plot gives 7 times at 50,000 agents, 10 at 150,000 and 13 at 300,000 (`plotread.py`). At 10,000 I measured 1 to 3 times.
- "Near-constant runtimes" in Boltzmann: the same plot rises from 0.27 s at 50,000 agents to 1.34 s at 300,000.
- "Roughly halves" Sugarscape is fair: 2.2 to 2.6 times in the plot.
- "Max agents (practical) ~10^3" for Mesa contradicts the plot below it, where Mesa runs 300,000 agents in 17 s.
- The plots don't name a machine, versions or number of steps.

### W2. Results differ from Mesa, and the docs say they don't (VERIFIED)

Updating everyone at once changes the outcome. Wealth model, 1,000 agents, 200 steps, mean of 20 seeds: 463 agents without money in Mesa, 414 in mesa-frames. A NumPy version of both rules gives the same gap (0.453 and 0.417), and it is still there after 2,000 steps, so it comes from the rule and not from a bug. The Sugarscape example keeps 252 of 400 agents alive (sd 9) against 213 in Mesa (sd 5) over 12 seeds; I didn't find out why. The guide only says that simultaneous updating "removes order-dependent effects", and the example README invites readers to "compare correctness". SIR, where both versions use the same synchronous rule, agrees within noise.

### W3. Seeds do nothing in the pattern the docs teach (VERIFIED)

README, guide and tutorials all draw with `self.df.sample(...)`, which doesn't use the model's generator. `Model(seed=42)` three times gave 424, 424 and 410 agents without money. Use `self.random`, or pass `seed=`. The docs should also say that `group_by` and some joins return rows in varying order, which breaks seeds if you draw from the result.

### W4. Broken code blocks (VERIFIED)

Full log: `docblocks.txt`. No block in the user guide has imports, so none runs as printed. With imports added, these still fail:

| Block | Error |
| --- | --- |
| Getting started, `MoneyAgents.__init__`, and Classes, `MoneyAgents` | `pl.ones(n)` without `eager=True`: `TypeError: passing Expr objects to the DataFrame constructor is not supported` |
| Getting started, same `MoneyAgents`, `step` (from reading) | uses `self.active_agents` without a `select`, so everybody gives, including agents with nothing |
| Classes, `MoneyAgents.step` (from reading) | `random.integers(n)`: `n` is undefined there |
| Getting started, `Nodes` | `drop(["k_active", "dst"])`: `ColumnNotFoundError`; a left join drops `dst` |
| Classes, `GridWorld` | `AgentSet(100, self)`: `TypeError: Can't instantiate abstract class AgentSet` |
| API: Model | `ColumnNotFoundError: "unique_id"` (fixed by #206), then `DataCollector` misses `model` |
| API: Space | set without `step`: abstract class error, then D5 |
| API: DataCollector | set without `step`, `model` missing, `agent_reporters='x'` must be a dict |

The README quick start and the API example for agents run in 1 and 2f.

The Mesa halves of the tabs use APIs that are gone: `RandomActivation`, `model.schedule`, `Agent(unique_id, model)`, `self.model.sets`. The tutorial's Mesa model fails on Mesa 4: `RuntimeError: Calling model.step() doesn't advance the model anymore. Use model.run_for(1)`.

### W5. Tutorials that run but don't do what they say (VERIFIED)

- Introductory: `self.datacollector.conditional_collect` has no parentheses, so nothing is ever collected.
- Data collector: `m.dc.trigger = ...` has no effect (the attribute is `_trigger`). The text says every third step; the live page shows steps 2, 4, 6, 8 and 10.
- Data collector: the live page shows `[]` for the CSV and Parquet folders, because the listing runs before the background write.
- Data collector: it tells users to set private `_storage` and `_storage_uri`.
- Advanced: runs in 1. It needs numba, which is only a dev dependency, so I couldn't run it in 2f.
- Comments in the introductory tutorial suggest `set(values=pl.col("wealth") + ...)`. Expressions as values raise `TypeError`, although the guide says to "write transitions as Polars column expressions".

### W6. PyPI, licence and names (VERIFIED)

- `pip install mesa-frames` installs 0.1.0a0 from August 2024: other class names (`AgentSetPolars`, `ModelDF`), `numpy~=1.26`, and links to the old repository. None of the current docs apply to it. A new release fixes this.
- The licence is Apache-2.0 in `LICENSE` and the README, but MIT in `pyproject.toml` (twice) and in the `mesa_frames/__init__.py` docstring. The holders have to confirm which one is meant.
- "An extension of Mesa" (GitHub, PyPI, docstring) suggests it plugs into Mesa. It never imports Mesa.
- GPU is described as roadmap, which is honest, but there is no GPU code. I'd drop it from the front page. Docstrings claim "support for lazy evaluation", which only the data collector uses internally.
- Old names left: `MoneyModelDF` in the README; `AgentContainer` and `DiscreteSpaceDF` in the roadmap; `AbstractAgentSetRegistry` in the `Grid` and `AgentSet` copy docstrings.

### W7. Links (VERIFIED, 214 checked, `links.txt`)

Broken: the tutorials badge and roadmap link in the README on GitHub (site-relative paths), the roadmap link on the docs home page, the Polars UDF guide, and the "Open in Colab" targets of all three tutorials (old folder, and the notebooks aren't in the repository). MIT Press and GMU returned 403 and 302 to my script and are probably fine.

## Missing from the docs, in order of importance

1. **When not to use it, and what changes.** One page: below a few thousand agents use Mesa; updating at once is another model; no networks, continuous space, events or visualisation; nothing from Mesa plugs in.
2. **Births, deaths and several agent types.** Not covered in the guide.
3. **How to assign values:** what `self[mask, col]` accepts, that values follow the order of the mask, that ids must be unique, that a misspelt column silently creates a new one.
4. **How to use neighbours.** `get_neighbors` returns each neighbour once, without saying whose neighbour it is, although the API docs promise `_center` columns. The pattern that works (`get_neighborhood`, join with `space.agents`, `group_by`) is nowhere.
5. **Conflicts:** several agents wanting the same cell or prey. The guide points to the 1,700-line advanced tutorial.
6. **Reproducibility:** see W3.
7. **API reference gaps.** The Space overview leaves out `get_neighborhood`, `cells`, `get_cells`, `set_cells`, `remove_agents`, `empty_cells` and `swap_agents`. `__getitem__`, `__setitem__`, `place_to_available` and others have no description. Signatures print the full type unions, some four lines long. The Model intro has broken markup.
8. A changelog for 0.2.0 and a note that 0.x may break the API between minor versions.

**Smallest way to keep this right:** run every code block and tutorial in CI, and trigger the docs build on changes to `README.md` and `mesa_frames/**` (now only `docs/**` and `mkdocs.yml`). The live docs were last deployed on 2026-08-03 from 9ca0d02 and match main apart from formatting.

## Building three models as a new user

### Results

| Model | mesa-frames lines | Mesa 4 lines | Result |
| --- | --: | --: | --- |
| (a) Wealth | 24 | 22 | differs, see W2 |
| (b) SIR on a grid | 43 | 30 | agrees: attacked 448 (sd 81) and 427 (sd 102), peak 98 and 94, 40 seeds |
| (c) Wolves, sheep, grass | 76 | not written | runs; grid and sets stay consistent |

Non-empty lines without the `__main__` part. (a) reads about as easily as Mesa. In (b) the Mesa rule reads like the description of the model, while the mesa-frames rule is mostly joins. (c) is hard to read, and five of its comments mark workarounds.

### Where I got stuck

1. (a) Same seed, different results (W3).
2. (a) I named the method `give_money` and got `Can't instantiate abstract class ... 'step'`. A set must define `step`, even if unused. The docs don't say so.
3. (a) The docs aggregate income before adding it, but don't say why. Trying `+= 1` on the sampled ids blew up the population (D1), without an error.
4. (b) `get_neighbors` doesn't say whose neighbour is returned. I guessed `get_neighborhood` plus a join from its column names.
5. (b) I had to guess that positions use `dim_0` and `dim_1`, and that the id is `agent_id` in the space but `unique_id` in the set.
6. (b) My model sets `capacity=1`, so it ran. The same calls with the default capacity gave a NumPy casting error that doesn't mention capacity (D5).
7. (c) `remove()` failed with a `ShapeError` about filter length. The error doesn't point to the cause; #212 does.
8. (c) Dead sheep stayed on the grid. No error; found by counting.
9. (c) Newborns "are not present in the model". I had to read the source.
10. (c) `add()` doesn't return the new ids; I take the last rows.
11. (c) There is no helper for "move to a random neighbouring cell"; I wrote five lines.
12. `get_cells(DataFrame)` is documented but raises `TypeError: the truth value of a DataFrame is ambiguous`. `cells` is documented as all cells, but is empty until you set a property.

Good error messages: registering agents with their own `unique_id`, a missing space, an unknown set name, an unknown id.

## Mesa's core examples

VERIFIED means I ran a small version (`core_probe.py`, `c_wolfsheep.py`, `examples/`); the rest is INFERRED from the API.

| Example | Today | What is missing |
| --- | --- | --- |
| Boltzmann | Yes (VERIFIED, without a grid) | Mesa's version moves on a grid: needs a random-neighbour move and D5 |
| Schelling | Yes (VERIFIED) | `move_to_empty` fails if more agents move than there are empty cells, so cap the movers |
| Conway | Only without a torus (VERIFIED) | D2 |
| Virus on Network | Yes, with your own edge table (VERIFIED) | no network space (#47) |
| Boids | No | continuous space (#36) |
| Wolf-Sheep | With workarounds (VERIFIED) | D4, random-neighbour move, conflict helper |
| Sugarscape | Instant growback: yes (VERIFIED). G1MT with trade: not practically | trade is sequential and in pairs |
| Epstein | Not faithfully | vision radius (D3), torus (D2), conflicts over empty cells |

## Community files

- `CONTRIBUTING.md`: usable. It has broken list markup and links to a roadmap from October 2025. LATER.
- `ROADMAP.md`: SHOULD rewrite. It puts LazyFrames and GPU first and still discusses `AgentContainer`; nothing on 0.2.0, Polars 2 or Mesa 4.
- Issue templates: fine. Add a field for the mesa-frames and Polars versions. LATER.
- `AGENTS.md`: fine.
- Citation: no `CITATION.cff`. SHOULD; it is small, and researchers are the audience.
- `docs/general/development/index.md`: not in the navigation, and long for one environment variable. DROP, or merge into CONTRIBUTING.
- `examples/`: `performance_plot.py`, `performance_comparison.py`, `ss_mesa/` and `ss_polars/` are older versions; the two scripts need `perfplot`, which is not a dependency. DROP.
- S3 and PostgreSQL in the tutorial: DROP if the feature goes.

## Draft README

Its example ran with the same output in 1, 1f and 2f. Speed numbers are placeholders. The "Known limits" list describes main and should shrink as D2 to D5 are fixed. The first line of "Should you use it?" (tens of thousands of agents) rests on my small wealth timing and should follow the benchmark results.

## Not checked

- I did not build the docs locally; rendering was judged from the text of the live pages, not by eye or on a phone.
- The advanced tutorial and the `examples/` scripts in the new env (no numba, no typer).
- Real S3 and PostgreSQL writes.
- Timings come from a busy laptop and only show the order of magnitude.
- (c) was not compared with Mesa's Wolf-Sheep.
