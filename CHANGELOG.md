# Changelog

## 0.2.0rc1 — 2026-12-29

The first release since the alpha of August 2024, as a release candidate. mesa-frames stores agents in Polars DataFrames, so a rule updates a whole set of agents at once.

Almost every model has to be changed for this version. There are no deprecation periods in 0.x: a minor release (0.3.0) can break things, a patch release (0.2.1) won't. The grid is experimental and most likely to change.

It needs Python 3.12, Polars 1.35.2 and NumPy 2.1, or later. Those are the only dependencies.

Please try the candidate on your own model, and [tell us](https://github.com/mesa/mesa-frames/issues) what breaks or feels wrong. The API can still change before 0.2.0.

### Results that change without an error

Check these first if you used mesa-frames from the `main` branch. Your model may run as before and give other results.

- **`radius` means the same as in Mesa.** A radius of 2 or more used to cover only straight lines from the centre. Now `"moore"` is the full square and `"von_neumann"` the full diamond. Use the new `neighborhood_type="cross"` for straight lines along the axes.
- **`get_neighbors` has a row for each pair** of a centre and a neighbour, and says which centre. An agent near two centres used to be in it once.
- **Agents that die leave the grid.** Their cells used to stay occupied, also after `self.df = self.df.filter(...)`.
- **The active selection stays with the same agents** after `sort`, `shuffle`, setting a column or assigning `df`. Other agents used to become active.
- **The same seed gives other random numbers**, because agent ids are no longer drawn at random.
- **Neighbourhoods on a torus and on hexagons are complete.** Agents that shared a cell on a torus missed neighbours, and a radius of 2 on hexagons missed three cells.
- **Distances and directions on a torus** take the shortest way.
- **`random_pos` and `sample_cells`** include full cells. `place_to_empty` and `move_to_empty` put one agent in each empty cell.
- **Columns keep their type.** Numbers you assign to a new column are `Int64`, not `Int32`, which overflowed. Text in a column of numbers raises an error; it used to turn the whole column into text.

### Breaking changes

- **Polars only**: the pandas classes are gone.
- **New names**: see the table below. `model.sets` holds the agent sets, each with its own DataFrame.
- **`Model` has the names of Mesa 4**: `rng`, `time`, `run_for`, `run_until`, `stop` and `stopped`. Calling `model.step()` yourself raises an error, as in Mesa 4. `seed`, `steps`, `running`, `run_model` and `reset_randomizer` are gone, and `self.random` is `self.rng`.
- **`unique_id` is a counter per model**, from 1. You can't choose ids yourself: keep your own identifier in another column. Assigning a DataFrame with unknown ids to `df` raises an error; add agents with `add`.
- **`DataCollector` gives one row per agent**, with `time`, `agent_set` and `unique_id`. It writes CSV or Parquet, and never overwrites files. Storage in S3 and PostgreSQL is gone, and so are `reset_memory` and `max_worker`: write `datacollector.data["agent"]` with Polars instead.
- **Removed**: the `inplace` option, `+` and `-` on agent sets and on `model.sets` (`+=` and `-=` stay), `do(mask=...)`, `reversed(agents)`, `model.sets.replace`, `rename`, `sort`, `shuffle` and `model.sets.some_column`. Copy with `copy.deepcopy(...)` if you need one.
- **Mistakes that used to pass raise an error**: `agents.wealth = ...` for a column, the same agent twice in a mask or on the grid, a mask with the wrong length, positions outside the grid or that aren't whole numbers, more agents in a cell than its capacity, and an unknown name in `model.sets.do(sets=...)`. On a torus, positions outside the grid wrap around.
- **Licence**: Apache 2.0, like Mesa. The metadata of the alpha said MIT.

### New

- `DataCollector`, for data of the model and its agents.
- `get_neighborhood` and `get_neighbors` say whose neighbour it is, in `agent_id_center`.
- `agents["wealth"] = pl.col("wealth") * 2`: values can be expressions.
- Masks can be lists or NumPy arrays of booleans.
- A capacity per cell on a grid without a default capacity.
- Optional type checking while you develop, with beartype and `MESA_FRAMES_RUNTIME_TYPECHECKING=1`.
- A new user guide, tutorials, and an API reference. The code in the guide and the README is tested.

### Known limits

- There are no networks, continuous space, events, or visualisation, and it doesn't run on a GPU.
- Distances on hexagonal grids don't exist yet, nor do directions on a hexagonal torus. Hexagonal grids use other coordinates than Mesa.
- `grid.cells` has only the cells with properties.
- Agents that are removed from their set leave `model.space`, but not a second grid.

### Migrating from 0.1.0-alpha

| 0.1.0-alpha | 0.2.0 |
| --- | --- |
| `ModelDF` | `Model` |
| `AgentsDF` | `AgentSetRegistry` |
| `AgentSetPolars`, `AgentSetPandas` | `AgentSet` |
| `GridPolars`, `GridPandas` | `Grid` |
| `model.agents` | `model.sets` |
| `agent_set.agents` | `agent_set.df` |
| `model.get_agents_of_type(People)` | `model.sets["People"]` |
| `Model(seed)`, `self.random` | `Model(rng=seed)`, `self.rng` |
| `for _ in range(10): model.step()` | `model.run_for(10)` |
| `{"unique_id": [0, 1], "wealth": [1, 1]}` | `{"wealth": [1, 1]}` |

### New contributors

@EwoutH (#93), @wang-boyu (#104), @luca-patrignani (#110), @Ben-geo (#117), @reyan-singh (#126), @Jay-Naik2526 (#206), @ridantG (#210), @N-koder (#211), @CyberKun (#212)

**All changes**: <https://github.com/mesa/mesa-frames/compare/v0.1.0-alpha...v0.2.0rc1>

## Version 0.1.0-alpha — 2024-08-28

## What's Changed

- Refactoring mesa.Agent, mesa.AgentSet, mesa.Model -> AgentSetDF, AgentsDF, ModelDF by @adamamer20 in <https://github.com/adamamer20/mesa-frames/pull/8>
- setup: Migrate from setup.py to pyproject.toml by @rht in <https://github.com/adamamer20/mesa-frames/pull/13>
- ci: Add pre-commit configuration by @rht in <https://github.com/adamamer20/mesa-frames/pull/14>
- Merge requirements.txt into pyproject.toml by @rht in <https://github.com/adamamer20/mesa-frames/pull/15>
- ci: Add GA for tests by @rht in <https://github.com/adamamer20/mesa-frames/pull/17>
- Changes to AgentSetDF and AgentsDF before time.py -> CopyMixin by @adamamer20 in <https://github.com/adamamer20/mesa-frames/pull/16>
- benchmark: Split Polars agent into native and concise by @rht in <https://github.com/adamamer20/mesa-frames/pull/23>
- benchmark: Split pandas agent into native and concise by @rht in <https://github.com/adamamer20/mesa-frames/pull/24>
- speed up mesa readme_plot script by @adamamer20 in <https://github.com/adamamer20/mesa-frames/pull/26>
- Adding DataFrameMixin for improved reusability/encapsulation by @adamamer20 in <https://github.com/adamamer20/mesa-frames/pull/27>
- Abstract SpaceDF by @adamamer20 in <https://github.com/adamamer20/mesa-frames/pull/29>
- Adding Abstract DiscreteSpaceDF by @adamamer20 in <https://github.com/adamamer20/mesa-frames/pull/30>
- Adding abstract GridDF by @adamamer20 in <https://github.com/adamamer20/mesa-frames/pull/32>
- Additional methods and fixes to DataFrameMixin by @adamamer20 in <https://github.com/adamamer20/mesa-frames/pull/43>
- Concrete GridPandas by @adamamer20 in <https://github.com/adamamer20/mesa-frames/pull/44>
- [pre-commit.ci] pre-commit autoupdate by @pre-commit-ci in <https://github.com/adamamer20/mesa-frames/pull/55>
- Fixes and Tests for PolarsMixin by @adamamer20 in <https://github.com/adamamer20/mesa-frames/pull/56>
- Adding Comparison and Indexing methods to DataFrameMixin by @adamamer20 in <https://github.com/adamamer20/mesa-frames/pull/58>
- Concrete GridPolars by @adamamer20 in <https://github.com/adamamer20/mesa-frames/pull/60>
- Sugarscape Instantaneous Growback (Pandas-with-loop implementation) by @adamamer20 in <https://github.com/adamamer20/mesa-frames/pull/63>
- Adding pydoclint and properly format docstring by @adamamer20 in <https://github.com/adamamer20/mesa-frames/pull/69>
- Docs with material-from-mkdocs by @adamamer20 in <https://github.com/adamamer20/mesa-frames/pull/70>
- Enforce correct numpy docstring formatting with ruff.pydocstyle by @adamamer20 in <https://github.com/adamamer20/mesa-frames/pull/74>
- API Documentation with Sphinx by @adamamer20 in <https://github.com/adamamer20/mesa-frames/pull/75>
- Move images from docs to docs/general to make it available for mkdocs by @adamamer20 in <https://github.com/adamamer20/mesa-frames/pull/79>
- Adding user guide by @adamamer20 in <https://github.com/adamamer20/mesa-frames/pull/81>
- Adding SugarScape IG (polars with loops) by @adamamer20 in <https://github.com/adamamer20/mesa-frames/pull/71>
- Automatic publishing on PyPI on new release by @adamamer20 in <https://github.com/adamamer20/mesa-frames/pull/77>

## New Contributors

- @adamamer20 made their first contribution in <https://github.com/adamamer20/mesa-frames/pull/8>
- @rht made their first contribution in <https://github.com/adamamer20/mesa-frames/pull/13>
- @pre-commit-ci made their first contribution in <https://github.com/adamamer20/mesa-frames/pull/55>

**Full Changelog**: <https://github.com/adamamer20/mesa-frames/commits/v0.1.0-alpha>
