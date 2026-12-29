<!-- DRAFT for review, based on the merged PRs since v0.1.0-alpha. Lines marked [PENDING] describe work that is not merged on main (8abb26f): do it or delete the line. Snippets under "After" were run against main plus PRs #210, #211 and #212. -->

# 0.2.0 (YYYY-MM-DD)

## Highlights

mesa-frames 0.2.0 is the first regular release of mesa-frames, after the 0.1.0 alpha of August 2024. It stores agents in Polars DataFrames, so a rule can update a whole set of agents at once. The pandas backend is gone, the classes have shorter names, agent sets have names, and `Model` counts its steps. New are a `DataCollector`, rewritten documentation and tutorials.

This is a 0.x release: a minor release (0.3.0) can contain breaking changes, a patch release (0.2.1) will not.

Install it with `pip install -U mesa-frames`. It needs Python 3.12 or later [PENDING: main says 3.11] and Polars [PENDING: supported range, after #211].

## Breaking changes

- **Polars only** (#125): the pandas backend (`AgentSetPandas`, `GridPandas`) is removed.
- **New names** (#175): see the migration table.
- **Agent sets and their registry have separate jobs** (#172): `model.sets` holds the sets, and each set manages its own DataFrame. Get a set by name, type or index: `model.sets["People"]`, `model.sets[People]`, `model.sets[0]`.
- **`unique_id` is generated** (#110): you can't pass your own. IDs are `UInt64` instead of `Int64`. Keep your own identifier in a normal column.
- **`agents` is now `df`** on an agent set (#148).
- **NumPy 2** is required (#126).
- **License**: mesa-frames is now Apache 2.0, like Mesa (#99). The alpha was MIT.
- [PENDING: #227 to #229] **Some mistakes now raise an error**: the same agent twice in a mask when setting values or placing, positions outside the grid, more agents in a cell than its capacity, and `agents["active"] = ...`. On a torus, positions outside the grid wrap around.

## New

- **`DataCollector`** (#156, #161, #167, #173): records model and agent data, in memory or to CSV and Parquet files. [PENDING: #215 and #177]
- **Named agent sets**, with lookup by name, type or index (#172).
- **Step counter**: `model.steps` goes up by one each time `step()` runs (#117).
- **Optional runtime type checking** with beartype, by setting `MESA_FRAMES_RUNTIME_TYPECHECKING=1` (#143).

## Fixes

- Selecting an attribute that only some agent sets have no longer raises an error (#165).
- Fewer Polars deprecation warnings from `is_in` (#178).
- [PENDING] mesa-frames imports without beartype or pandas (#210).
- [PENDING] Polars 2 works (#211).
- [PENDING] Agents can be removed from a set right after they were added (#212).
- [PENDING: #226] The active selection stays with the same agents after `sort`, `shuffle`, setting a column or assigning `df`. `do(..., mask=...)` keeps agents that are born and drops those that die.
- [PENDING: #227] Missing values in a mask count as "not selected" instead of wiping the row. Setting several columns from a DataFrame uses the columns with the same name.
- [PENDING: #228] Agents removed from a set also leave the grid, and new agents can be placed right away. Grid models with deaths can give different results: in the Sugarscape example the cells of dead agents stayed occupied.
- [PENDING: #229] Neighbourhoods on a torus no longer miss cells, and hexagonal neighbourhoods with a radius of 2 or more are correct. `swap_agents` works for several pairs. Random placement works on a grid without a `capacity`.
- [PENDING: #231] `select(n=...)` follows the model's seed.

## Documentation and examples

- New documentation structure, user guide and tutorials (#81, #112, #135, #170, #189, #190).
- The Boltzmann wealth and Sugarscape examples share one interface with plots and benchmarks against Mesa (#71, #91, #188).

## Migrating from 0.1.0-alpha

| 0.1.0-alpha | 0.2.0 |
| --- | --- |
| `ModelDF` | `Model` |
| `AgentsDF` | `AgentSetRegistry` |
| `AgentSetPolars`, `AgentSetPandas` | `AgentSet` |
| `GridPolars`, `GridPandas` | `Grid` |
| `model.agents` | `model.sets` |
| `agent_set.agents` | `agent_set.df` |
| `model.get_agents_of_type(People)` | `model.sets[People]` |

The old names are gone, without a deprecation period.

Before:

```python
import polars as pl
from mesa_frames import AgentSetPolars, ModelDF


class People(AgentSetPolars):
    def __init__(self, n, model):
        super().__init__(model)
        self += pl.DataFrame({"unique_id": pl.arange(n, eager=True), "wealth": [1] * n})

    def step(self):
        self["wealth"] += 1


class MyModel(ModelDF):
    def __init__(self, n, seed=None):
        super().__init__(seed)
        self.agents += People(n, self)


model = MyModel(5, seed=1)
model.step()
model.get_agents_of_type(People).agents
```

After:

```python
import polars as pl
from mesa_frames import AgentSet, Model


class People(AgentSet):
    def __init__(self, n, model):
        super().__init__(model)
        self += pl.DataFrame({"wealth": [1] * n})

    def step(self):
        self["wealth"] += 1


class MyModel(Model):
    def __init__(self, n, seed=None):
        super().__init__(seed)
        self.sets += People(n, self)


model = MyModel(5, seed=1)
model.step()
model.sets["People"].df
```

## New contributors

@EwoutH (#93), @wang-boyu (#104), @luca-patrignani (#110), @Ben-geo (#117), @reyan-singh (#126) [PENDING: add the authors of #210, #211 and #212 when merged]

**Full changelog**: https://github.com/mesa/mesa-frames/compare/v0.1.0-alpha...v0.2.0

<!-- Also to add: DataCollector.flush writes before it returns and raises when it fails; max_worker is gone (#230). -->
