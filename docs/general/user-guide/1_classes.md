# Classes 📚

A model is made of four classes: `Model`, `AgentSet`, `Grid` and `DataCollector`. The code on this page runs from top to bottom.

```python
import polars as pl
from mesa_frames import AgentSet, DataCollector, Grid, Model
```

## AgentSet 👥

An `AgentSet` holds all agents of one type, as a DataFrame with a row per agent. Subclass it, call `super().__init__(model)`, and add the agents with `self += ...` or `self.add(...)`. You can pass a DataFrame or a dictionary, with a column for each attribute.

```python
class MoneyAgents(AgentSet):
    def __init__(self, n, model):
        super().__init__(model)
        self += pl.DataFrame({"wealth": [1] * n})

    def step(self):
        self["wealth"] += self.rng.integers(0, 10, size=len(self))
```

Every agent gets a `unique_id`: 1 for the first agent of the model, 2 for the next one, and so on, across all sets. An id is never used again.

Read a column with `self["wealth"]` and change it with `self["wealth"] = ...`. The whole DataFrame is `self.df`. See [common patterns](2_patterns.md) for changing some of the agents.

Put agents in the same set if they have the same attributes and mostly do the same things.

## Model 🏗️

`self.sets` holds the agent sets of the model. Say what happens in one step in `step`, and run the model with `run_for` or `run_until`.

```python
class MoneyModel(Model):
    def __init__(self, n, rng=None):
        super().__init__(rng=rng)
        self.sets += MoneyAgents(n, self)

    def step(self):
        self.sets.do("step")


model = MoneyModel(100, rng=42)
model.run_for(10)
print(model.time, model.sets["MoneyAgents"].df)
```

- `rng` is the seed. Use `self.rng`, a NumPy generator, for everything random: then the same seed gives the same results.
- `model.time` starts at 0, and the first step is at 1. Call `self.stop()` in a step to end the run.
- You can't call `model.step()` yourself. This is the same in Mesa 4.
- `self.sets.do("step")` calls `step` of each set. To call something on one set, use `self.sets["MoneyAgents"]`.

## Grid 🌐

A `Grid` holds the positions of the agents and the properties of the cells. Agents that are removed from their set leave `model.space` as well.

```python
class GridWorld(Model):
    def __init__(self, width, height, rng=None):
        super().__init__(rng=rng)
        self.sets += MoneyAgents(20, self)
        self.space = Grid(self, [width, height], torus=True, capacity=1)
        self.space.place_to_empty(self.sets)

    def step(self):
        self.space.move_to_empty(self.sets)


world = GridWorld(10, 10, rng=42)
world.run_for(5)
print(world.space.agents)
```

- `place_to_empty` and `move_to_empty` raise an error if there are more agents than empty cells. Move fewer agents, for instance `self.space.move_to_empty(unhappy[: len(self.space.empty_cells)])`.
- `place_agents(agents, cells)` and `move_agents(agents, cells)` use the cells you choose, such as `self.space.random_pos(n)` for `n` random cells that can already have agents in them.
- `set_cells(cells, {"sugar": 5})` gives cells a property. `space.cells` has the cells with their properties and agents.

`neighborhood_type` says which cells are neighbours:

| Type | Cells within a radius | Radius 1 | Radius 2 |
| ---- | --------------------- | -------: | -------: |
| `"moore"` (default) | the square around the centre, with diagonals | 8 | 24 |
| `"von_neumann"` | the diamond around the centre | 4 | 12 |
| `"cross"` | straight lines from the centre, along the axes | 4 | 8 |
| `"hexagonal"` | the rings around the centre, on a hexagonal grid | 6 | 18 |

Networks and continuous space don't exist in mesa-frames.

## DataCollector 🗂️

A `DataCollector` records data while the model runs. A model reporter is a function of the model. An agent reporter is the name of a column, or a function of an agent set that returns a value for each agent.

```python
class RecordedModel(MoneyModel):
    def __init__(self, n, rng=None):
        super().__init__(n, rng=rng)
        self.datacollector = DataCollector(
            self,
            model_reporters={"total": lambda m: m.sets["MoneyAgents"]["wealth"].sum()},
            agent_reporters={"wealth": "wealth"},
        )

    def step(self):
        super().step()
        self.datacollector.collect()


model = RecordedModel(100, rng=42)
model.run_for(10)
print(model.datacollector.data["model"])
print(model.datacollector.data["agent"])
```

The agent data has a row for each agent at each time, with the name of its set and its `unique_id`. The [data collector tutorial](../tutorials/4_datacollector.ipynb) shows how to write to files and how to collect less often.
