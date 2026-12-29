# Common patterns 🧩

Short recipes for things most models need. The code on this page runs from top to bottom.

```python
import polars as pl
from mesa_frames import AgentSet, Grid, Model


class People(AgentSet):
    def step(self):
        pass


model = Model(rng=42)
people = People(model)
people += {"age": [10, 20, 30, 40], "wealth": [1, 2, 3, 4]}
model.sets += people
```

## Changing agents

`people[mask, column]` reads or changes a column of some agents. A mask is a condition, a boolean for each agent, or ids.

```python
people["wealth"] += 1  # everybody
people[pl.col("age") > 25, "wealth"] = 0  # a condition
people[[1, 2], "wealth"] = [50, 60]  # agents 1 and 2, in this order
people["wealth"] = pl.col("wealth") * 2 + pl.col("age")  # computed from other columns
assert people["wealth"].to_list() == [110, 140, 30, 40]
```

- A missing value in a condition counts as False.
- Each agent can be in a mask only once. If an agent receives something several times, add it up first with a `group_by`.
- `people.wealth` reads a column, but `people.wealth = ...` raises an error. Use `people["wealth"] = ...`.

To change several columns at once, assign a new DataFrame. This is also the fastest way:

```python
people.df = people.df.with_columns(
    pl.col("age") + 1,
    wealth=pl.when(pl.col("age") > 25).then(5).otherwise(pl.col("wealth")),
)
```

## Births and deaths

Add rows with `add` or `+=`, and remove agents with `remove`, or by leaving them out of `df`. They also leave the grid.

```python
people.remove(pl.col("age") > 40)
parents = people.df.filter(pl.col("age") > 15)
people += pl.DataFrame({"age": [0] * len(parents), "wealth": parents["wealth"] // 2})
assert people["unique_id"].to_list() == [1, 2, 3, 5, 6]
```

You can place newborns on the grid right away, for instance with `self.space.place_to_empty(self["unique_id"][-n:])`.

## Neighbours

`get_neighbors(radius, agents=...)` returns a row for each pair: `agent_id_center` is the agent you asked about, `agent_id` its neighbour. Join the neighbours' attributes, and group by the centre. Agents without neighbours have no rows.

```python
class Patients(AgentSet):
    def step(self):
        pairs = self.space.get_neighbors(radius=1, agents=self)
        sick_neighbors = (
            pairs.join(self.df, left_on="agent_id", right_on="unique_id")
            .group_by("agent_id_center")
            .agg(pl.col("sick").sum())
        )
        at_risk = sick_neighbors.filter(pl.col("sick") >= 2)["agent_id_center"]
        self[at_risk, "sick"] = True


model = Model(rng=1)
patients = Patients(model)
patients += {"sick": [True, True, False, False]}
model.sets += patients
model.space = Grid(model, [5, 5])
model.space.place_agents(patients, [[0, 0], [0, 2], [0, 1], [4, 4]])
model.run_for(1)
assert patients["sick"].to_list() == [True, True, True, False]
```

Agents in the same cell are not neighbours, unless you pass `include_center=True`. That includes the agent itself as well.

## Conflicts

Everybody acts at the same time, so two agents can want the same thing. You have to say who gets it. Here agents walk to a random empty cell next to them. If two choose the same cell, one of them wins and the other stays.

```python
class Walkers(AgentSet):
    def step(self):
        cells = self.space.get_neighborhood(radius=1, agents=self)
        cells = cells.filter(self.space.is_empty(cells)["empty"])
        cells = cells.with_columns(draw=self.rng.random(len(cells))).sort("draw")
        choice = cells.unique("agent_id_center", keep="first", maintain_order=True)
        moves = choice.unique(["dim_0", "dim_1"], keep="first", maintain_order=True)
        self.space.move_agents(moves["agent_id_center"], moves)


model = Model(rng=1)
walkers = Walkers(model)
walkers += {"name": ["Ann", "Bo", "Cy"]}
model.sets += walkers
model.space = Grid(model, [3, 3], capacity=1)
model.space.place_to_empty(walkers)
model.run_for(20)
assert len(model.space.empty_cells) == 6
```

If the order really matters, for instance because each agent has to see what the previous one did, write the loop in Numba. The [advanced tutorial](../tutorials/3_advanced_tutorial.ipynb) compares both ways.

## The same results every time

- Use `self.rng` for everything random. Polars has its own random functions, such as `df.sample()`: pass them `seed=self.rng.integers(2**31)`.
- `group_by`, `unique` and some joins return rows in an order that can change from run to run. If you draw random numbers for such rows, pass `maintain_order=True`, or sort first.
