from __future__ import annotations

# %% [markdown]
"""# Data Collector Tutorial

This tutorial shows how to collect data of a model and its agents with `DataCollector`: in memory, in CSV or Parquet files, and only now and then.

To run it yourself, first run `pip install mesa-frames`."""

# %% [markdown]
"""## A model with a data collector

- A **model reporter** is a function of the model.
- An **agent reporter** is the name of a column, or a function of an agent set that returns a value for each agent."""

# %%
from pathlib import Path
from tempfile import mkdtemp

import polars as pl

from mesa_frames import AgentSet, DataCollector, Model


class MoneyAgents(AgentSet):
    def __init__(self, n: int, model: Model):
        super().__init__(model)
        self += pl.DataFrame({"wealth": [1] * n})

    def step(self) -> None:
        givers = self.df.filter(pl.col("wealth") > 0)["unique_id"]
        receivers = self.rng.choice(self["unique_id"], size=len(givers))
        income = pl.DataFrame({"unique_id": receivers}).group_by("unique_id").len()
        self[givers, "wealth"] -= 1
        self[income["unique_id"], "wealth"] += income["len"]


class MoneyModel(Model):
    def __init__(self, n: int, rng: int | None = None, **collector_options):
        super().__init__(rng=rng)
        self.sets += MoneyAgents(n, self)
        self.dc = DataCollector(
            self,
            model_reporters={
                "total_wealth": lambda m: m.sets["MoneyAgents"]["wealth"].sum(),
                "richest": lambda m: m.sets["MoneyAgents"]["wealth"].max(),
            },
            agent_reporters={
                "wealth": "wealth",
                "rank": lambda agents: agents["wealth"].rank("min", descending=True),
            },
            **collector_options,
        )

    def step(self) -> None:
        self.sets.do("step")
        self.dc.collect()


model = MoneyModel(1000, rng=42)
model.run_for(10)
model.dc.data["model"].tail(3)

# %% [markdown]
"""`batch` counts the collections at the same time: it is 1 for the second time you call `collect()` in a step.

The agent data has a row for each agent at each time. `agent_set` and `unique_id` say which agent it is, also if the model has several sets."""

# %%
agents = model.dc.data["agent"]
agents.filter(pl.col("unique_id") == 7).tail(3)

# %% [markdown]
"""## Writing to files

With `storage="csv"` or `storage="parquet"`, `flush()` writes the data to a folder and clears it from memory. Each call makes new files: `model_0.csv` and `agent_0.csv`, then `model_1.csv` and `agent_1.csv`. Parquet files are smaller and faster.

Files are never overwritten, so use another folder for each run. A folder with the data of another run raises an error."""

# %%
folder = Path(mkdtemp()) / "seed_42"
model = MoneyModel(1000, rng=42, storage="parquet", storage_uri=folder)
for _ in range(3):
    model.run_for(10)
    model.dc.flush()

print(sorted(path.name for path in folder.iterdir()))
pl.read_parquet(folder / "agent_*.parquet").shape

# %% [markdown]
"""To store data somewhere else, such as S3 or a database, use the DataFrames with Polars: `model.dc.data["agent"].write_parquet("s3://...")` or `.write_database(...)`.

## Collecting now and then

Agent data gets large: a row for each agent, each time. Pass a `trigger`, and `collect()` only collects when it returns True. Use `collect(force=True)` to collect anyway."""


# %%
class SparseModel(MoneyModel):
    def step(self) -> None:
        self.sets.do("step")
        self.dc.collect()


model = SparseModel(1000, rng=42, trigger=lambda m: m.time % 5 == 0)
model.run_for(20)
model.dc.data["model"]
