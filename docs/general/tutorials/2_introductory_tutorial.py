from __future__ import annotations

# %% [markdown]
"""# Introductory Tutorial: Boltzmann Wealth Model with mesa-frames 💰🚀

In this tutorial, we build the Boltzmann Wealth Model: every agent starts with one coin, and each step everybody who has a coin gives one to a random agent.

To run it yourself, first run `pip install mesa-frames mesa`.

## The agents 👥

All agents live in one `AgentSet`, with a row per agent. `step` is called once for all of them."""

# %%
import polars as pl

from mesa_frames import AgentSet, DataCollector, Model


class MoneyAgents(AgentSet):
    def __init__(self, n: int, model: Model):
        super().__init__(model)
        self += pl.DataFrame({"wealth": [1] * n})

    def step(self) -> None:
        # Everybody who has a coin gives one away
        givers = self.df.filter(pl.col("wealth") > 0)["unique_id"]
        # to a random agent, drawn with the generator of the model
        receivers = self.rng.choice(self["unique_id"], size=len(givers))
        # An agent can receive several coins, so add them up first
        income = pl.DataFrame({"unique_id": receivers}).group_by("unique_id").len()
        self[givers, "wealth"] -= 1
        self[income["unique_id"], "wealth"] += income["len"]


# %% [markdown]
"""## The model 🏗️

The model holds the agent sets, says what happens in a step, and collects data."""


# %%
class MoneyModel(Model):
    def __init__(
        self,
        n: int,
        agents_cls: type[AgentSet] = MoneyAgents,
        rng: int | None = None,
    ):
        super().__init__(rng=rng)
        self.sets += agents_cls(n, self)
        self.datacollector = DataCollector(
            self,
            model_reporters={"broke": lambda m: (m.sets[0]["wealth"] == 0).mean()},
        )

    def step(self) -> None:
        self.sets.do("step")
        self.datacollector.collect()


# %% [markdown]
"""## Running the model ▶️

`run_for(100)` does 100 steps. With the same seed (`rng`), you get the same results."""

# %%
model = MoneyModel(1000, rng=42)
model.run_for(100)
model.datacollector.data["model"].tail(3)

# %% [markdown]
"""After 100 steps, a large part of the agents has nothing. This is the distribution of the wealth:"""

# %%
model.sets["MoneyAgents"]["wealth"].value_counts().sort("wealth")

# %% [markdown]
"""## Writing for speed 🏎️

Each assignment to some of the agents, such as `self[givers, "wealth"] -= 1`, has to look those agents up. It is faster to compute the whole column at once, here with NumPy. The rules are the same."""


# %%
import numpy as np


class FastMoneyAgents(MoneyAgents):
    def step(self) -> None:
        wealth = self["wealth"].to_numpy()
        gives = wealth > 0
        receivers = self.rng.integers(len(self), size=gives.sum())
        income = np.bincount(receivers, minlength=len(self))
        self["wealth"] = wealth - gives + income


# %% [markdown]
"""And this is the same model in Mesa, with an object per agent:"""

# %%
import mesa


class MesaMoneyAgent(mesa.Agent):
    def __init__(self, model):
        super().__init__(model)
        self.wealth = 1

    def step(self):
        if self.wealth > 0:
            other_agent = self.random.choice(self.model.agent_list)
            other_agent.wealth += 1
            self.wealth -= 1


class MesaMoneyModel(mesa.Model):
    def __init__(self, n: int):
        super().__init__()
        MesaMoneyAgent.create_agents(self, n)
        # Making this list again for every draw would take most of the time
        self.agent_list = list(self.agents)

    def step(self):
        self.agents.shuffle_do("step")


# %%
from time import perf_counter

N_STEPS = 20


def run_mesa(n: int) -> None:
    model = MesaMoneyModel(n)
    for _ in range(N_STEPS):
        model.step()


variants = {
    "Mesa": run_mesa,
    "mesa-frames": lambda n: MoneyModel(n).run_for(N_STEPS),
    "mesa-frames, for speed": lambda n: MoneyModel(n, FastMoneyAgents).run_for(N_STEPS),
}
rows = []
for n in [1_000, 10_000, 100_000]:
    row = {"agents": n}
    for name, run in variants.items():
        start = perf_counter()
        run(n)
        row[f"{name} (ms per step)"] = (perf_counter() - start) / N_STEPS * 1000
    rows.append(row)
pl.DataFrame(rows)

# %% [markdown]
"""
## Conclusion 🎉

- With a thousand agents, Mesa is at least as fast: every operation on a DataFrame has a fixed cost.
- That cost grows more slowly than the work Mesa does per agent, so mesa-frames pulls ahead as the population gets larger.
- The two models are not identical. In Mesa agents act one after another, so money received can be given away in the same step. Here all agents give at once.

Continue with the [common patterns](../../user-guide/2_patterns/), or with the [advanced tutorial](../3_advanced_tutorial/) about agents on a grid."""
