# mesa-frames

[![CI](https://github.com/mesa/mesa-frames/actions/workflows/build.yml/badge.svg?branch=main)](https://github.com/mesa/mesa-frames/actions/workflows/build.yml) [![PyPI](https://img.shields.io/pypi/v/mesa-frames.svg)](https://pypi.org/project/mesa-frames/) [![Chat](https://img.shields.io/matrix/project-mesa:matrix.org?label=chat&logo=Matrix)](https://matrix.to/#/#project-mesa:matrix.org)

mesa-frames is a Python library for agent-based models with many simple agents. It stores each type of agent as one [Polars](https://docs.pola.rs/) DataFrame, a row per agent, and you write behaviour as operations on whole columns instead of a `step()` per agent.

It is a sibling of [Mesa](https://github.com/mesa/mesa), not a plug-in for it: the ideas are the same (a `Model`, sets of agents, a grid, a data collector), but it does not import Mesa, and Mesa models, spaces and visualisation do not work with it. You rewrite a model to use it.

## Should you use it?

Use it if you have tens of thousands of agents or more, they fall into a few types, and most of them do the same thing at the same time.

Use [Mesa](https://github.com/mesa/mesa) if:

- your model has a few thousand agents or fewer: Mesa is easier to write, and often just as fast or faster;
- agents must act one after another, each seeing what the previous one did;
- you need networks, continuous space, event scheduling or interactive visualisation, which mesa-frames does not have.

**Updating everyone at once is a different model, not only a faster one.** In the wealth model below, with 1,000 agents and 200 steps, 41% of agents end up with nothing when all act at once (mesa-frames), against 46% when they act in turn (Mesa). Check that your conclusions survive the change.

## Install

```bash
pip install mesa-frames
```

Python 3.11 or newer.

## Example

Every agent starts with one coin. Each step, everyone who has a coin gives one to a random agent.

```python
import polars as pl
from mesa_frames import AgentSet, DataCollector, Model


class MoneyAgents(AgentSet):
    def __init__(self, n, model):
        super().__init__(model)
        self += pl.DataFrame({"wealth": [1] * n})

    def step(self):
        givers = self.df.filter(pl.col("wealth") > 0)["unique_id"]
        receivers = self.random.choice(self.df["unique_id"], size=len(givers))
        # An agent can receive several coins, so add them up first
        income = pl.DataFrame({"unique_id": receivers}).group_by("unique_id").len()
        self[givers, "wealth"] -= 1
        self[income["unique_id"], "wealth"] += income["len"]


class MoneyModel(Model):
    def __init__(self, n, seed=None):
        super().__init__(seed)
        self.sets += MoneyAgents(n, self)
        self.datacollector = DataCollector(
            self,
            model_reporters={
                "broke": lambda m: (m.sets["MoneyAgents"].df["wealth"] == 0).sum()
            },
        )

    def step(self):
        self.sets.do("step")
        self.datacollector.collect()


model = MoneyModel(10_000, seed=42)
for _ in range(100):
    model.step()

print(model.datacollector.data["model"].select("step", "broke").tail(3))
```

Use `self.random` (a NumPy generator) for all randomness. Polars methods such as `df.sample()` do not use the model's seed unless you pass one.

## Speed

Milliseconds per step, lower is better:

| Model | Agents | Mesa 3.5.5 | mesa-frames |
| ----- | -----: | ---------: | ----------: |
| Wealth (the example above) | 10,000 | 5.0 | 6.3 |
| | 100,000 | 76 | 21 |
| | 1,000,000 | 1,100 | 250 |
| Sugarscape (the example in this repository) | 10,000 | 63 | 115 |
| | 100,000 | 850 | 680 |
| | 1,000,000 | 10,000 | 8,100 |

mesa-frames overtakes Mesa at roughly 14,000 agents in the wealth model and 50,000 in Sugarscape; below that, Mesa is faster. How you write a model matters more: replacing whole columns with `self.df = self.df.with_columns(...)`, computed with NumPy or Numba, takes 1.3 ms for the wealth model and 45 ms for Sugarscape at 100,000 agents. Mesa 4's experimental `AgentColumn` is about as fast as that in the wealth model (1.2 ms), but not in Sugarscape (910 ms).

Measured on a laptop (i7-12700H, Python 3.13, Polars 1.36.1) with other programs running, so differences below about 20% mean nothing. The [scripts, raw results and other models](https://github.com/mesa/mesa-frames/tree/0.2/release-review/scripts/benchmarks) are available. mesa-frames runs on the CPU; there is no GPU support.

## Status

mesa-frames is in 0.x: minor releases may change the API, and the [changelog](https://github.com/mesa/mesa-frames/blob/main/CHANGELOG.md) says what changed.

Known limits:

- A neighbourhood with a radius of 2 or more covers only straight lines from the centre, not the full square or diamond that Mesa uses.
- `get_neighbors` lists each neighbour once and does not say whose neighbour it is. Use `get_neighborhood` and join it with `space.agents` for that.
- `DataCollector` can only collect agent data when all sets have the same number of agents.

## Learn more

- [Getting started](https://mesa.github.io/mesa-frames/user-guide/0_getting-started/) and [tutorials](https://mesa.github.io/mesa-frames/tutorials/2_introductory_tutorial/)
- [API reference](https://mesa.github.io/mesa-frames/api/)
- [Contributing](https://github.com/mesa/mesa-frames/blob/main/CONTRIBUTING.md)
- Questions: [GitHub Discussions](https://github.com/mesa/mesa-frames/discussions) or [Matrix](https://matrix.to/#/#project-mesa:matrix.org)

Licensed under the [Apache License 2.0](https://github.com/mesa/mesa-frames/blob/main/LICENSE).
