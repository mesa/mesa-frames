"""Single documented calls on a set of n agents, on a grid with 4 cells per agent."""
import numpy as np
import polars as pl
from common import impl
from mesa_frames import AgentSet, Grid, Model


class A(AgentSet):
    def __init__(self, model, n):
        super().__init__(model)
        self += pl.DataFrame({"w": np.zeros(n, np.int64), "x": self.random.random(n)})

    def step(self):
        pass


class Base(Model):
    grid = False

    def __init__(self, n, seed):
        super().__init__(seed)
        self.a = A(self, n)
        self.sets += self.a
        # half of the agents, by id, in random order
        self.half = self.a.df["unique_id"].sample(n // 2, shuffle=True, seed=seed)
        self.a.select(self.a["x"] < 0.5)
        if self.grid:
            w = int(np.ceil(n**0.5) * 2)
            self.space = Grid(self, [w, w], neighborhood_type="von_neumann", capacity=1)
            self.space.place_to_empty(self.sets)

    def stats(self):
        w = self.a.df["w"]
        out = {"rows": len(w), "sum": int(w.sum()), "changed": int((w != 0).sum())}
        if self.grid:
            out |= {"on_grid": len(self.space.agents), "cells_used": self.space.agents.select("dim_0", "dim_1").n_unique(),
                    "capacity_left": int(self.space.remaining_capacity)}
        return out


@impl("self[col] += 1", "-")
class Column(Base):
    def step(self):
        self.a["w"] += 1


@impl("self['active', col] += 1", "-")
class Active(Base):
    def step(self):
        self.a.select(self.a["x"] < 0.5)
        self.a["active", "w"] += 1


@impl("self[ids, col] += 1", "-")
class Ids(Base):
    def step(self):
        self.a[self.half, "w"] += 1


@impl("self.df = with_columns", "-")
class Direct(Base):
    def step(self):
        self.a.df = self.a.df.with_columns(pl.col("w") + 1)


@impl("grid.move_agents", "-")
class Move(Base):
    grid = True

    def step(self):
        # swap everybody's cells around, so only the move itself is new work
        pos = self.space.agents
        self.space.move_agents(pos["agent_id"], pos.select("dim_0", "dim_1").reverse())


@impl("grid.move_to_empty", "-")
class MoveEmpty(Base):
    grid = True

    def step(self):
        self.space.move_to_empty(self.a)


@impl("grid.get_neighborhood", "-")
class Neighborhood(Base):
    grid = True

    def step(self):
        self.space.get_neighborhood(radius=1, agents=self.a)


@impl("grid.sample_cells", "-")
class Sample(Base):
    grid = True

    def step(self):
        self.space.sample_cells(len(self.a), "empty")


@impl("grid.cells", "-")
class Cells(Base):
    grid = True

    def __init__(self, n, seed):
        super().__init__(n, seed)
        w = self.space.dimensions[0]
        x, y = np.divmod(np.arange(w * w), w)
        self.space.set_cells(pl.DataFrame({"dim_0": x, "dim_1": y, "sugar": np.ones(w * w, np.int64)}))
        self.where = self.space.empty_cells

    def step(self):
        self.space.set_cells(self.where, {"sugar": pl.Series(np.zeros(len(self.where), np.int64))})


@impl("AgentSet.add 3%", "-")
class Add(Base):
    def step(self):
        k = max(1, len(self.half) // 16)
        self.a.add(pl.DataFrame({"w": np.zeros(k, np.int64), "x": np.zeros(k)}))


@impl("AgentSet.remove 3%", "-")
class Remove(Base):
    def step(self):
        self.a["w"] += 0  # main needs a write before it can remove (#212)
        self.a.remove(self.a.df["unique_id"].head(max(1, len(self.half) // 16)))
