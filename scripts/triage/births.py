"""Births on a grid through public API only (wolf-sheep style)."""
import warnings; warnings.simplefilter("ignore")
import polars as pl
from mesa_frames import AgentSet, Grid, Model
class Sheep(AgentSet):
    def __init__(self, model, n):
        super().__init__(model); self["energy"] = pl.Series([5] * n)
    def step(self): pass
m = Model(1); m.sets += Sheep(m, 2); s = m.sets[0]
m.space = Grid(m, [5, 5]); m.space.place_agents(s, [[0, 0], [1, 1]])
s.add({"energy": [1]})
print("agents:", len(s), "registry ids:", len(m.sets.ids))
m.space.place_agents(s["unique_id"][-1:], [[2, 2]])
print("on grid:", len(m.space.agents))
