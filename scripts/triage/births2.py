"""Ways to refresh the id cache through the public API."""
import warnings; warnings.simplefilter("ignore")
import polars as pl
from mesa_frames import AgentSet, Grid, Model
class Sheep(AgentSet):
    mode = "same"
    def __init__(self, model, n):
        super().__init__(model); self["energy"] = pl.Series([5] * n)
    def step(self):
        self.add({"energy": [1]})
        if self.mode == "same": self.model.space.place_agents(self["unique_id"][-1:], [[2, 2]])
    def place_new(self): self.model.space.place_agents(self["unique_id"][-1:], [[2, 2]])
def t(n, f):
    m = Model(1); m.sets += Sheep(m, 2); m.space = Grid(m, [5, 5]); m.space.place_agents(m.sets[0], [[0, 0], [1, 1]])
    try: f(m); r = f"agents {len(m.sets[0])}, ids {len(m.sets.ids)}, on grid {len(m.space.agents)}"
    except Exception as e: r = f"RAISES {type(e).__name__}: {e}"
    print(f"{n:38}", r)
def a(m): m.step()
t("birth + place inside one step", a)
def b(m): Sheep.mode = "later"; m.sets.do("step"); m.sets.do("place_new"); Sheep.mode = "same"
t("sets.do birth, then sets.do place", b)
def c(m): m.sets[0].add({"energy": [1]}); m.sets.replace({0: m.sets[0]}); m.sets[0].place_new()
t("add, sets.replace same set, place", c)
