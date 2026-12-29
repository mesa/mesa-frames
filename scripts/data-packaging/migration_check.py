import polars as pl
from mesa_frames import AgentSet, Grid, Model
class People(AgentSet):
    def __init__(self, n, model):
        super().__init__(model); self += pl.DataFrame({"wealth": [1] * n})
    def step(self): self["wealth"] += 1
class M(Model):
    def __init__(self, n, seed=None):
        super().__init__(seed); self.sets += People(n, self)
m = M(5, seed=1); m.step(); print("steps", m.steps, m.sets["People"].df.head(2).to_dicts(), len(m.sets[People]), type(m.sets[0]).__name__)
for e in ("m.agents", "m.sets['People'].agents", "m.sets.df", "m.agent_types", "m.get_agents_of_type(People)"):
    try: r = eval(e); print(e, "->", type(r).__name__)
    except Exception as x: print(e, "->", type(x).__name__, str(x).splitlines()[0][:100])
try: m.sets["People"].add(pl.DataFrame({"unique_id": [1], "wealth": [1]}))
except Exception as x: print("own unique_id ->", type(x).__name__, x)
print(m.sets["People"].df["unique_id"].dtype); g = Grid(m, [5, 5]); m.space = g; g.place_agents(m.sets["People"], [[0, 0]] * 5); print(g.agents.columns)
class S(Model):
    def step(self): pass
s = S(); s.step(); print("own step() also counted:", s.steps)
