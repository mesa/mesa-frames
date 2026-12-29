"""Same bugs with the ordinary boolean Series selection (no bare select() first), plus example/ghost checks."""
import os, warnings; warnings.simplefilter("ignore")
import polars as pl, mesa_frames
from mesa_frames import AgentSet, Model, Grid
def show(n, f):
    try: print(f"{n:34s}", f())
    except BaseException as e: print(f"{n:34s} !! {type(e).__name__}: {str(e).splitlines()[0][:160]}")
def mk(cls, **cols):
    a = cls(Model(seed=1)); a.add(cols); a.select(a[next(iter(cols))] > -1); assert isinstance(a._mask, pl.Series); return a
class T(AgentSet):
    def step(self): pass
    def birth(self): self["w"] -= 1; self.add({"w": [100] * len(self)})
    def birth_first(self): self.add({"w": [100] * len(self)})
    def starve(self): self["w"] -= 3; self.remove(self["w"] <= 0)
    def starve_first(self): self.remove(self["w"] == 3)
for name in ("birth", "birth_first", "starve", "starve_first"):
    def f():
        a = mk(T, w=[1, 2, 3, 4]); a.do(name, mask=a["w"] > 2); r = a.df["w"].to_list()
        b = mk(T, w=[3, 4]); getattr(b, name)(); return f"masked do -> {r}; same method on just those two -> {[1, 2] + b.df['w'].to_list()}"
    show(name, f)
class Money(AgentSet):
    def step(self):   # docs/general/user-guide/0_getting-started.md:93-98
        givers = self.wealth > 0
        receivers = self.df.sample(n=len(self.active_agents), with_replacement=True)
        self[givers, "wealth"] -= 1
        nw = receivers.group_by("unique_id").len()
        self[nw["unique_id"], "wealth"] += nw["len"]
def gs():
    a = Money(Model(seed=1)); a += pl.DataFrame({"wealth": pl.ones(100, eager=True)}); t = [a.df["wealth"].sum()]
    for _ in range(5): a.step(); t.append(a.df["wealth"].sum())
    return "total wealth", t
show("getting-started, eager=True", gs)
def ghost():
    m = Model(seed=1); a = T(m); a.add({"w": [1, 2]}); m.sets += a; m.space = Grid(m, [2, 1], capacity=1)
    m.space.place_agents(a, [[0, 0], [1, 0]]); a["w"] -= 1; a.discard(a["w"] <= 0)
    print("   alive", len(a), "| on grid", len(m.space.agents), "| empty cells", len(m.space.empty_cells))
    b = T(m, name="new"); b.add({"w": [9]}); m.sets += b; m.space.place_to_empty(b); return "placed"
show("dead agent keeps its cell", ghost)
def ghost_fix_order():
    m = Model(seed=1); a = T(m); a.add({"w": [1, 2]}); m.sets += a; m.space = Grid(m, [2, 1], capacity=1)
    m.space.place_agents(a, [[0, 0], [1, 0]]); d = a.df.filter(pl.col("w") == 1)["unique_id"]; m.space.remove_agents(d); a.remove(d); return len(a), len(m.space.agents)
show("workaround: space first", ghost_fix_order)
