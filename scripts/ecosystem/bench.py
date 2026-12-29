"""Boltzmann wealth (every agent with wealth>0 gives 1 to a random agent).
mesa: agent objects, shuffle_do (sequential). mf: the README AgentSet code. polars/numpy: hand-written."""
import gc, sys, time, statistics
import numpy as np, polars as pl, mesa
import mesa_frames
from mesa_frames import AgentSet, Model

class A(mesa.Agent):
    def __init__(s, m): super().__init__(m); s.wealth = 1
    def step(s):
        if s.wealth > 0:
            o = s.random.choice(s.model.lst); o.wealth += 1; s.wealth -= 1
class M(mesa.Model):
    def __init__(s, n):
        super().__init__(rng=1); s.lst = [A(s) for _ in range(n)]
    def step(s): s.agents.shuffle_do("step")
    def total(s): return sum(a.wealth for a in s.agents)

class Money(AgentSet):  # verbatim README logic
    def __init__(self, n, model):
        super().__init__(model); self += pl.DataFrame({"wealth": pl.ones(n, eager=True)})
    def give_money(self):
        self.select(self.wealth > 0)
        other_agents = self.df.sample(n=len(self.active_agents), with_replacement=True)
        self["active", "wealth"] -= 1
        new_wealth = other_agents.group_by("unique_id").len()
        self[new_wealth, "wealth"] += new_wealth["len"]
    def step(self): self.do("give_money")
class MF(Model):
    def __init__(s, n): super().__init__(1); s.sets += Money(n, s)
    def step(s): s.sets.do("step")
    def total(s): return s.sets["Money"].df["wealth"].sum()

class PL:
    def __init__(s, n): s.df = pl.DataFrame({"wealth": np.ones(n, np.int64)}); s.r = np.random.default_rng(1)
    def step(s):
        w = s.df["wealth"].to_numpy(); d = w > 0
        got = np.bincount(s.r.integers(len(w), size=int(d.sum())), minlength=len(w))
        s.df = s.df.with_columns(pl.col("wealth") - pl.Series(d.astype(np.int64)) + pl.Series(got))
    def total(s): return s.df["wealth"].sum()
class NP:
    def __init__(s, n): s.w = np.ones(n, np.int64); s.r = np.random.default_rng(1)
    def step(s):
        d = s.w > 0; to = s.r.integers(len(s.w), size=int(d.sum())); s.w -= d; s.w += np.bincount(to, minlength=len(s.w))
    def total(s): return s.w.sum()

print("python", sys.version.split()[0], "| mesa", mesa.__version__, "| polars", pl.__version__, "| numpy", np.__version__, "| gil", getattr(sys, "_is_gil_enabled", lambda: True)(), "|", mesa_frames.__file__)
print(f"{'agents':>9} {'impl':>6} {'init_s':>8} {'ms/step (median)':>17}")
for n in (100, 1_000, 10_000, 100_000, 1_000_000):
    for name, cls in (("mesa", M), ("mf", MF), ("polars", PL), ("numpy", NP)):
        gc.collect(); t = time.perf_counter()
        try:
            m = cls(n); init = time.perf_counter() - t
            ts = []
            for i in range(12 if n < 1_000_000 else 6):
                t = time.perf_counter(); m.step(); ts.append(time.perf_counter() - t)
            tot = int(m.total())
            print(f"{n:>9} {name:>6} {init:8.3f} {1000*statistics.median(ts[1:]):17.3f}" + ("" if tot == n else f"  TOTAL WEALTH {tot} != {n}"), flush=True)
        except Exception as e:
            print(n, name, "ERR", type(e).__name__, str(e)[:200])
