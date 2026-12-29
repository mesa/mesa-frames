"""Mesa 4 main with AgentColumn: whole-column update, and the same agent-object step on a column-backed attribute."""
import gc, time, statistics, sys
import numpy as np, mesa
from mesa.experimental.data_collection import AgentColumn
class A(mesa.Agent):
    wealth = AgentColumn(int, default=1)
    def step(s):
        if s.wealth > 0:
            o = s.random.choice(s.model.lst); o.wealth += 1; s.wealth -= 1
class M(mesa.Model):
    def __init__(s, n, vec):
        super().__init__(rng=1); s.vec = vec; s.lst = [A(s) for _ in range(n)]
    def step(s):
        if not s.vec: return s.agents.shuffle_do("step")
        def give(t):
            w = t["wealth"]; d = w > 0; to = s.rng.integers(len(w), size=int(d.sum()))
            return {"wealth": w - d + np.bincount(to, minlength=len(w))}
        s.agent_tables[A].update(give)
print("python", sys.version.split()[0], "mesa", mesa.__version__, mesa.__file__)
for n in (100, 1_000, 10_000, 100_000, 1_000_000):
    for name, vec in (("column-update", True), ("objects-on-columns", False)):
        gc.collect(); t = time.perf_counter(); m = M(n, vec); init = time.perf_counter() - t; ts = []
        for i in range(12 if n < 1_000_000 else 6):
            t = time.perf_counter(); m.run_for(1); ts.append(time.perf_counter() - t)
        assert m.agent_tables[A]["wealth"].sum() == n
        print(f"{n:>9} {name:>19} init {init:7.3f}s  {1000*statistics.median(ts[1:]):10.3f} ms/step", flush=True)
