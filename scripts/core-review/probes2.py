import os, sys, warnings; warnings.simplefilter("ignore")
import polars as pl, numpy as np, mesa_frames
from mesa_frames import AgentSet, Model, Grid
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "probes.py"), encoding="utf8").read().split("PROBES = []")[0].split('warnings.simplefilter("ignore")')[1])
def show(n, f):
    try: print(f"{n:32s}", f())
    except BaseException as e: print(f"{n:32s} !! {type(e).__name__}: {str(e).splitlines()[0][:160]}")
def select_then_add():
    a = A(Model(seed=1)); a.add({"w": [1, 2]}); a.select(); a.add({"w": [3]}); return a.active_agents["w"].to_list()
show("select() then add", select_then_add)
def select_mask_then_add():
    a = A(Model(seed=1)); a.add({"w": [1, 2]}); a.select(a["w"] > 1); a.add({"w": [3]}); return a.active_agents["w"].to_list()
show("select(w>1) then add", select_mask_then_add)
def select_then_remove():
    a = A(Model(seed=1)); a.add({"w": [1, 2]}); a.select(); a.remove(a.index[0]); return a.active_agents["w"].to_list()
show("select() then remove", select_then_remove)
def die():
    class C(A):
        def die(self): self.remove(self.index[0])
    a = mk(4, cls=C); a.do("die", mask=a["w"] > 2); return "expected 3 agents, got", a.df["w"].to_list()
show("masked do, agents removed", die)
def die_after_set():
    class C(A):
        def die(self): self["w"] -= 3; self.remove(self["w"] <= 0)
    a = mk(4, cls=C); a.do("die", mask=a["w"] > 2); return "expected [1,2,1], got", a.df["w"].to_list()
show("masked do, set then remove", die_after_set)
def space_attr():
    class C(A):
        def go(self): self.grid.move_agents(self, [[2, 2]] * len(self))
    m = Model(seed=1); a = mk(2, model=m, cls=C, reg=True); m.space = a.grid = Grid(m, [3, 3]); m.space.place_agents(a, [[0, 0], [1, 1]])
    a.do("go", mask=a["w"] == 1); return "model.space:", m.space.agents.drop("agent_id").rows(), "a.grid is model.space:", a.grid is m.space
show("masked do deep-copies the space", space_attr)
def readme_starter():
    class Money(A):
        def step(self):
            givers = self.wealth > 0
            receivers = self.df.sample(n=len(self.active_agents), with_replacement=True)
            self[givers, "wealth"] -= 1
            nw = receivers.group_by("unique_id").len()
            self[nw["unique_id"], "wealth"] += nw["len"]
    a = Money(Model(seed=1)); a += pl.DataFrame({"wealth": [1] * 100}); a.select(); t = []
    for _ in range(5): t.append(a.df["wealth"].sum()); a.step()
    return "total wealth per step", t
show("getting-started snippet", readme_starter)
def readme_starter_asis():
    a = A(Model(seed=1)); a += pl.DataFrame({"wealth": pl.ones(10)}); return len(a.active_agents)
show("snippet: pl.ones(n), no eager", readme_starter_asis)
def empty_len():
    a = A(Model(seed=1)); a += pl.DataFrame({"wealth": pl.ones(10, eager=True)}); return len(a.active_agents)
show("snippet: len(active_agents)", empty_len)
def big_order():
    n = 1_000_000; a = mk(w=np.arange(n)); a.shuffle(); o = a.index; m = pl.Series(np.random.default_rng(0).random(n) < .5); a[m, "w"] = -1; return "order kept", a.index.equals(o), "values right", ((a.df["w"] == -1) == m).all()
show("1M rows: masked set order", big_order)
def big_get_order():
    n = 1_000_000; a = mk(w=np.arange(n)); d = a.df.sample(fraction=1, shuffle=True, seed=3); return "get(ids) aligned", a[d["unique_id"], "w"].equals(d["w"])
show("1M rows: get by id order", big_get_order)
def set_by_id_order():
    a = mk(4); i = a.index; a[pl.Series([i[3], i[0]]), "w"] = [40, 10]; return a.df["w"].to_list()
show("set by id, value order", set_by_id_order)
def inplace_false():
    a = mk(4); b = a.set("w", 0, inplace=False); return a.df["w"].to_list(), b.df["w"].to_list(), b.model is a.model
show("set(inplace=False)", inplace_false)
def step_removed():
    class C(A):
        def step(self): self.model.sets.remove(self)
    m = Model(seed=1); mk(1, model=m, cls=C, reg=True); mk(1, model=m, cls=B, reg=True); m.step(); return "expected ['B'], got", [s.name for s in m.sets]
show("model.step, set removes itself", step_removed)
def new_set_in_step():
    class C(A):
        def step(self):
            if len(self.model.sets) == 1: self.model.sets.add(mk(2, model=self.model, cls=B))
    m = Model(seed=1); mk(1, model=m, cls=C, reg=True); m.step(); return [s.name for s in m.sets], m.sets.ids.len()
show("set added during step", new_set_in_step)
def step_add():
    class C(A):
        def step(self): self.add({"w": [0] * len(self)}); self.remove(self.index[0])
    m = Model(seed=1); a = mk(2, model=m, cls=C, reg=True); m.step(); m.step(); return len(a), m.sets.ids.len(), a.df["w"].null_count()
show("add+remove in step", step_add)
def df_no_mask(): 
    a = mk(3); a.df = a.df.drop("unique_id")
show("df setter without unique_id", df_no_mask)
def df_dup():
    a = mk(3); a.df = pl.concat([a.df, a.df]); return len(a), a.index.n_unique()
show("df setter duplicate ids", df_dup)
def neg():
    a = mk(4); a.select(a["w"] == 1, n=1, negate=True); return a.active_agents["w"].to_list()
show("select(mask, n, negate)", neg)
def unk():
    a = mk(4); a.select([123]); return len(a.active_agents)
show("select(unknown id)", unk)
def pick():
    import pickle; a = mk(3); return len(pickle.loads(pickle.dumps(a)))
show("pickle AgentSet", pick)
def emptied():
    a = mk(3); a.remove("all"); a.add({"w": [5]}); return a.active_agents["w"].to_list()
show("emptied then add", emptied)
