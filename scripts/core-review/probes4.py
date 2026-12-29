import warnings; warnings.simplefilter("ignore")
import polars as pl, numpy as np, copy, inspect
from mesa_frames import AgentSet, Model, AgentSetRegistry, Grid
class T(AgentSet):
    def step(self): pass
def mk(**c):
    a = T(Model(seed=1)); a.add(c or {"w": [1, 2, 3]}); a.select(a[next(iter(c or {"w": 0}))] > -1); return a
def show(n, f):
    try: print(f"{n:34s}", f())
    except BaseException as e: print(f"{n:34s} !! {type(e).__name__}: {str(e).splitlines()[0][:170]}")
def g(f):
    def h(): a = mk(); f(a); return a.df["w"].to_list()
    return h
show("mask = list of bools", g(lambda a: a.__setitem__(([True, False, True], "w"), 9)))
show("mask = numpy bool array", g(lambda a: a.__setitem__((np.array([True, False, True]), "w"), 9)))
show("mask = numpy id array", g(lambda a: a.__setitem__((a.index[:2].to_numpy(), "w"), 9)))
show("mask = list of ids", g(lambda a: a.__setitem__((a.index[:2].to_list(), "w"), 9)))
show("mask = id set", g(lambda a: a.__setitem__((set(a.index[:2]), "w"), 9)))
show("values = numpy", g(lambda a: a.__setitem__("w", np.array([7, 8, 9]))))
show("values = tuple", g(lambda a: a.__setitem__("w", (7, 8, 9))))
show("values = generator", g(lambda a: a.__setitem__("w", (i for i in range(3)))))
def npy2d():
    a = mk(x=[0] * 3, y=[0] * 3); a[["x", "y"]] = np.array([[1, 10], [2, 20], [3, 30]]); return a.df.drop("unique_id").rows()
show("a[[x,y]] = 3x2 array", npy2d)
def sdict():
    a = mk(); a.set({"s": "S"}); return a.df["s"].to_list()
show("set({'s': 'S'})", sdict)
def sempty():
    a = T(Model(seed=1)); a["s"] = "S"; return a.df.shape
show("empty set, a['s']='S'", sempty)
def adddict():
    a = mk(); a.add({"w": [4], "s": "S"}); return a.df["s"].to_list()
show("add dict with str scalar", adddict)
def shallow():
    a = mk(); b = copy.copy(a); b["w"] = 0; return a.df["w"].to_list(), b.df["w"].to_list()
show("copy.copy isolation", shallow)
def bools():
    a = mk(alive=[1, 1, 1]); a["alive"] = True; return a.df["alive"].dtype, a.df["alive"].to_list()
show("int col <- bool", bools)
def flt():
    a = mk(); a["w"] = a["w"] / 2; a["w"] = [1, 2, 3]; return a.df["w"].dtype
show("float col <- ints", flt)
def f2s():
    a = mk(); a["w"] = ["a", "b", "c"]; a["w"] = [1, 2, 3]; return a.df["w"].dtype, a.df["w"].to_list()
show("str col <- ints", f2s)
def colactive():
    a = mk(energy=[5, 6], active=[True, True]); 
    try: a["active", "active"] = False; r = a.df.drop("unique_id").rows()
    except Exception as e: r = type(e).__name__
    return r
show("a['active','active'] = False", colactive)
def ghost_registry():
    m = Model(seed=1); a = T(m); a.add({"w": [1, 2]}); a.select(a["w"] > 0); m.sets += a; m.space = Grid(m, [3, 3]); m.space.place_agents(a, [[0, 0], [1, 1]]); a.add({"w": [3]}); m.sets.remove(a); return len(m.sets)
show("registry.remove after set.add", ghost_registry)
for c in (AgentSet, AgentSetRegistry, Model, Grid):
    p = [n for n, _ in inspect.getmembers(c) if not n.startswith("_")]; print(c.__name__, len(p), p)
