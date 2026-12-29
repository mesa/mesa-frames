"""cProfile of documented calls: share per internal function. python profile_paths.py N"""
import cProfile, pstats, sys, warnings
import numpy as np, polars as pl
from mesa_frames import AgentSet, Grid, Model
warnings.simplefilter("ignore")
n = int(sys.argv[1]); reps = int(sys.argv[2])
class A(AgentSet):
    def __init__(s, m, n):
        super().__init__(m); s += pl.DataFrame({"w": np.ones(n, np.int64), "x": np.random.rand(n)})
    def step(s): pass
m = Model(1); a = A(m, n); m.sets += a
w = int(np.ceil(n**0.5) * 2)
m.space = Grid(m, [w, w], neighborhood_type="von_neumann", capacity=1); m.space.place_to_empty(m.sets)
ids = a.df["unique_id"].sample(n // 2, seed=1)
def add(): a[ids, "w"] += 1
def setcol(): a["w"] += 1
def setact(): a["active", "w"] -= 1
def move(): m.space.move_to_empty(a)
def nb(): m.space.get_neighborhood(radius=1, agents=a)
a.select(pl.col("x") < 0.5)
for f in (add, setcol, setact, move, nb):
    f(); p = cProfile.Profile(); p.enable()
    for _ in range(reps): f()
    p.disable(); st = pstats.Stats(p)
    print(f"\n{f.__name__}: {st.total_tt / reps * 1000:.2f} ms per call")
    rows = []
    for (file, line, name), (cc, nc, tt, ct, callers) in st.stats.items():
        file = file.replace("\\", "/")
        rows.append((tt, ct, nc, file.split("/")[-1], line, name))
    for tt, ct, nc, file, line, name in sorted(rows, reverse=True)[:9]:
        print(f"  self {100*tt/st.total_tt:4.0f}%  cum {100*ct/st.total_tt:4.0f}%  calls/op {nc/reps:6.1f}  {file}:{line} {name[:60]}")
    print("   mesa_frames functions by cumulative:")
    for tt, ct, nc, file, line, name in sorted((r for r in rows if r[3] in ("agentset.py", "space.py", "mixin.py", "agentsetregistry.py")), key=lambda r: -r[1])[:11]:
        print(f"      cum {100*ct/st.total_tt:4.0f}%  self {100*tt/st.total_tt:4.0f}% calls {nc/reps:.0f} {file}:{line} {name}")
