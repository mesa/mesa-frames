"""Rough timing, median of 5 after warm-up. Single laptop, indicative only."""
import time, statistics as st, sys, warnings, os; warnings.simplefilter("ignore")
import numpy as np, polars as pl, mesa_frames
from mesa_frames import Model, AgentSet, Grid
sys.path.insert(0, os.getcwd())
NEW=not hasattr(Grid,"get_neighborhood")
class A(AgentSet):
    def __init__(s,m,n): super().__init__(m); s.add(pl.DataFrame({"w":np.arange(n)}))
    def step(s): pass
def t(f,n=5):
    f(); r=[]
    for _ in range(n): a=time.perf_counter(); f(); r.append((time.perf_counter()-a)*1e3)
    return f"{st.median(r):.1f} ms"
N=20000; D=200
m=Model(seed=1); m.sets+=A(m,N); g=m.space=Grid(m,[D,D],capacity=1); i=m.sets[0].df["unique_id"]; g.place_to_empty(i)
q=np.random.default_rng(0); perm=np.stack(np.unravel_index(q.permutation(D*D)[:N],(D,D)),1); pdf=pl.DataFrame(perm,schema=["dim_0","dim_1"],orient="row")
print("perf" if NEW else "main","| move_agents DataFrame",t(lambda:g.move_agents(i,pdf)),"| ndarray",t(lambda:g.move_agents(i,perm)),"| move_to_empty",t(lambda:g.move_to_empty(i)),
 "| neighborhood r=3",t(lambda:g.neighborhood(3,i) if NEW else g.get_neighborhood(3,agents=i)))
import examples.sugarscape_ig.backend_frames.model as mm, examples.sugarscape_ig.backend_frames.agents as ag
s=mm.Sugarscape(ag.AntsParallel,n_agents=20000,width=400,height=400,seed=42); s.step(); r=[]
for _ in range(5): a=time.perf_counter(); s.step(); r.append((time.perf_counter()-a)*1e3)
print("  Sugarscape 20k agents, 400x400, one step:",f"{st.median(r):.0f} ms")
