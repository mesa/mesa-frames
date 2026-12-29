"""Agents teleport on the branch's 'df' path (used for hexagonal grids, and without numba)."""
import numpy as np, polars as pl, warnings; warnings.simplefilter("ignore")
from mesa_frames import Model, AgentSet, Grid
class A(AgentSet):
    def __init__(s,m,n): super().__init__(m); s.add(pl.DataFrame({"w":np.arange(n)}))
    def step(s): pass
tot=bad=0
for seed in range(20):
    m=Model(seed=seed); m.sets+=A(m,20); g=m.space=Grid(m,[30,30],capacity=1,neighborhood_type="hexagonal"); i=m.sets[0].df["unique_id"]
    d=np.indices((30,30)).reshape(2,-1); g.cells.update(pl.DataFrame({"dim_0":d[0],"dim_1":d[1],"sugar":np.random.default_rng(seed).random(900)}))
    g.place_to_empty(i); a=g.agents; g.move_to_best(i,1); b=a.join(g.agents,on="agent_id",suffix="_n")
    far=b.filter(((pl.col("dim_0")-pl.col("dim_0_n")).abs()>1)|((pl.col("dim_1")-pl.col("dim_1_n")).abs()>1)); tot+=20; bad+=len(far)
    if seed==0: print("path:",g._explain_move_to_best_path(radius=1,property="sugar",include_center=True)); print(far.head(3))
print("hexagonal, radius 1:",bad,"of",tot,"agents moved further than 1 cell")
