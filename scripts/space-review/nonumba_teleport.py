"""Branch, von Neumann grid, numba absent or disabled, nothing forced."""
import numpy as np, polars as pl, warnings; warnings.simplefilter("ignore")
from mesa_frames import Model, AgentSet, Grid
class A(AgentSet):
    def step(s): pass
bad=0
for seed in range(20):
    m=Model(seed=seed); a=A(m); a.add(pl.DataFrame({"w":range(20)})); m.sets+=a; g=m.space=Grid(m,[30,30],capacity=1,neighborhood_type="von_neumann"); i=a.df["unique_id"]
    d=np.indices((30,30)).reshape(2,-1); g.cells.update(pl.DataFrame({"dim_0":d[0],"dim_1":d[1],"sugar":np.random.default_rng(seed).random(900)}))
    g.place_to_empty(i); b0=g.agents; g.move_to_best(i,1); b=b0.join(g.agents,on="agent_id",suffix="_n")
    bad+=b.filter(((pl.col("dim_0")-pl.col("dim_0_n")).abs()+(pl.col("dim_1")-pl.col("dim_1_n")).abs())>1).height
print("path",g._explain_move_to_best_path(radius=1,property="sugar",include_center=True)["reasons"],"| moved further than radius 1:",bad,"of 400")
