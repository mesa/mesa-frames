import numpy as np, polars as pl
from mesa_frames import Model, AgentSet, Grid
class A(AgentSet):
    def step(s): pass
for seed in range(4):
    m=Model(seed=seed); a=A(m); a.add(pl.DataFrame({"w":[1,2]})); m.sets+=a; g=Grid(m,[5,5],torus=True); i=a.df["unique_id"]; g.place_agents(i,[[1,1],[3,3]])
    p=np.array([[-1,0],[5,7]]); g.move_agents(i,p); print(p.tolist(),end=" ")
