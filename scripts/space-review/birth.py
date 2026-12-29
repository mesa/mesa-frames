import warnings; warnings.simplefilter("ignore")
import numpy as np, polars as pl, mesa_frames
from mesa_frames import Model, AgentSet, Grid
class A(AgentSet):
    def step(s): pass
m=Model(seed=1); s=A(m); s.add(pl.DataFrame({"w":[1,2]})) ; m.sets+=s
s=m.sets[0]; s._mask=pl.Series([True]*len(s)) if len(getattr(s,"_mask",[1,2]))!=2 else s._mask  # only sidesteps the separate mask bug of PR 212
m.space=Grid(m,[5,5],capacity=1); m.space.place_to_empty(m.sets)
s.add(pl.DataFrame({"w":[3]})); new=s.df["unique_id"][-1:]
print("agents in set",len(s),"| ids known to registry",len(m.sets.ids),"| same object",s is m.sets[0])
for name,f in (("place_to_empty(new)",lambda:m.space.place_to_empty(new)),("place_agents(new)",lambda:m.space.place_agents(new,[[0,0]])),("place_agents(set)",lambda:m.space.move_to_empty(s))):
    try: f(); print(" ",name,"ok")
    except Exception as e: print(" ",name,type(e).__name__,e)
