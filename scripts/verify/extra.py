import warnings, copy, polars as pl; warnings.simplefilter("ignore")
from mesa_frames import *
class S(AgentSet):
    def __init__(s,m,d): super().__init__(m); s+=pl.DataFrame(d)
    def step(s): pass
m=Model(seed=1); a=S(m,{"w":[0]*3}); m.sets+=a; m.space=Grid(m,[10,10],torus=True); m.space.place_agents(a,[[5,5],[5,6],[5,7]])
d=m.space.get_neighborhood(1,agents=a).join(m.space.agents,on=["dim_0","dim_1"])
print("torus, agents in a row: neighbour count per agent (want 1,2,1):", dict((r[0],r[1]) for r in d.group_by("dim_1_center").len().sort("dim_1_center").rows()))
print("get_neighbors rows torus", len(m.space.get_neighbors(1,agents=a)), "cols", m.space.get_neighbors(1,agents=a).columns)
m=Model(seed=1); a=S(m,{"w":[0]*3}); m.sets+=a; m.space=Grid(m,[10,10]); m.space.place_agents(a,[[5,5],[5,6],[5,7]])
print("get_neighbors rows no torus", len(m.space.get_neighbors(1,agents=a)))
# deepcopy with a run: does running the copy change the original run?
def run(deep):
    m=Model(seed=3); a=S(m,{"w":list(range(50))}); m.sets+=a
    if deep: c=copy.deepcopy(m); c.sets[0].shuffle()
    a.shuffle(); return a["w"].to_list()[:6]
print("orig after shuffling a deepcopy", run(1), "without", run(0))
