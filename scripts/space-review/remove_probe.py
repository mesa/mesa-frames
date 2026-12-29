import warnings; warnings.simplefilter("ignore")
import numpy as np, polars as pl, mesa_frames
from mesa_frames import Model, AgentSet, Grid
print(mesa_frames.__file__, pl.__version__)
class A(AgentSet):
    def __init__(s,m,n): super().__init__(m); s.add(pl.DataFrame({"w":np.arange(n)}))
    def step(s): pass
def run(how):
    m=Model(seed=1); m.sets+=A(m,2); g=m.space=Grid(m,[3,3],capacity=1); s=m.sets[0]; i=s.df["unique_id"]
    g.place_agents(i,[[0,0],[1,1]])
    how(s,i)
    print(" set has",len(s),"| space has",len(g.agents),"| remaining capacity",g.remaining_capacity,"| neighbours of [0,1]:",g.get_neighbors(1,pos=[0,1]).height)
    try: g.remove_agents(i[:1]); print(" remove_agents ok")
    except Exception as e: print(" space.remove_agents:",type(e).__name__,e)
    try: g.place_agents(i[1:],[[0,0]]); print(" moved #1 to the cell of the dead agent -> cap",g._cells_capacity[0,0])
    except Exception as e: print(type(e).__name__,e)
for n,h in (("remove(ids)",lambda s,i:s.remove(i[:1])),("remove(expr)",lambda s,i:s.remove(pl.col("w")==0)),("discard(ids)",lambda s,i:s.discard(i[:1]))):
    print(n)
    try: run(h)
    except Exception as e: print("  ",type(e).__name__,str(e)[:150])
