import warnings; warnings.simplefilter("ignore")
import numpy as np, polars as pl, mesa_frames, collections
from mesa_frames import Model, AgentSet, Grid
print(mesa_frames.__file__, pl.__version__)
class A(AgentSet):
    def __init__(s,m,n): super().__init__(m); s.add(pl.DataFrame({"w":np.arange(n)}))
    def step(s): pass
def mk(n,dims=(5,5),seed=1,**k):
    m=Model(seed=seed); m.sets+=A(m,n); g=m.space=Grid(m,list(dims),**k); return m,g,m.sets[0].df["unique_id"]
def P(n,f):
    print("##",n)
    try: f()
    except Exception as e: print("  RAISED",type(e).__name__,str(e).splitlines()[0][:200])
def birth():
    m,g,i=mk(2,capacity=1); s=m.sets[0]; s.add(pl.DataFrame({"w":[9]})); new=m.sets[0].df["unique_id"][-1:]; print("  set",len(m.sets[0]),"registry ids",len(m.sets.ids)); g.place_agents(new,[[0,0]]); print("  placed",len(g.agents))
P("agents born after registration",birth)
def empty2():
    out=collections.Counter()
    for sd in range(50):
        m,g,i=mk(6,capacity=2,seed=sd); g.place_to_empty(i); out[g.agents.select("dim_0","dim_1").n_unique()]+=1
    print("  6 agents, capacity 2, 5x5: distinct cells ->",dict(out))
P("place_to_empty with capacity 2",empty2)
def mte():
    m,g,i=mk(1,(1,2),capacity=1); g.place_agents(i,[[0,0]]); print("  before",g.agents.rows()[0][1:]); g.move_to_empty(i); print("  after",g.agents.rows()[0][1:])
P("move_to_empty never stays",mte)
def seed():
    r=[]
    for _ in range(2):
        m,g,i=mk(10,capacity=1,seed=7); g.place_to_empty(i); r.append((g.agents.rows(),g.random_agents(3).rows(),g.sample_cells(3).rows()))
    print("  reproducible:",r[0]==r[1])
P("seeding",seed)
def dup():
    m,g,i=mk(2,capacity=2); g.place_agents([i[0],i[0]],[[0,0],[1,1]]); print("  agents table",[(1 if r[0]==i[1] else 0,*r[1:]) for r in g.agents.rows()],"remaining",g.remaining_capacity)
P("place same id twice in one call",dup)
def single():
    m,g,i=mk(1); print("  ",g.get_neighborhood(1,pos=(2,2)).height, g.get_neighborhood(1,pos=np.array([2,2])).height)
    print("  radius 0:",g.get_neighborhood(0,pos=[2,2]).height, g.get_neighborhood(0,pos=[2,2],include_center=True).height)
P("single pos forms, radius 0",single)
def rlist0():
    m,g,i=mk(2); print("  radius [0,1] centre included:",g.get_neighborhood([0,1],pos=[[1,1],[2,2]],include_center=True).group_by("dim_0_center").len().rows())
P("radius list with 0",rlist0)
def cellscap():
    m,g,i=mk(2,capacity=1); g.set_cells(pl.DataFrame({"dim_0":[0],"dim_1":[0],"s":[1]})); print("  cells df capacity for cell of capacity-1 grid:",g.cells["capacity"].to_list())
P("cells table capacity column",cellscap)
def cellspart():
    m,g,i=mk(2,capacity=1); g.place_agents(i,[[0,0],[1,1]]); print("  grid 5x5, 2 agents, no properties: len(cells) =",len(g.cells),"; g[[0,0]] rows =",len(g[[0,0]]))
P("cells without properties",cellspart)
