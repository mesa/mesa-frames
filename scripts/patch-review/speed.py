"""Best of n for common operations, 200k agents."""
import warnings; warnings.simplefilter("ignore")
import time, numpy as np, polars as pl, mesa_frames as mf
from mesa_frames import AgentSet, Model, Grid
print(mf.__file__)
N=200_000
class A(AgentSet):
    def __init__(s,m,n): super().__init__(m); s.add({"w":np.arange(n)})
    def step(s): ...
    def bump(s): s["w"]+=1
m=Model(1); a=A(m,N); m.sets.add(a); rng=np.random.default_rng(1)
m.space=g=Grid(m,[700,700],capacity=20); g.place_agents(a,rng.integers(0,700,(N,2)))
t=Grid(m,[700,700],capacity=20,torus=True); t.place_agents(a,rng.integers(0,700,(N,2)))
def best(name,f,n=5):
    ts=[]
    for _ in range(n): s=time.perf_counter(); f(); ts.append(time.perf_counter()-s)
    print(f"{name:32}{1000*min(ts):9.2f} ms")
half=pl.Series(np.arange(N)%2==0)
best("select expr",lambda:a.select(pl.col("w")>5)); best("sort",lambda:a.sort("w")); best("shuffle",lambda:a.shuffle())
best("set active",lambda:a.__setitem__(("active","w"),a["active","w"]+1)); best("set all",lambda:a.__setitem__("w",1))
best("do",lambda:a.do("bump")); best("do masked",lambda:a.do("bump",mask=half)); best("ids",lambda:m.sets.ids)
best("df setter",lambda:setattr(a,"df",a.df.with_columns(pl.col("w")+1)))
p=rng.integers(0,700,(N,2)); best("move numpy",lambda:g.move_agents(a,p),3); best("move torus numpy",lambda:t.move_agents(a,p),3)
pd=pl.DataFrame(p,schema=["dim_0","dim_1"]); best("move df",lambda:g.move_agents(a,pd),3)
for k,q in (("",g),(" torus",t)): best("neighborhood r1"+k,lambda:q.get_neighborhood(1,agents=a),3)
r=rng.integers(1,5,N); best("neighborhood radius list",lambda:g.get_neighborhood(r,agents=a),2)
best("add+remove 100",lambda:(a.add({"w":[1]*100}),a.remove(a["unique_id"][-100:]))); best("move_to_available 1000",lambda:g.move_to_available(a["unique_id"][:1000]),3)
