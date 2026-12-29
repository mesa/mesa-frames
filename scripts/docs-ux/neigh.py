"""Compare Grid.get_neighbors / get_neighborhood with brute force."""
import polars as pl, itertools
from mesa_frames import AgentSet, Grid, Model
class A(AgentSet):
    def step(self): pass
def run(torus,cap,ntype,n=60,seed=3,r=1):
    m=Model(seed); m.space=Grid(m,(9,7),torus=torus,capacity=cap,neighborhood_type=ntype)
    s=A(m); s+=pl.DataFrame({"x":[0]*n}); m.sets+=s; s=m.sets["A"]
    (m.space.place_to_empty if cap==1 else m.space.place_to_available)(m.sets)
    pos={a:(x,y) for a,x,y in m.space.agents.select("agent_id","dim_0","dim_1").iter_rows()}
    foc=s.df["unique_id"][:10]
    def nbs(p):
        out=set()
        for dx,dy in itertools.product(range(-r,r+1),repeat=2):
            if (dx,dy)==(0,0) or (ntype=="von_neumann" and dx and dy): continue
            q=(p[0]+dx,p[1]+dy)
            if torus: q=(q[0]%9,q[1]%7)
            elif not(0<=q[0]<9 and 0<=q[1]<7): continue
            out.add(q)
        return out
    exp={}
    for f in foc:
        for a,p in pos.items():
            if p in nbs(pos[f]): exp[a]=exp.get(a,0)+1
    nb=m.space.get_neighbors(radius=r,agents=foc)
    got=dict(nb.group_by("agent_id").len().iter_rows())
    nh=m.space.get_neighborhood(radius=r,agents=foc)
    e2=sum(len(nbs(pos[f])) for f in foc)
    print(torus,cap,ntype,"| neighbors counts equal:",got==exp,"same set:",set(got)==set(exp),"rows",nb.height,"expected",sum(exp.values()),"| neighborhood rows",nh.height,"expected",e2, nh.columns)
for torus in (False,True):
    for cap in (1,None,2):
        for nt in ("moore","von_neumann"): 
            try: run(torus,cap,nt, n=40)
            except Exception as e: print(torus,cap,nt,type(e).__name__,str(e)[:200])
