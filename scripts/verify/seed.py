import hashlib, polars as pl, warnings; warnings.simplefilter("ignore")
from mesa_frames import AgentSet, Model, Grid
def h(x): return hashlib.md5(repr(x).encode()).hexdigest()[:8]
class M(AgentSet):
    def __init__(s,n,model):
        super().__init__(model); s+=pl.DataFrame({"wealth": pl.ones(n,eager=True)})
    def step(s):
        s.select(s.wealth>0); o=s.df.sample(n=len(s.active_agents),with_replacement=True)
        s["active","wealth"]-=1; w=o.group_by("unique_id").len(); s[w,"wealth"]+=w["len"]
class R(M):
    def step(s):
        s.select(s.wealth>0); o=s.df.sample(n=len(s.active_agents),with_replacement=True,seed=int(s.random.integers(2**31-1)))
        s["active","wealth"]-=1; w=o.group_by("unique_id").len(); s[w,"wealth"]+=w["len"]
def run(c):
    m=Model(seed=42); a=c(1000,m); m.sets+=a
    for _ in range(20): m.step()
    return h(a.df["wealth"].to_list())
m=Model(seed=42); a=M(100,m); m.sets+=a; i=h(a["unique_id"].to_list()); a.shuffle(); s=h(a["unique_id"].to_list()); a.select(n=10); n=h(a.active_agents["unique_id"].to_list())
m.space=Grid(m,[20,20],capacity=1); m.space.place_to_empty(a)
print("ids",i,"shuffle",s,"select(n)",n,"place",h(m.space.agents.rows()),"README",run(M),"README+seed",run(R))
