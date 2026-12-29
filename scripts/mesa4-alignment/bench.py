import stubs, sys, time, numpy as np, polars as pl, mesa, mesa_frames as mf
from mesa.experimental.data_collection import AgentColumn
class C(mesa.Agent):
    w=AgentColumn(float,default=1.0); inc=AgentColumn(float,default=0.1)
class O(mesa.Agent):
    def __init__(s,m): super().__init__(m); s.w=1.0; s.inc=.1
class F(mf.AgentSet):
    def __init__(s,m,n): super().__init__(m); s+=pl.DataFrame({"w":np.ones(n),"inc":np.full(n,.1)})
    def step(s): s.df=s.df.with_columns(w=pl.col("w")*1.01+pl.col("inc"))
def t(f,k=5):
    b=[]
    for _ in range(k): a=time.perf_counter(); f(); b.append(time.perf_counter()-a)
    return min(b)*1e3
def loop(ags):
    for x in ags: x.w=x.w*1.01+x.inc
for n in (10_000,100_000,1_000_000):
    a=time.perf_counter(); mo=mesa.Model(rng=1); O.create_agents(mo,n); co=(time.perf_counter()-a)*1e3
    a=time.perf_counter(); mc=mesa.Model(rng=1); C.create_agents(mc,n); cc=(time.perf_counter()-a)*1e3; tb=mc.agent_tables[C]
    a=time.perf_counter(); m=mf.Model(1); f=F(m,n); m.sets+=f; cf=(time.perf_counter()-a)*1e3
    print(f"n={n:>9} create ms: objects {co:.0f}, AgentColumn {cc:.0f}, mesa-frames {cf:.1f} | bulk update ms: objects {t(lambda:loop(mo.agents),3):.1f}, AgentColumn {t(lambda:tb.update(lambda q:{'w':q['w']*1.01+q['inc']})):.2f}, mesa-frames {t(f.step):.2f}")
