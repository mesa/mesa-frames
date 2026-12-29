import polars as pl, traceback
from mesa_frames import AgentSet, Grid, Model
class A(AgentSet):
    def step(self): pass
def mk(cap):
    m=Model(1); m.space=Grid(m,(9,7),capacity=cap); s=A(m); s+=pl.DataFrame({"x":[0]*10}); m.sets+=s; return m
for cap in (None,2):
    for f in ("place_to_empty","place_to_available","move_to_empty","move_to_available"):
        m=mk(cap)
        try:
            if f.startswith("move"): m.space.place_agents(m.sets, [[i%9,i%7] for i in range(10)])
            getattr(m.space,f)(m.sets); print(cap,f,"ok",m.space.agents.height)
        except Exception as e: print(cap,f,type(e).__name__,str(e)[:120], traceback.extract_tb(e.__traceback__)[-1][:3])
    for f in ("random_pos","sample_cells"):
        try: print(cap,f,getattr(mk(cap).space,f)(5).height)
        except Exception as e: print(cap,f,type(e).__name__,str(e)[:120], traceback.extract_tb(e.__traceback__)[-1][:3])
