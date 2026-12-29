import polars as pl
from mesa_frames import AgentSet, Model
class A(AgentSet):
    def step(self): pass
a=A(Model(1)); a+=pl.DataFrame({"x":[1,2,3]})
for l,f in {"space without space":lambda:a.space,"add with unique_id":lambda:a.add(pl.DataFrame({"unique_id":[1],"x":[1]})),"do unknown":lambda:a.do("nope"),"pl.ones(n) not eager":lambda:a.add(pl.DataFrame({"x":pl.ones(3)})),"model.sets missing":lambda:a.model.sets["Nope"],"model.agents":lambda:a.model.agents,"steps w/o super().step":lambda:a.model.run_model,"Model(rng=1)":lambda:Model(rng=1),"model.time":lambda:a.model.time}.items():
    try: print(l,"->",str(f())[:80])
    except Exception as e: print(l,"->",type(e).__name__,str(e)[:200])
