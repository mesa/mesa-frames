import warnings; warnings.simplefilter("ignore")
import polars as pl
from mesa_frames import AgentSetPolars, ModelDF
class A(AgentSetPolars):
    def step(self): pass
a=A(ModelDF()); a+=pl.DataFrame({"unique_id":[0,1],"w":[1,2]}); a+=pl.DataFrame({"unique_id":[2,3],"w":[3,4]})
print("add twice ok", len(a))
a.select(a["w"]>2); a["active","w"]-=1; a["active","w"]-=1; print("active-=1 twice", a.get("w").to_list())
a.sort("w",ascending=False); print("active after sort", a.active_agents["w"].to_list(), "of", a.get("w").to_list())
