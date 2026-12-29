import polars as pl, warnings
warnings.simplefilter("ignore")
from mesa_frames import AgentSet, Grid, Model
class Sheep(AgentSet):
    def step(self): pass
def mk():
    m=Model(1); m.space=Grid(m,(10,10),capacity=4); s=Sheep(m); s+=pl.DataFrame({"energy":[5]*20}); m.sets+=s; m.space.place_to_empty(m.sets); return m
def t(l,f):
    m=mk(); s=m.sets["Sheep"]; s.select()  # select() = workaround for #212 on main
    before=s.df["unique_id"]; s.add(pl.DataFrame({"energy":[1]*3})); new=s.df["unique_id"][-3:]
    try: f(m,s); m.space.place_agents(new,[[1,1],[2,2],[3,3]]); print(l,"-> placed", m.space.agents.height)
    except Exception as e: print(l,"->",type(e).__name__,str(e)[:150])
t("no workaround", lambda m,s: None)
t("after sets.do('step')", lambda m,s: m.sets.do("step"))
def setitem(m,s): m.sets["Sheep"]=s
t("sets['Sheep']=s", setitem)
t("replace", lambda m,s: m.sets.replace({"Sheep":s}))
def rr(m,s): m.sets.remove("Sheep"); m.sets.add(s)
t("remove+add set", rr)
m=mk(); s=m.sets["Sheep"]; s.select(); dead=s.df["unique_id"][:5]; s.remove(dead)
print("dead still on the grid:", m.space.agents["agent_id"].is_in(dead.implode()).sum(), "registry ids:", len(m.sets.ids), "len(sets['Sheep']):", len(s))
dc=m.space.agents.filter(pl.col("agent_id").is_in(dead.implode()))[0]; nb=m.space.get_neighbors(radius=1,pos=dc.select("dim_0","dim_1"),include_center=True); print("get_neighbors returns a dead agent:", dead.is_in(nb["agent_id"].implode()).any())
m=mk(); s=m.sets["Sheep"]; s.select(); dead=s.df["unique_id"][:5]; m.space.remove_agents(dead); s.remove(dead); print("space.remove_agents first, then set.remove -> on grid:", m.space.agents.height, "capacity", m.space.remaining_capacity)
m=mk(); s=m.sets["Sheep"]; 
try: s.remove(s.df["unique_id"][:5]); print("remove without select() ok", len(s))
except Exception as e: print("remove without a prior select():",type(e).__name__,e)
