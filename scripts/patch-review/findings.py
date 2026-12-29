"""The reproducers quoted in the report."""
import warnings; warnings.simplefilter("ignore")
import polars as pl, mesa_frames as mf
from mesa_frames import AgentSet, Model, Grid
def tr(n,f):
    try: r=f()
    except Exception as e: r=type(e).__name__+": "+str(e).splitlines()[0]
    print(f"{n}: {r}")
class A(AgentSet):
    def __init__(s,m): super().__init__(m); s.add({"w":[1,2,3,4]})
    def step(s): ...
    def share(s): s["share"]=s["w"]/s.model.sets["A"]["w"].sum()
    def seen(s):
        near=s.model.space.get_neighbors(1,agents=s)
        s.model.result=near.join(s.model.sets["A"].df,left_on="agent_id",right_on="unique_id")["w"].sort().to_list()
    def eat(s): s.model.sets["A"].remove(s.model.prey)
def mk(**k):
    m=Model(1); a=A(m); m.sets.add(a); m.space=Grid(m,[3,3],**k); m.space.place_agents(a,[[0,0],[0,1],[0,2],[1,0]]); return m,a
print(mf.__file__)
m,a=mk(); a.do("share",mask=a["w"]>2); print("1 share of total wealth:",a["share"].to_list())
m,a=mk(); a.do("seen",mask=a["w"]>2); print("1 wealth of the neighbours of agents 3 and 4:",m.result)
m,a=mk(); m.prey=a["unique_id"][:1]; tr("1 remove an agent outside the mask",lambda:(a.do("eat",mask=a["w"]>2),a["w"].to_list())[1])
m,a=mk(capacity=1); i=a["unique_id"]; tr("2 swap",lambda:(m.space.swap_agents(i[[0,0]],i[[1,2]]),m.space.agents.with_columns(pl.col("agent_id").replace_strict(i,[0,1,2,3])).rows())[1])
m,a=mk(); a.select(filter_func=lambda s:pl.col("w")>2); tr("3 active",lambda:a.active_agents["w"].to_list()); tr("3 sort",lambda:(a.sort("w"),a.active_agents["w"].to_list())[1])
m,a=mk(); a.df=a.df.filter(pl.col("w")>2); print("4 agents:",len(a),"on the grid:",len(m.space.agents))
m,a=mk(); tr("5 do shuffle/sort with a mask that covers all",lambda:a.do("sort","w",ascending=False,mask=a["w"]>0)["w"].to_list())
m,a=mk(); a["v"]=[5,6,7,8]; tr("6 one column under another name",lambda:(a.__setitem__(["w"],a.df.select("v")),a["w"].to_list())[1])
