import warnings, polars as pl; warnings.simplefilter("ignore")
from mesa_frames import *
def t(name,f):
    try: print(f"{name:45}",f())
    except Exception as e: print(f"{name:45}",type(e).__name__,str(e)[:140].replace("\n"," "))
# getting-started 'step' without select; eager=True added
class G(AgentSet):
    def __init__(s,n,m): super().__init__(m); s+=pl.DataFrame({"wealth":pl.ones(n,eager=True)})
    def step(s):
        g=s.wealth>0; r=s.df.sample(n=len(s.active_agents),with_replacement=True); s[g,"wealth"]-=1
        w=r.group_by("unique_id").len(); s[w["unique_id"],"wealth"]+=w["len"]
def f():
    m=Model(seed=1); a=G(100,m); m.sets+=a; o=[]
    for _ in range(6): m.step(); o.append(a.df["wealth"].sum())
    return o
t("getting-started MoneyAgents total wealth",f)
t("literal pl.ones(n)",lambda:pl.DataFrame({"wealth":pl.ones(3)}))
class W(Model):
    def __init__(s,w,h): super().__init__(); s.space=Grid(s,(w,h)); s.sets+=AgentSet(100,s); s.space.place_to_empty(s.sets)
t("user guide GridWorld verbatim",lambda:W(10,10))
class W2(Model):
    def __init__(s,w,h,**k): super().__init__(); s.space=Grid(s,(w,h),**k); s.sets+=G(100,s); s.space.place_to_empty(s.sets)
t("GridWorld with a working set",lambda:W2(10,10)); t("  + capacity=1",lambda:len(W2(10,10,capacity=1).space.agents)); t("  dims as list",lambda:W2.__init__)
m=Model(); m.sets+=G(3,m)
for n,r in {"set-level lambda s: s.df['wealth']":lambda s:s.df["wealth"],"set-level lambda s: s['wealth']":lambda s:s["wealth"]}.items():
    def f():
        d=DataCollector(model=m,agent_reporters={"w":r}); d.collect(); return d.data["agent"].shape
    t("collector "+n,f)
