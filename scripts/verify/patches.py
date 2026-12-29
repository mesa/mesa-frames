import copy, time, warnings, polars as pl, numpy as np; warnings.simplefilter("ignore")
from mesa_frames import *
def t(name,f):
    try: print(f"{name:50}",f())
    except Exception as e: print(f"{name:50}",type(e).__name__,str(e)[:110].replace("\n"," "))
class S(AgentSet):
    def __init__(s,m,d): super().__init__(m); s+=pl.DataFrame(d); s["w"]=s["w"]
    def step(s): pass
    def bump(s): s["active","w"]+=10
    def pick(s): s.select(s["w"]>3); s["active","w"]+=10
    def setshuf(s): s["w"]+=0; s.shuffle()
    def shuf(s): s.shuffle(); s["w"]+=10
    def srt(s): s.sort("w",ascending=False); s["w"]+=10
    def birthplace(s): n=len(s); s.add({"w":[7]*n}); s.model.space.place_to_empty(s["unique_id"][-n:])
    def die(s): s.remove(s["w"]>3)
    def diespace(s): d=s.df.filter(pl.col("w")>3)["unique_id"]; s.model.space.remove_agents(d); s.remove(d)
    def diespace2(s): d=s.df.filter(pl.col("w")>3)["unique_id"]; s.remove(d); s.model.space.remove_agents(d)
def mk(space=True,seed=1):
    m=Model(seed=seed); a=S(m,{"w":[1,2,3,4]}); m.sets+=a
    if space: m.space=Grid(m,[4,4],capacity=1); m.space.place_to_empty(a)
    return m,a
w=lambda a:a.df["w"].to_list()
def f():
    m,a=mk(); a.select(a["w"]>2); a.do("bump",mask=a["unique_id"][[3,0]]); return w(a),"want",[1,2,3,14]
t("do(bump active, ids mask in other order)",f)
def f():
    m,a=mk(); a.select(a["w"]>2); a.do("bump",mask=a["w"].is_in([1,4])); return w(a),"want",[1,2,3,14]
t("do(bump active, bool mask)",f)
for n in ("pick","shuf","setshuf","srt"):
    def f():
        m,a=mk(); a.do(n,mask=a["w"]>2); return w(a)
    t(f"do({n}, w>2)",f)
for n in ("birthplace","die","diespace","diespace2"):
    def f(**k):
        m,a=mk(); a.do(n,**({"mask":a["w"]>2} if k else {})); return w(a),"grid",len(m.space.agents),"cap ok",m.space.remaining_capacity==16-len(m.space.agents)
    t(f"do({n})",f); t(f"do({n}, w>2)",lambda:f(mask=1))
def f():
    m,a=mk(); m.sets.do("diespace2"); return len(a), len(m.space.agents)
t("sets.do(remove, then space.remove_agents)",f)
def f():
    m,a=mk(); d=a.do("die",mask=a["w"]>2,inplace=False); return "copy",len(d),"live",len(a),"grid",len(m.space.agents)
t("do(die,mask,inplace=False)",f)
def f():
    m,a=mk(); c=m.sets.do("die",inplace=False); return "live",len(a),"grid",len(m.space.agents)
t("sets.do(die,inplace=False)",f)
def f():
    m,a=mk(); a.copy(deep=True).remove(a["unique_id"][:2]); return "live",len(a),"grid",len(m.space.agents)
t("a.copy(deep).remove()",f)
def f():
    m,a=mk(); a.select(pl.lit(True)); return len(a.active_agents)
t("select(pl.lit(True))",f)
def f():
    m,a=mk(); a.select(pl.col("w").sum()>3); return len(a.active_agents)
t("select(aggregate expr)",f)
def f():
    m=Model(); a=S.__new__(S); AgentSet.__init__(a,m); a.select(pl.col("w")>0); a.add({"w":[1,0]}); return w(a.__class__ and a), len(a.active_agents)
t("empty set: select(expr), then add",f)
def f():
    m,a=mk(); a.select(pl.col("w")>2); a["w"]=[4,3,2,1]; return a.active_agents["w"].to_list()
t("select(expr>2), then w reversed (lazy: 4,3)",f)
def f():
    m,a=mk(); a.select(a["w"]>2); a.df=a.df.reverse(); return a.active_agents["w"].to_list()
t("df setter reversed (want 4,3)",f)
def f():
    m,a=mk(); a["s"]="S"; return a.df["s"].to_list()
t("a['s']='S'",f)
def f():
    m=Model(seed=1); a=S(m,{"w":list(range(1_000_000))}); m.sets+=a; m.space=Grid(m,[1000,1000]); p=pl.DataFrame({"dim_0":a["w"]//1000,"dim_1":a["w"]%1000}); m.space.place_agents(a,p); r=[]
    for _ in range(5): s=time.perf_counter(); m.space.move_agents(a,p); r.append(time.perf_counter()-s)
    q=[]
    for _ in range(5): s=time.perf_counter(); m.sets.ids; q.append(time.perf_counter()-s)
    z=[]
    for _ in range(5): s=time.perf_counter(); a["active","w"]+=1; z.append(time.perf_counter()-s)
    d=a["unique_id"][:1000]; m.space.remove_agents(d); s=time.perf_counter(); a.remove(d); y=time.perf_counter()-s
    return f"move {sorted(r)[2]*1e3:.0f}ms ids {sorted(q)[2]*1e6:.0f}us set {sorted(z)[2]*1e3:.0f}ms remove1000 {y*1e3:.0f}ms"
t("1M agents",f)
