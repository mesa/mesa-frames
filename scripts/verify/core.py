import copy, sys, warnings, os
PRIME=os.environ.get("PRIME")
import polars as pl, numpy as np, mesa_frames
from mesa_frames import AgentSet, Model, Grid
warnings.filterwarnings("ignore")
print(mesa_frames.__file__, pl.__version__)
def t(name, f):
    try: print(f"{name:52}", f())
    except Exception as e: print(f"{name:52}", type(e).__name__, str(e)[:130].replace("\n"," "))
class S(AgentSet):
    def __init__(self, model, df):
        super().__init__(model); self += pl.DataFrame(df)
        self.log=[]; self.grid=None
    def step(self): pass
    def birth(self): self["w"] -= 1; self.add({"w":[100]*len(self)})
    def birth_first(self): self.add({"w":[100]*len(self)})
    def die(self): self["w"] -= 3; self.remove(self["w"]<=0)
    def die_plain(self): self.remove(self.df.filter(pl.col("w")<=3)["unique_id"])
    def note(self): self.log.append(1); self.count = getattr(self,"count",0)+1
    def mv(self): self.grid.move_agents(self["unique_id"], [[4,4]]*len(self))
def mk(df={"w":[1,2,3,4]}, seed=1, **g):
    m=Model(seed=seed); a=S(m,df); m.sets+=a
    if PRIME: a["w"]=a["w"]
    if g: m.space=Grid(m,**g)
    return m,a
def act(a): return sorted(a.active_agents["w"].to_list()), "all:", a.df["w"].to_list()
print("--1 selection")
def f():
    m,a=mk(); a.select(a["w"]>2); a.sort("w",ascending=False); return act(a)
t("select>2, sort desc (want 3,4)",f)
def f():
    m,a=mk(); a.select(pl.col("w")>2); a.sort("w",ascending=False); return act(a)
t("same, expr mask",f)
def f():
    bad=0
    for s in range(200):
        m,a=mk(seed=s); a.select(a["w"]>2); a.shuffle(); bad+= act(a)[0]!=[3,4]
    return f"{bad}/200 wrong"
t("select>2, shuffle",f)
def f():
    m,a=mk(); a.select(a["w"]>2); a.df=a.df.reverse(); return act(a)
t("select>2, df setter reversed",f)
def f():
    m,a=mk(); a.select(a["w"]>2); a.df=a.df.filter(pl.col("w")!=1); return act(a)
t("select>2, df setter filter one row",f)
def f():
    m,a=mk({"w":[1,2,3,4],"h":[0,0,0,0]}); a.select(a["w"]>2); a["active","w"]-=1; a["active","h"]+=1; return a.df["w"].to_list(), a.df["h"].to_list()
t("select, active w-=1, active h+=1",f)
def f():
    m,a=mk({"w":[1,2,3,4],"h":[0,0,0,0]}); a.select(a["w"]>2); a["h"]=5; return act(a)
t("select, set unrelated col on all",f)
def f():
    m,a=mk({"w":[1,2,3,4],"h":[0,0,0,0]}); a.select(a["w"]>2); a["active",["w","h"]]=0; return a.df["w"].to_list(), len(a.active_agents)
t("select, tuple multi col",f)
def f():
    m,a=mk(); a.select(a["w"]>2); a.do("step",mask=a["w"]<2); return act(a)
t("select>2, masked do no-op",f)
def f():
    m,a=mk(); a.select(); a.add({"w":[9]}); return act(a)
t("bare select, add",f)
print("--2 masked do")
for meth in ["birth","birth_first","die","die_plain"]:
    def f():
        m,a=mk(); a.do(meth,mask=a["w"]>2); return a.df["w"].to_list()
    t(f"do({meth}, w>2)",f)
def f():
    m,a=mk(); m.sets.do("birth",mask=a["w"]>2); return a.df["w"].to_list()
t("registry do birth",f)
def f():
    m,a=mk(); L=a.log; a.do("note",mask=a["w"]>2); return "outer list",L,"same obj",a.log is L, a.count
t("do(note)",f)
def f():
    m,a=mk(dimensions=[5,5]); m.space.place_agents(a,[[0,0],[0,1],[0,2],[0,3]]); a.grid=m.space
    a.do("mv",mask=a["w"]>2); return "same grid",a.grid is m.space, m.space.agents.rows()[2:][0][1:]
t("do(mv) with self.grid attribute",f)
print("--3 removal and space")
def f(how):
    m,a=mk(dimensions=[2,2],capacity=1); m.space.place_to_empty(a)
    how(m,a); r=(len(a),"on grid",len(m.space.agents),"empty",len(m.space.empty_cells),"ids",len(m.sets.ids)); 
    return r
t("a.remove(ids)",lambda:f(lambda m,a:a.remove(a["unique_id"][:2])))
t("a.discard(mask)",lambda:f(lambda m,a:a.discard(a["w"]<3)))
t("a -= ids",lambda:f(lambda m,a:a.__isub__(a["unique_id"][:2])))
t("sets.do(remove)",lambda:f(lambda m,a:m.sets.do("remove",a["unique_id"][:2])))
t("sets.remove(ids)",lambda:f(lambda m,a:m.sets.remove(a["unique_id"][:2])))
t("sets.discard(ids)",lambda:f(lambda m,a:m.sets.discard(a["unique_id"][:2])))
def f3():
    m,a=mk(dimensions=[2,2],capacity=1); m.space.place_to_empty(a); m.sets.remove(a); return len(m.space.agents), len(m.space.empty_cells)
t("sets.remove(set)",f3)
def f3():
    m,a=mk(dimensions=[2,2],capacity=1); m.space.place_to_empty(a); i=a["unique_id"][:2]; a.remove(i); m.space.remove_agents(i); return len(m.space.agents), len(m.space.empty_cells)
t("a.remove; then space.remove_agents",f3)
def f3():
    m,a=mk(dimensions=[2,2],capacity=1); m.space.place_to_empty(a); i=a["unique_id"][:2]; m.space.remove_agents(i); a.remove(i);  return len(m.space.agents), len(m.space.empty_cells)
t("space.remove_agents; then a.remove",f3)
def f3():
    m,a=mk(dimensions=[2,2],capacity=1); m.space.place_to_empty(a); a.remove(a["unique_id"][:2]); return len(m.space.get_neighbors(1,pos=[0,0],include_center=True)), a.pos.height
t("neighbors include dead (4 cells, 2 alive)",f3)
def f3():
    m,a=mk(dimensions=[2,2],capacity=1); m.space.place_to_empty(a); b=a.remove(a["unique_id"][:2],inplace=False); return len(b),len(a),len(m.space.agents)
t("remove inplace=False: live grid",f3)
def f3():
    m,a=mk(dimensions=[2,2],capacity=1); m.space.place_to_empty(a); b=a.do("die_plain",inplace=False); return "copy",len(b),"live",len(a),"grid",len(m.space.agents)
t("do(die,inplace=False): live grid",f3)
print("--4 set")
def f():
    m,a=mk({"w":[1,2,3],"e":[5,None,1]}); a[a["e"]>3,"w"]=100; return a.df.select("w","e").rows()
t("null in bool mask",f)
def f():
    m,a=mk({"w":[1,2,3],"e":[5,None,1]}); a[pl.col("e")>3,"w"]=100; return a.df.select("w","e").rows()
t("null in expr mask",f)
def f():
    m,a=mk({"w":[1,2,3],"e":[5,None,1]}); a.select(a["e"]>3); a["active","w"]=100; return a.df.select("w","e").rows(), len(a.active_agents),len(a.inactive_agents)
t("null in select mask",f)
def f():
    m,a=mk({"w":[1,2,3],"active":[True]*3}); a["active"]=False; return a.df.select("w","active").rows()
t("a['active']=False with column active",f)
def f():
    m,a=mk({"w":[1,2,3]}); a["active"]=False; return a.df.drop("unique_id").rows()
t("a['active']=False, no such column",f)
def f():
    m,a=mk({"w":[1,2,3],"active":[True]*3}); return a["active"].to_list()
t("read a['active']",f)
def f():
    m,a=mk({"w":[1,2,3],"active":[True]*3}); a.set("active",False); return a.df.select("w","active").rows()
t("a.set('active',False)",f)
def f():
    m,a=mk({"x":[1,2,3],"y":[4,5,6],"w":[0]*3}); a[["x","y"]]=pl.DataFrame({"x":[10,20,30],"y":[40,50,60]}); return a.df.select("x","y").rows()
t("a[['x','y']]=DataFrame",f)
def f():
    m,a=mk({"x":[1,2],"y":[4,5],"w":[0]*2}); a[["x","y"]]=pl.DataFrame({"x":[10,20],"y":[40,50]}); return a.df.select("x","y").rows()
t("same 2 rows x 2 cols",f)
def f():
    m,a=mk({"x":[1,2,3],"y":[4,5,6],"w":[0]*3}); a[["x","y"]]+=1; return a.df.select("x","y").rows()
t("a[['x','y']]+=1",f)
def f():
    m,a=mk(); i=a["unique_id"][0]; a[pl.Series([i,i]),"w"]=9; return a.df["w"].to_list(), a.df["unique_id"].n_unique()
t("duplicate ids mask",f)
def f():
    m,a=mk(); r=pl.Series(a["unique_id"].to_list()).sample(4,with_replacement=True,seed=1); a[r,"w"]+=1; return a.df["w"].to_list(), a.df["unique_id"].n_unique()
t("a[sampled receivers with repl.] += 1",f)
print("--6 birth and place")
class B(S):
    def step(self): 
        self.add({"w":[7]}); self.model.space.place_to_empty(self["unique_id"][-1:])
def f():
    m=Model(seed=1); a=B(m,{"w":[1,2]}); m.sets+=a; m.space=Grid(m,[5,5],capacity=1); m.space.place_to_empty(a); m.step(); return len(m.space.agents)
t("add + place in step()",f)
def f():
    m,a=mk(dimensions=[5,5],capacity=1); m.space.place_to_empty(a); a.add({"w":[1]}); m.space.place_to_empty(a["unique_id"][-1:]); return len(m.space.agents)
t("add + place outside do",f)
def f():
    m,a=mk(dimensions=[5,5],capacity=1); m.space.place_to_empty(a); m.sets.do("add",{"w":[1]}); m.space.place_to_empty(a["unique_id"][-1:]); return len(m.space.agents)
t("sets.do('add'), place",f)
print("--9 misc")
def f():
    m,a=mk(); a.w+=1; return "df",a.df["w"].to_list(),"a.w",a.w.to_list(), "instance attr", "w" in a.__dict__
t("a.w += 1",f)
def f():
    m,a=mk(); return a[a["w"]>2].shape
t("a[mask]",f)
def f():
    m,a=mk(); return a[pl.col("w")>2].shape
t("a[expr]",f)
def f():
    m,a=mk(); return a["active"]
t("a['active'] no column",f)
def f():
    m,a=mk(); return a[a["w"]>2,"w"].to_list(), a.get(None,mask=a["w"]>2).shape
t("a[mask,'w'] / get(None,mask)",f)
def f():
    m,a=mk(); c=copy.deepcopy(m); c.random.random(); x=c.sets[0].model is m; s=str(m.random.bit_generator.state); c.sets.do("shuffle"); return "sets.model is original",x, "original RNG moved",s!=str(m.random.bit_generator.state), "c.random is m.random", c.random is m.random
t("deepcopy(model)",f)
def f():
    m,a=mk(); c=copy.deepcopy(m); c.step(); return "orig steps",m.steps,"copy steps",c.steps
t("deepcopy(model).step()",f)
