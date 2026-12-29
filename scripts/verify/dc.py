import os, sys, time, tempfile, warnings, polars as pl; warnings.simplefilter("ignore")
from mesa_frames import *
def t(name,f):
    try: print(f"{name:45}",f(),flush=True)
    except Exception as e: print(f"{name:45}",type(e).__name__,str(e)[:130].replace("\n"," "),flush=True)
class A(AgentSet):
    def __init__(s,m,n): super().__init__(m); s+=pl.DataFrame({"wealth":[1]*n})
    def step(s): pass
class B(A): pass
def mk(*n,seed=1,**k):
    m=Model(seed=seed)
    for c,x in zip((A,B),n): m.sets+=c(m,x)
    m.dc=DataCollector(model=m,**({"model_reporters":{"n":lambda m:len(m.sets)}}|k)); return m
d=tempfile.mkdtemp()
def f():
    m=mk(2); m.dc.collect(); m.dc.flush(); time.sleep(.3); return m.dc.data["model"].shape
t("memory storage: collect, flush",f)
def f():
    m=mk(2,reset_memory=False); m.dc.collect(); m.dc.flush(); time.sleep(.3); return m.dc.data["model"].shape
t("memory, reset_memory=False",f)
def f(st):
    p=d+"/nodir_"+st; m=mk(2,storage=st,storage_uri=p); m.dc.collect(); m.dc.flush(); time.sleep(.5); return os.path.exists(p), m.dc.data["model"].shape
t("csv, missing folder",lambda:f("csv")); t("parquet, missing folder",lambda:f("parquet"))
def f():
    m=mk(2,storage="csv",storage_uri=d); m.dc.collect(); m.dc.flush(); a=len(os.listdir(d)); time.sleep(.5); return a,os.listdir(d)
t("csv ok: files straight after flush / later",f)
def f(*n):
    m=mk(*n,agent_reporters={"w":"wealth"}); m.dc.collect(); return m.dc.data["agent"].rows()
t("agent reporter, sets 2+2",lambda:f(2,2)); t("agent reporter, sets 3+2",lambda:f(3,2))
def f():
    m=mk(3,2,agent_reporters={"w":lambda s: s.df["wealth"]} ); m.dc.collect(); return m.dc.data["agent"].shape
t("callable, sets 3+2",f)
def f(vals,which="model"):
    it=iter(vals); m=mk(2,model_reporters={"x":lambda m:next(it)}); 
    for _ in vals: m.dc.collect()
    return m.dc.data["model"]["x"].to_list()
t("reporter 0 then 0.5",lambda:f([0,.5])); t("reporter None then 1.0",lambda:f([None,1.0])); t("reporter mean of empty set (None) later",lambda:f([1.0,None]))
def f():
    m=mk(2,agent_reporters={"w":"wealth"}); m.dc.collect(); m.sets[0]["wealth"]=m.sets[0]["wealth"]*.5; m.dc.collect(); return m.dc.data["agent"].shape
t("agent column int -> float",f)
def f():
    e=tempfile.mkdtemp()
    for s in (1,2):
        m=mk(2,seed=s,storage="csv",storage_uri=e); m.dc.collect(); m.dc.flush(); time.sleep(.4)
    return os.listdir(e), pl.read_csv(e+"/model_step0_batch0.csv")["seed"].to_list()
t("two runs, same folder",f)
# user guide example, verbatim shape
def f():
    os.chdir(tempfile.mkdtemp())
    m=mk(5,storage="csv",storage_uri="./data",trigger=lambda m:m.steps%2==0)
    for _ in range(4): m.step(); m.dc.conditional_collect(); m.dc.flush()
    time.sleep(.5); return os.path.exists("data"), m.dc.data["model"].shape
t("user guide loop (./data)",f)
