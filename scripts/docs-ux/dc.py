import os, time, sys, warnings, logging, polars as pl
warnings.simplefilter("always")
from mesa_frames import *
class P(AgentSet):
    def __init__(s,m): super().__init__(m); s.add(pl.DataFrame({'x':[1,2]}))
    def step(s): pass
def mk(**k):
    m=Model(1); m.sets+=P(m); m.dc=DataCollector(m,model_reporters={"n":lambda m:len(m.sets["P"])},agent_reporters={"x":"x"},**k); return m
print("--- csv into a folder that does not exist")
m=mk(storage="csv",storage_uri="./no_such_dir"); m.step(); m.dc.collect(); m.dc.flush(); time.sleep(1); print("folder exists:",os.path.exists("no_such_dir"),"| still in memory:",m.dc.data["model"].height)
print("--- csv folder exists, list right after flush")
os.makedirs("okdir",exist_ok=True); [os.remove("okdir/"+f) for f in os.listdir("okdir")]
m=mk(storage="csv",storage_uri="./okdir"); m.step(); m.dc.collect(); m.dc.flush(); print("immediately:",os.listdir("okdir")); time.sleep(1); print("1 s later:",sorted(os.listdir("okdir")))
print("--- change trigger after construction (tutorial)")
m=mk(trigger=lambda m:m.steps%2==0); m.dc.trigger=lambda m:m._steps%3==0
for _ in range(9): m.step(); m.dc.conditional_collect()
print("steps collected:",m.dc.data["model"]["step"].to_list(),"expected [3, 6, 9]")
print("--- agent_reporters='x' (API ref)")
try:
    m=Model(1); m.sets+=P(m); d=DataCollector(m,agent_reporters='x'); d.collect(); print(d.data)
except Exception as e: print(type(e).__name__,e)
print("--- missing model= (API ref)")
try: DataCollector(model_reporters={})
except Exception as e: print(type(e).__name__,e)
print("--- agent data columns:", mk() and (lambda m:(m.dc.collect(),m.dc.data["agent"])[1])(mk()).columns)
