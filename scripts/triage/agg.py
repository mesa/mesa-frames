import polars as pl
from mesa_frames import AgentSet, Model, DataCollector
class S(AgentSet):
    def step(self): pass
def run(n1,n2,rep):
    m=Model(1)
    for n in (n1,n2):
        if n: s=S(m); s["w"]=pl.Series(range(n)); m.sets+=s
    d=DataCollector(m,agent_reporters=rep); d.collect(); return d.data["agent"].shape, d.data["agent"].columns
for n,a in {"one set":(4,0,{"w":"w"}),"equal sets":(4,4,{"w":"w"}),"4 and 2":(4,2,{"w":"w"}),"mean over registry":(4,0,{"m":lambda sets: pl.Series([sets["S"]["w"].mean()])})}.items():
    try: print(f"{n:20}",run(*a))
    except Exception as e: print(f"{n:20} RAISES {type(e).__name__}: {str(e).splitlines()[0][:120]}")
