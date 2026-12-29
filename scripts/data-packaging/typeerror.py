import polars as pl
from mesa_frames import Model, AgentSet, DataCollector
class A(AgentSet):
    def __init__(s, m): super().__init__(m); s += pl.DataFrame({"w": [1]})
    def step(self): pass
m = Model(); m.sets.add(A(m)); calls = []
def rep(sets): calls.append(type(sets).__name__); return sets["A"]["w"] + len(5)
try: DataCollector(m, agent_reporters={"w": rep}).collect()
except Exception as e: print(calls, type(e).__name__, str(e).splitlines()[0])
