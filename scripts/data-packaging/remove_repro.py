import polars as pl
from mesa_frames import Model, AgentSet
class A(AgentSet):
    def step(self): pass
for how in ("add", "iadd", "add then select('all')"):
    m = Model(); a = A(m); df = pl.DataFrame({"w": [1, 2, 3]})
    if how == "iadd": a += df
    else: a.add(df)
    if "select" in how: a.select("all")
    try: a.remove(a["unique_id"][0]); print(how, "-> ok", len(a))
    except Exception as e: print(how, "->", type(e).__name__, str(e).splitlines()[0])
