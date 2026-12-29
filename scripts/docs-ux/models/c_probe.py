"""(c) step by step probes for births, deaths and several types."""
import polars as pl, traceback, warnings
from mesa_frames import AgentSet, Grid, Model
class Sheep(AgentSet):
    def step(self): pass
class Wolves(AgentSet):
    def step(self): pass
def t(label,f):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try: r=f(); print(f"{label}: {r}")
        except BaseException as e: print(f"{label}: {type(e).__name__}: {str(e)[:260]}")
        for x in w[:2]: print("   warning:",x.category.__name__,str(x.message)[:200])
def mk(cap=4):
    m=Model(1); m.space=Grid(m,(10,10),capacity=cap)
    s=Sheep(m); s+=pl.DataFrame({"energy":[5]*20}); w=Wolves(m); w+=pl.DataFrame({"energy":[9]*5})
    m.sets+=s; m.sets+=w; m.space.place_to_empty(m.sets); return m
m=mk(); s=m.sets["Sheep"]
t("sets['Sheep'] is the set I made", lambda: type(s).__name__)
t("total placed", lambda: m.space.agents.height)
t("remaining capacity (400-25=375)", lambda: m.space.remaining_capacity)
def kill(): s.remove(s.df["unique_id"][:5]); return len(s), m.space.agents.height, m.space.remaining_capacity, len(m.sets.ids)
t("remove 5 sheep -> (len, placed, capacity, registry ids) expect (15,20,380,20)", kill)
def birth():
    old=set(s.df["unique_id"]); s.add(pl.DataFrame({"energy":[1]*3})); new=s.df.filter(~pl.col("unique_id").is_in(list(old)))["unique_id"]
    m.space.place_agents(new,[[1,1],[2,2],[3,3]]); return len(s), m.space.agents.height, len(m.sets.ids)
t("add 3 newborns after registering, then place (expect 18,23,23)", birth)
t("s.pos for all", lambda: (s.pos.columns, s.pos.height))
def mv(): m.space.move_agents(s, m.space.random_pos(len(s))); return "ok"
t("move whole set to random_pos", mv)
def mv2(): m.space.move_agents(s.df["unique_id"], pl.DataFrame({"dim_0":[0]*len(s),"dim_1":[0]*len(s)})); return "all sheep in one cell of capacity 4: accepted"
t("over-fill a cell", mv2)
t("registry do on one", lambda: m.sets["Sheep"].do("step") and "ok")
def allgone(): s.remove(s.df["unique_id"]); return len(s), s.df.columns, len(m.sets)
t("remove all sheep", allgone)
t("step with empty set", lambda: m.sets.do("step") and "ok")
def sel(): s.select(s.energy>1); return len(s.active_agents)
t("select on empty set", sel)
t("add to an emptied set", lambda: (s.add(pl.DataFrame({"energy":[1]})), len(s))[1])
m=mk(); s=m.sets["Sheep"]
t("s -= mask expression (expect 0 left)", lambda: (s.remove(pl.col("energy")==5), len(s))[1])
m=mk(); s=m.sets["Sheep"]
def boolrem(): s.remove(s.energy==5); return len(s)
t("remove(boolean Series)", boolrem)
m=mk()
t("m.sets - Sheep", lambda: (m.sets.remove("Sheep"), len(m.sets), m.space.agents.height)[1:])
m=mk()
t("add int column with float data", lambda: (m.sets["Sheep"].add(pl.DataFrame({"energy":[1.5]})), m.sets["Sheep"].df["energy"].dtype)[1])
t("add without a column", lambda: (m.sets["Sheep"].add(pl.DataFrame({"age":[1]})), m.sets["Sheep"].df.tail(1).rows())[1])
t("cells df", lambda: m.space.cells.head(2))
t("get_cells(DataFrame)", lambda: m.space.get_cells(pl.DataFrame({"dim_0":[1],"dim_1":[1]})).height)
t("set_cells whole grid", lambda: (m.space.set_cells(m.space.empty_cells.with_columns(grass=pl.lit(True)) ), m.space.cells.columns)[1])
