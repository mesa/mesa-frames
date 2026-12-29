import warnings; warnings.simplefilter("ignore")
import sys, polars as pl, numpy as np, mesa_frames as mf, tempfile, os
from mesa_frames import AgentSet, Model, Grid, DataCollector
from probes import A, B, mk
P=[]
def probe(f): P.append(f); return f
def tr(f):
    try: return f()
    except Exception as e: return type(e).__name__+": "+str(e).splitlines()[0][:80]
@probe
def filter_func_expr_stepwise():
    out=[]
    for op in [lambda a:a.active_agents["w"].to_list(), lambda a:(a.sort("w"),a.active_agents["w"].to_list())[1], lambda a:(a.shuffle(),1)[1], lambda a:(a.__setitem__(("active","w"),0),a["w"].to_list())[1],lambda a:(a.add({"w":[9]}),1)[1],lambda a:(a.remove("active"),len(a))[1]]:
        m,a=mk(); out.append(tr(lambda:(a.select(filter_func=lambda s: pl.col("w")>2), op(a))[1]))
    return out
@probe
def swap_repeated():
    m,a=mk(grid=[3,3],capacity=1); i=a["unique_id"]; r=tr(lambda: m.space.swap_agents(i[[0,0]],i[[1,2]])); return r if isinstance(r,str) else m.space.agents.select(pl.col("agent_id").replace_strict(i,range(4)),"dim_0","dim_1").rows(), m.space.remaining_capacity
@probe
def masked_do_reads_neighbours_silent():
    # predator/prey style: masked agents look up the wealth of their neighbours in the set itself, through the registry
    class C(A):
        def look(s):
            nb = s.model.space.get_neighborhood(1, agents=s).join(s.model.space.agents, on=["dim_0","dim_1"])
            all_ = s.model.sets[s.name].df
            j = nb.join(all_, left_on="agent_id", right_on="unique_id")
            s["seen"] = len(j)
    m,a=mk(cls=C,grid=[3,3]); a.do("look",mask=a["w"]>2); return a["seen"].to_list()
@probe
def masked_do_total_via_model():
    class C(A):
        def tax(s): s["share"] = s["w"] / s.model.total()
    m,a=mk(cls=C); m.total=lambda: m.sets["C"].df["w"].sum(); a.do("tax",mask=a["w"]>2); return a["share"].to_list()
@probe
def masked_do_remove_other():
    class C(A):
        def eat(s): s.model.sets["C"].remove(s.model.prey)
    m,a=mk(cls=C,grid=[3,3]); m.prey=a["unique_id"][:1]; a.do("eat",mask=a["w"]>2); return len(a), len(m.space.agents)
@probe
def random_place_to_empty_multi():
    # capacity 1 with other-capacity cells: does place_to_empty ever refuse?
    bad=0
    for s in range(200):
        m=Model(s); a=A(m,[1]*5); m.sets.add(a); m.space=Grid(m,[3,3],capacity=1); m.space.set_cells([[0,0],[0,1]],{"capacity":[0,3]})
        try: m.space.place_to_empty(a); m.space.move_to_empty(a["unique_id"][:2]) ; m.space.move_to_available(a["unique_id"][:2])
        except Exception as e: bad+=1; last=repr(e)
    return bad, last if bad else ""
@probe
def sample_any_then_move():
    # random walk target from sample_cells / random_pos at capacity 1
    r=0
    for s in range(100):
        m=Model(s); a=A(m,[1]*5); m.sets.add(a); m.space=Grid(m,[4,4],capacity=1); m.space.place_to_empty(a)
        try: m.space.move_agents(a, m.space.random_pos(5))
        except ValueError: r+=1
    return f"refused {r} of 100"
@probe
def flush_repeat_no_reset():
    with tempfile.TemporaryDirectory() as d:
        m,a=mk(); m.dc=DataCollector(m,agent_reporters={"w":"w"},storage="csv",storage_uri=d,reset_memory=False); m.dc.collect(); m.dc.flush(); m.dc.collect(); m.dc.flush(); m.dc.flush(); return sorted(os.listdir(d)), m.dc.data["agent"].height
@probe
def set_cells_default_capacity(): 
    m,a=mk(grid=[3,3]); return tr(lambda: m.space.set_cells([2,2],{"capacity":1}) and "ok")
@probe
def discard_forms():
    out=[]
    for f in [lambda a:a["unique_id"].to_numpy()[:2], lambda a:"nonsense", lambda a: a.df.select("w"), lambda a: pl.Series([True])]:
        m,a=mk(); out.append(tr(lambda:(a.discard(f(a)),len(a))[1])); 
    return out
@probe
def dc_reporter_error_after_set_gone():
    # a reporter for the registry that fails part of the time on purpose-looking bug
    m,a=mk(); m.dc=DataCollector(m,agent_reporters={"x":lambda sets: sets["Wolf"]["w"]}); return tr(lambda: m.dc.collect())
@probe
def network_like_space_none():
    m,a=mk(); a.remove(a["unique_id"][:1]); return len(a)
if __name__=="__main__":
    print(mf.__file__,pl.__version__)
    for f in P: print(f.__name__+":", tr(f))
