"""Run against any tree via PYTHONPATH. Prints one line per probe."""
import warnings, sys, traceback; warnings.simplefilter("ignore")
import polars as pl, mesa_frames
from mesa_frames import AgentSet, Model, Grid, DataCollector
print("TREE", mesa_frames.__file__.split("src")[-1], "polars", pl.__version__)
class S(AgentSet):
    def step(self): pass
class T(AgentSet):
    def step(self): pass
P=[]
def p(f): P.append(f); return f
def fresh(m=None, n=4, cls=S, name=None):
    a=cls(m or Model(1), name) if name else cls(m or Model(1))
    a.add(pl.DataFrame({"w":list(range(1,n+1))})); return a

@p
def i207_set_first_column():
    a=S(Model()); a["w"]=pl.Series([1,2,3,4]); return a.df.shape
@p
def add_twice_on_fresh_set():
    a=fresh(); a.add({"w":[5,6]}); return a.df["w"].to_list()
@p
def active_agents_after_first_add():
    return len(fresh().active_agents)
@p
def remove_after_first_add():
    a=fresh(); a.remove(a.df["unique_id"][:1]); return a.df["w"].to_list()
@p
def select_then_do_active():
    a=fresh(); a.select(a["w"]>2); return a.get("w","active").to_list()
@p
def select_then_sort():
    a=fresh(); a.select(a["w"]>2); a.sort("w",ascending=False); return "expect {3,4}", a.active_agents["w"].to_list()
@p
def select_then_shuffle():
    a=fresh(n=10); a.select(a["w"]>8); a.shuffle(); return "expect {9,10}", sorted(a.active_agents["w"].to_list())
@p
def select_then_set_unmasked():
    a=fresh(); a.select(a["w"]>2); a["z"]=0; return "expect [3,4]", a.active_agents["w"].to_list()
@p
def select_then_set_active():
    a=fresh(); a.select(a["w"]>2); a["active","w"]=9; return "expect 2 active", len(a.active_agents)
@p
def i204_register_empty():
    m=Model(); m.sets += S(m); return len(m.sets), len(m.sets[0])
@p
def i204_register_empty_then_populate_ids():
    m=Model(); m.sets += S(m); m.sets[0].add({"w":[1,2]}); return "registry ids expect 2:", len(m.sets.ids)
@p
def registry_ids_after_birth():
    m=Model(); a=fresh(m); m.sets+=a; a.add({"w":[7]}); return "expect 5:", len(m.sets.ids), "contains new:", int(a.df["unique_id"][-1]) in m.sets.ids.to_list()
@p
def empty_ops_index_pos_contains_do_remove():
    out={}
    for n,f in {"index":lambda a:a.index.len(),"contains":lambda a:a.contains(1),"do":lambda a:len(a.do("step")),"get":lambda a:a.get(None).shape,"shuffle":lambda a:len(a.shuffle()),"select":lambda a:len(a.select().active_agents),"iter":lambda a:list(a),"repr":lambda a:len(repr(a)),"scalar_set":lambda a:a.set("w",1).df.shape,"add0":lambda a:a.add(pl.DataFrame({"w":[]},schema={"w":pl.Int64})).df.shape}.items():
        try: out[n]=f(S(Model()))
        except Exception as e: out[n]=type(e).__name__
    return out
@p
def empty_step_in_model():
    m=Model(); m.sets += S(m); m.step(); return m.steps
@p
def i124_two_sets_same_type():
    m=Model(1); m.sets += [fresh(m),fresh(m,2)]
    g={}
    return [s.name for s in m.sets], {k: v for k,v in ((k, len(v)) for k,v in g.items())}, type(m.sets[S]).__name__
@p
def i162_key_by():
    m=Model(1); m.sets += [fresh(m),fresh(m,2,T)]
    r=m.sets.w; return type(r).__name__, list(r)
@p
def i177_datacollector_id():
    m=Model(1); m.sets+=fresh(m); d=DataCollector(m,agent_reporters={"w":"w"}); d.collect(); return d.data["agent"].columns
@p
def dc_unique_id_reporter_workaround():
    m=Model(1); m.sets+=fresh(m); d=DataCollector(m,agent_reporters={"id":"unique_id","w":"w"}); d.collect(); return d.data["agent"].columns
@p
def dc_two_sets_different_size():
    m=Model(1); m.sets+=[fresh(m),fresh(m,2,T)]; d=DataCollector(m,agent_reporters={"w":"w"}); d.collect(); return d.data["agent"].shape
@p
def dc_two_sets_same_size():
    m=Model(1); m.sets+=[fresh(m),fresh(m,4,T)]; d=DataCollector(m,agent_reporters={"w":"w"}); d.collect(); return d.data["agent"].columns
@p
def dc_empty_set():
    m=Model(1); m.sets+=S(m); d=DataCollector(m,agent_reporters={"w":"w"}); d.collect(); return d.data["agent"].shape
@p
def i159_seed():
    m=Model(7); m.sets+=fresh(m); g=Grid(m,[3,3]); return m.seed, *[type(x).__name__+":"+str(getattr(type(x),'seed','no')) [:8] for x in (m.sets,m.sets[0],g)]
@p
def seed_none_reset():
    m=Model(7); m.reset_randomizer(None); return "doc: None = reset with current seed ->", m.seed==7
@p
def hex_radius_array():
    g=Grid(Model(1),[10,10],neighborhood_type="hexagonal"); 
    d=g.get_neighborhood(radius=[1,4],pos=[[5,4],[5,5]])
    f=d.filter((pl.col("dim_0_center")==5)&(pl.col("dim_1_center")==4))
    one=g.get_neighborhood(radius=1,pos=[[5,4]])
    f2=d.filter((pl.col("dim_0_center")==5)&(pl.col("dim_1_center")==5)); two=g.get_neighborhood(radius=4,pos=[[5,5]])
    return "got",len(f),len(f2),"scalar-radius ref",len(one),len(two)
@p
def i82_agentset_movement():
    return [x for x in dir(S) if "move" in x]
@p
def i61_model_copy():
    return hasattr(Model,"copy")
@p
def sequence_add_on_emptied():
    a=fresh(); a.remove(a.df["unique_id"]); a.add({"w":[3]}); return len(a), len(a.active_agents)
@p
def add_broadcast_one():
    a=S(Model()); a.add({"w":[1]}); a.add({"w":[2,3]}); return len(a.active_agents)
@p
def i89_dunder_iadd():
    a=fresh(); a+={"w":[9]}; return len(a)
for f in P:
    try: r=f()
    except Exception as e: r=f"RAISES {type(e).__name__}: {str(e).splitlines()[0][:110]}"
    print(f"{f.__name__:42}", r)
print("--- space")
def try_(n,f):
    try: r=f()
    except Exception as e: r=f"RAISES {type(e).__name__}: {str(e).splitlines()[0][:140]}"
    print(f"{n:42}", r)
def mk(empty_first):
    m=Model(1); a=S(m)
    if not empty_first: a["w"]=pl.Series([1,2])
    m.sets+=a; m.space=Grid(m,[5,5],capacity=1)
    if empty_first: a.add({"w":[1,2]})
    return m,a
def f1():
    m,a=mk(True); m.space.place_agents(a["unique_id"],[[0,0],[1,1]]); return len(m.space.agents)
def f2():
    m,a=mk(False); a.add({"w":[3]}); m.space.place_agents(a["unique_id"][-1:],[[2,2]]); return len(m.space.agents)
def f3():
    m,a=mk(False); a.add({"w":[3]}); m.space.place_agents(a,[[2,2],[1,1],[0,0]]); return len(m.space.agents)
def f4():
    m,a=mk(False); m.space.place_agents(a,[[2,2],[1,1]]); i=a["unique_id"][0]; a.remove(a["unique_id"][:1]); return "dead agent still on grid:", i in m.space.agents["agent_id"].to_list(), "registry ids", len(m.sets.ids), "contains dead", len(m.sets.ids.filter(m.sets.ids==i))
def f5():
    m,a=mk(False); m.space.place_agents(a,[[2,2],[1,1]]); m.sets.remove(a); return "after registry.remove(set): on grid", len(m.space.agents), "ids", len(m.sets.ids)
def f6():
    m,a=mk(False); return "pos before place", a.pos.shape
def f7():
    m,a=mk(False); m.space.place_agents(a,[[2,2],[1,1]]); a.sort("w",ascending=False); return a.pos.rows(), m.space.agents.rows(), a.df.rows()
def f8():
    m,a=mk(False); m.space.place_agents(a["unique_id"],[[0,0],[1,1]]); m.space.move_to_empty(a); return len(m.space.agents)
for n,f in dict(register_empty_populate_place_ids=f1,birth_place_new_id=f2,birth_place_whole_set=f3,death_grid=f4,death_registry=f5,pos=f6,pos_after_sort=f7,move_to_empty=f8).items(): try_(n,f)
