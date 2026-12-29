import sys, copy, warnings
warnings.simplefilter("ignore")
import polars as pl, numpy as np, mesa_frames as mf
from mesa_frames import AgentSet, Model, Grid, DataCollector
print(mf.__file__, pl.__version__)
class A(AgentSet):
    def __init__(s, m, w): super().__init__(m); s.add({"w": w})
    def step(s): pass
class B(A): pass
def mk(w=(1,2,3,4), cls=A, grid=None, **k):
    m = Model(seed=1); a = cls(m, list(w)); m.sets.add(a)
    if grid:
        m.space = Grid(m, grid, **k); m.space.place_agents(a, [[i//grid[1], i%grid[1]] for i in range(len(w))])
    return m, a
P = []
def probe(f): P.append(f); return f
@probe
def filter_func_expr():
    m,a = mk(); a.select(filter_func=lambda s: pl.col("w") > 2); r=[a.active_agents["w"].to_list(), type(a._mask).__name__]; a.add({"w":[5]}); a.sort("w",ascending=False); return r, a.active_agents["w"].to_list()
@probe
def filter_func_expr_n():
    m,a = mk(); a.select(filter_func=lambda s: pl.col("w") > 2, n=1); return len(a.active_agents)
@probe
def multi_expr_select():
    m,a = mk(); a["v"]=[1,0,1,1]; a.select(pl.col("w","v") > 0); return a.active_agents["w"].to_list()
@probe
def multi_expr_set():
    m,a = mk(); a["v"]=[1,0,1,1]; a[pl.col("w","v") > 0, "w"]=9; return a["w"].to_list()
@probe
def set_expr_value():
    m,a = mk(); a["w"] = pl.col("w")+1; return a["w"].to_list()
@probe
def set_expr_scalar():
    m,a = mk(); a["w"] = pl.col("w").sum(); return a["w"].to_list()
@probe
def set_method_expr():
    m,a = mk(); a.set("w", pl.col("w")+1, mask="active"); return a["w"].to_list()
@probe
def set_dict_multi():
    m,a = mk(); a.set({"w":[4,3,2,1],"v":"x"}); return a.df.drop("unique_id").to_dict(as_series=False)
@probe
def set_list_one_col_df_other_name():
    m,a = mk(); a["v"]=[5,6,7,8]; a[["w"]] = a.df.select("v"); return a["w"].to_list()
@probe
def set_two_cols_from_1col_df():
    m,a = mk(); a["v"]=[5,6,7,8]; a[["w","v"]] = a.df.select("v"); return a.df.drop("unique_id").to_dict(as_series=False)
@probe
def set_two_cols_renamed_df():
    m,a = mk(); a["v"]=[5,6,7,8]; a[["w","v"]] = pl.DataFrame({"a":[1,1,1,1],"b":[2,2,2,2]}); return a.df.drop("unique_id").to_dict(as_series=False)
@probe
def set_two_cols_numpy2d():
    m,a = mk(); a["v"]=[5,6,7,8]; a[["w","v"]] = np.array([[1,2]]*4); return a.df.drop("unique_id").to_dict(as_series=False)
@probe
def set_bytes():
    m,a = mk(); a["b"]=b"ab"; return a["b"].to_list()
@probe
def df_setter_int64_ids():
    m,a = mk(); a.df = pl.DataFrame({"unique_id":[1,2,3],"w":[1,2,3]}); r=[len(a.active_agents)]; r.append(m.sets.ids.dtype); a.select(pl.col("w")>1); a.sort("w",ascending=False); r.append(a.active_agents["w"].to_list()); return r
@probe
def df_setter_int64_fresh():
    m = Model(1)
    class C(AgentSet):
        def __init__(s,m): super().__init__(m); s.df = pl.DataFrame({"unique_id":[1,2,3],"w":[1,2,3]})
        def step(s): pass
    c=C(m); m.sets.add(c); m.space=Grid(m,[3,3]); m.space.place_to_empty(m.sets); return len(m.space.agents), m.sets.ids.dtype
@probe
def df_setter_removes_ghost():
    m,a = mk(grid=[3,3],capacity=1); a.df = a.df.filter(pl.col("w")>2); r=len(m.space.agents)
    try: m.space.move_to_empty(a); r2="move ok"
    except Exception as e: r2=repr(e)
    return r, r2
@probe
def remove_duplicate_ids_capacity():
    m,a = mk(grid=[3,3],capacity=2); i=a["unique_id"][0]; a.remove([i,i]); return len(a), m.space.remaining_capacity, m.space._cells_capacity.tolist()
@probe
def space_remove_duplicate_ids_capacity():
    m,a = mk(grid=[3,3],capacity=2); i=a["unique_id"][0]; m.space.remove_agents([i,i]); return m.space.remaining_capacity
@probe
def remove_unplaced():
    m,a = mk(grid=[3,3],capacity=1); a.add({"w":[9]}); a.remove(a["unique_id"][-1:]); return len(a), m.space.remaining_capacity
@probe
def remove_int():
    m,a = mk(grid=[3,3],capacity=1); a.remove(a["unique_id"][0]) ; return len(a), len(m.space.agents)
@probe
def remove_expr():
    m,a = mk(grid=[3,3],capacity=1); a.remove(pl.col("w")>2) ; return len(a), len(m.space.agents)
@probe
def remove_all_str():
    m,a = mk(grid=[3,3],capacity=1); a.remove("all") ; return len(a), len(m.space.agents)
@probe
def discard_variants():
    out=[]
    for f in [lambda a:"active", lambda a:[], lambda a:pl.col("w")>2, lambda a:a["w"]>2, lambda a:a["unique_id"][0], lambda a:12345, lambda a:a.df.filter(pl.col("w")>2), lambda a:"all", lambda a: pl.DataFrame({"unique_id":[1]},schema={"unique_id":pl.UInt64}), lambda a: a["unique_id"].to_numpy()[:2]]:
        m,a=mk(grid=[3,3],capacity=1)
        try: a.discard(f(a)); out.append((len(a),len(m.space.agents)))
        except Exception as e: out.append(type(e).__name__)
    return out
@probe
def do_shuffle_all_masked():
    m,a=mk(range(8)); a.do("sort","w",ascending=False,mask="all"); r=[a["w"].to_list()]; a.do("sort","w",ascending=False,mask="active"); r.append(a["w"].to_list()); return r
@probe
def masked_do_sees_registry():
    m,a=mk(); seen=[]
    a.look=lambda: seen.append((len(a), len(m.sets[0]), len(m.sets.ids)))
    try: a.do("look", mask=a["w"]>2)
    except AttributeError as e: return repr(e)
    return seen
@probe
def masked_do_method_other_set_sample():
    class C(A):
        def seek(s):
            s.found = len(s.model.sets[s.name].df)   # everybody, through the model
            s.model.res = s.found
    m,a=mk(cls=C); a.do("seek", mask=a["w"]>2); return m.res
@probe
def masked_do_neighbors():
    class C(A):
        def look(s):
            nb = s.model.space.get_neighborhood(1, agents=s)
            occ = s.model.space.get_neighbors(1, agents=s)
            s.model.res=(len(nb),len(occ))
            # attributes of the neighbours, through the model
            s.model.w = occ.join(s.model.sets[s.name].df, left_on="agent_id", right_on="unique_id")["w"].sort().to_list()
    m,a=mk(cls=C,grid=[3,3]); a.do("look", mask=a["w"]>2); return m.res, m.w
@probe
def masked_do_move_neighbours():
    class C(A):
        def push(s): 
            occ = s.model.space.get_neighbors(1, agents=s)["agent_id"].unique()
            s.model.space.move_to_empty(occ)
    m,a=mk(cls=C,grid=[3,3]); a.do("push", mask=a["w"]>2); return "ok"
@probe
def masked_do_write_others():
    class C(A):
        def give(s):
            t = s.model.sets[s.name]; ids = s.model.allids[:1]; t[ids,"w"] += 100
    m,a=mk(cls=C); m.allids=a["unique_id"]; a.do("give", mask=a["w"]>2); return a["w"].to_list()
@probe
def torus_pos_forms():
    out=[]
    for pos in [[1,2],(1,2),[[7,-1]],pl.DataFrame({"dim_0":[7],"dim_1":[-1]}),np.array([7,-1]),np.array([[7,-1]]),[1.5,2.0],pl.DataFrame({"dim_1":[7],"dim_0":[-1]})]:
        m,a=mk([1]); m.space=Grid(m,[5,5],torus=True)
        try: m.space.place_agents(a,pos); out.append(m.space.agents.select("dim_0","dim_1").rows()+[str(m.space.agents["dim_0"].dtype)])
        except Exception as e: out.append(type(e).__name__)
    return out
@probe
def pos_dtype_after_moves():
    m,a=mk(grid=[5,5],torus=True); r=[m.space.agents.schema]; m.space.move_agents(a,[[9,9]]*4); return r[0], m.space.agents.schema
@probe
def oob_torus_lookups():
    m,a=mk(grid=[5,5],torus=True); g=m.space
    out=[]
    for f in [lambda: g.is_empty([[-1,0]]).rows(), lambda: g.is_empty([[7,0]]).rows(), lambda: g.get_neighborhood(1,pos=[[7,0]]).rows()[:3], lambda: g.get_cells([[6,0]]).rows()]:
        try: out.append(f())
        except Exception as e: out.append(type(e).__name__)
    return out
@probe
def set_cells_capacity_none():
    m,a=mk(grid=[3,3]); g=m.space; g.set_cells(pl.DataFrame({"dim_0":[2],"dim_1":[2],"capacity":[1]})); r=[g._cells_capacity.tolist()]
    try: g.move_agents(a["unique_id"][:2],[[2,2],[2,2]]); r.append("accepted")
    except Exception as e: r.append(repr(e))
    return r
@probe
def set_cells_capacity():
    m,a=mk(grid=[3,3],capacity=1); g=m.space; g.set_cells(pl.DataFrame({"dim_0":[2],"dim_1":[2],"capacity":[3]})); 
    try: g.move_agents(a["unique_id"][:3],[[2,2]]*3); r="accepted"
    except Exception as e: r=repr(e)
    return r, g._cells_capacity.tolist()
@probe
def capacity_zero():
    m,a=mk(grid=[3,3],capacity=1); g=m.space; g.set_cells(pl.DataFrame({"dim_0":[2],"dim_1":[2],"capacity":[0]}))
    try: g.move_agents(a["unique_id"][:1],[2,2]); r="accepted"
    except Exception as e: r=repr(e)
    return r, len(g.available_cells), len(g.empty_cells)
@probe
def place_to_empty_zero_capacity():
    m,a=mk(grid=[3,3],capacity=1); g=m.space; g.set_cells(pl.DataFrame({"dim_0":[2],"dim_1":[2],"capacity":[0]})); 
    g.remove_agents(a)
    try: g.sample_cells(9,"empty",with_replacement=False); r="sampled9"
    except BaseException as e: r=repr(e)
    try: g.place_to_empty(a); r+=" placed"
    except BaseException as e: r+=repr(e)
    return r
@probe
def deepcopy_model_deaths():
    m,a=mk(grid=[3,3],capacity=1); c=copy.deepcopy(m); c.sets[0].remove(c.sets[0]["unique_id"][:2]); return dict(copy=(len(c.sets[0]),len(c.space.agents)), orig=(len(a),len(m.space.agents)))
@probe
def deepcopy_model_with_dc():
    m,a=mk(); m.dc=DataCollector(m,agent_reporters={"w":"w"}); c=copy.deepcopy(m); return "ok"
@probe
def grid_copy_then_death():
    m,a=mk(grid=[3,3],capacity=1); g=m.space.copy(deep=True); a.remove(a["unique_id"][:1]); return len(g.agents), len(m.space.agents), g.remaining_capacity
@probe
def mask_shared_copy():
    m,a=mk(); a.select(a["w"]>2); c=a.copy(deep=True); c.add({"w":[1]}); c.sort("w"); return a.active_agents["w"].to_list(), c.active_agents["w"].to_list()
@probe
def remove_last_then_add():
    m,a=mk(grid=[3,3],capacity=1); a.remove("all") if False else a.remove(a["unique_id"]); a.add({"w":[7]}); m.space.place_to_empty(a); return len(a), len(m.space.agents), a.active_agents["w"].to_list()
@probe
def swap_unplaced_or_dup():
    m,a=mk(grid=[3,3]); i=a["unique_id"]
    try: m.space.swap_agents(i[[0,0]], i[[1,2]]); return sorted(m.space.agents.drop("agent_id").rows()), len(m.space.agents)
    except Exception as e: return repr(e)
@probe
def swap_inplace_false():
    m,a=mk(grid=[3,3]); i=a["unique_id"]; g=m.space.swap_agents(i[[0]], i[[3]],inplace=False); return m.space.agents.rows()==g.agents.rows(), sorted(g.agents.columns)==sorted(m.space.agents.columns)
@probe
def registry_multi_ids():
    m,a=mk(); b=B(m,[7,8]); m.sets.add(b); a.remove(a["unique_id"][:1]); b.add({"w":[1]}); return len(m.sets.ids), m.sets.ids.name
@probe
def registry_do_mask():
    m,a=mk(); b=B(m,[7,8]); m.sets.add(b)
    r=m.sets.do("add",{"w":[1]},mask={a:a["w"]>2}) ; return [s["w"].to_list() for s in m.sets]
@probe
def set_wrong_len_bool():
    m,a=mk()
    a[pl.Series([True,False]),"w"]=1; return a["w"].to_list()
@probe
def set_len1_bool():
    m,a=mk()
    a[pl.Series([True]),"w"]=1; return a["w"].to_list()
@probe
def select_after_direct_mask_none():
    m,a=mk(); a.select(None); a.select("active"); a.select(a["unique_id"][:2]); a.select(negate=True); return len(a.active_agents)
@probe
def mask_df_dup():
    m,a=mk(); r=a.df.sample(6,with_replacement=True,seed=1); a[r,"w"]=0; return a["w"].to_list()
@probe
def dc_registry_bug_masked():
    m,a=mk(); m.dc=DataCollector(m,agent_reporters={"x":lambda s: s["w"] if len(s)!=1 else 1/0}); m.dc.collect(); return m.dc.data["agent"].to_dict(as_series=False)
@probe
def dc_registry_len():
    m,a=mk(); m.dc=DataCollector(m,agent_reporters={"x":lambda s: s.df["w"]}); a.sort("w"); m.dc.collect(); return m.dc.data["agent"].columns
@probe
def dc_incompatible_types():
    m,a=mk(); it=iter([1,"a",None]); m.dc=DataCollector(m,model_reporters={"x":lambda m: next(it)}); [m.dc.collect() for _ in range(3)]; return m.dc.data["model"]["x"].to_list()
@probe
def dc_max_worker():
    m,a=mk(); DataCollector(m,max_worker=2); return "ok"
@probe
def dc_empty_set():
    m,a=mk(); a.remove(a["unique_id"]); m.dc=DataCollector(m,agent_reporters={"x":"w"}); m.dc.collect(); return m.dc.data["agent"].shape
@probe
def fresh_set_ops():
    m=Model(1)
    class C(AgentSet):
        def step(s): pass
    out=[]
    for n,f in dict(shuffle=lambda c:c.shuffle(), sort=lambda c:c.sort("w"), sel=lambda c:c.select(pl.col("w")>0), sel2=lambda c:c.select(n=0), active=lambda c:len(c.active_agents), do=lambda c:c.do("step",mask="active"), do2=lambda c:c.do("step",mask=pl.col("w")>1), dis=lambda c:c.discard([1]), rem=lambda c:c.remove([1]), set=lambda c:c.set("w",[1,2]), setm=lambda c:c.set("w",[1],mask="active")).items():
        try: r=f(C(m)); out.append((n, r if isinstance(r,int) else len(r)))
        except Exception as e: out.append((n,type(e).__name__))
    return out
only=sys.argv[1:]
for f in P:
    if only and f.__name__ not in only: continue
    try: r=f()
    except BaseException as e: r="RAISES "+type(e).__name__+": "+str(e).replace("\n"," ")[:140]
    print(f"{f.__name__}: {r}")
