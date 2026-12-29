"""One-line-per-probe checks of the mesa-frames core. Run with PYTHONPATH=<tree>."""
import os, sys, warnings, copy, pickle
import polars as pl, numpy as np
import mesa_frames
from mesa_frames import AgentSet, Model, Grid, AgentSetRegistry
print("ENV py", sys.version.split()[0], "polars", pl.__version__, "numpy", np.__version__,
      "typecheck", os.getenv("MESA_FRAMES_RUNTIME_TYPECHECKING"), os.path.dirname(mesa_frames.__file__).split(os.sep)[-2])
warnings.simplefilter("ignore")

class A(AgentSet):
    def step(self): pass
class B(AgentSet):
    def step(self): pass

def mk(n=4, seed=1, model=None, cls=A, reg=False, **cols):
    m = model or Model(seed=seed)
    a = cls(m)
    a.add(cols or {"w": list(range(1, n + 1))})
    a.select()          # gives a mask of the right length (add on an empty set does not)
    if reg: m.sets.add(a)
    return a

PROBES = []
def probe(f): PROBES.append(f); return f

# ---------- masks
@probe
def p01_active_after_add():
    m = Model(seed=1); a = A(m); a.add({"w": [1, 2]}); return a.active_agents["w"].to_list()
@probe
def p02_shuffle_keeps_selection():
    a = mk(6); a.select(pl.Series([True] * 3 + [False] * 3)); b = sorted(a.active_agents["w"]); a.shuffle(); return "before", b, "after", sorted(a.active_agents["w"])
@probe
def p03_sort_keeps_selection():
    a = mk(4); a.select(a["w"] >= 3); a.sort("w", ascending=False); return "selected w>=3; after sort active =", a.active_agents["w"].to_list()
@probe
def p04_set_resets_selection():
    a = mk(4); a.select(a["w"] >= 3); n0 = len(a.active_agents); a["active", "w"] += 10; n1 = len(a.active_agents); a["active", "w"] += 10; return n0, n1, a.df["w"].to_list(), "expected [1,2,23,24]"
@probe
def p05_set_resets_expr_mask():
    a = mk(4); a.select(pl.col("w") >= 3); a["w"] = [1, 2, 3, 4]; return len(a.active_agents), "expected 2"
@probe
def p06_expr_mask_is_lazy():
    a = mk(4); a.select(pl.col("w") > 1); a.df = a.df.with_columns(pl.col("w") - 1); e = a.active_agents["w"].to_list()
    b = mk(4); b.select(b["w"] > 1); b.df = b.df.with_columns(pl.col("w") - 1); return "expr", e, "series", b.active_agents["w"].to_list()
@probe
def p07_df_setter_mask():
    a = mk(4); a.select(a["w"] >= 3); a.df = a.df.filter(pl.col("w") > 1); return a.active_agents["w"].to_list()
@probe
def p08_df_setter_reorder_mask():
    a = mk(4); a.select(a["w"] >= 3); a.df = a.df.sort("w", descending=True); return "expected [4,3]", a.active_agents["w"].to_list()
# ---------- null / duplicate masks
@probe
def p10_null_mask_wipes():
    a = mk(w=[1, 2, 3], e=[5, None, 1]); a[a["e"] > 3, "w"] = 100; return a.df.drop("unique_id").rows()
@probe
def p11_null_expr_mask_wipes():
    a = mk(w=[1, 2, 3], e=[5, None, 1]); a.set("w", 100, mask=pl.col("e") > 3); return a.df.drop("unique_id").rows()
@probe
def p12_dup_ids_set():
    a = mk(3); i = a.index; a[pl.Series([i[0], i[0]]), "w"] = 9; return len(a), a.df["w"].to_list(), "unique ids", a.index.n_unique()
@probe
def p13_dup_ids_do():
    class C(A):
        def inc(self): self["w"] += 1
    a = mk(3, cls=C); i = a.index; a.do("inc", mask=pl.Series([i[0], i[0], i[1]])); return "expected [2,3,3]", a.df["w"].to_list(), len(a)
@probe
def p14_dup_ids_get():
    a = mk(3); i = a.index; return a[pl.Series([i[0], i[0]]), "w"].to_list()
# ---------- set values
@probe
def p20_string_scalar():
    a = mk(3); a["s"] = "S"; return a.df["s"].to_list()
@probe
def p21_string_scalar_masked1():
    a = mk(w=[1, 2, 3], s=["x", "x", "x"]); a[a["w"] == 1, "s"] = "infected"; return a.df["s"].to_list()
@probe
def p22_expr_value():
    a = mk(3); a["w"] = pl.col("w") * 2; return a.df["w"].to_list()
@probe
def p23_df_value_multi():
    a = mk(x=[0, 0, 0], y=[0, 0, 0]); a[["x", "y"]] = pl.DataFrame({"x": [1, 2, 3], "y": [10, 20, 30]}); return a.df.select("x", "y").rows()
@probe
def p24_df_value_multi_2rows():
    a = mk(x=[0, 0], y=[0, 0]); a[["x", "y"]] = pl.DataFrame({"x": [1, 2], "y": [10, 20]}); return a.df.select("x", "y").rows()
@probe
def p25_active_column():
    a = mk(w=[5, 6, 7], active=[True, True, True]); a["active"] = False; return a.df.drop("unique_id").to_dict(as_series=False)
@probe
def p26_int32_overflow():
    a = mk(2); a["m"] = 0; t = a.df["m"].dtype; a["m"] += 2_000_000_000; a["m"] += 2_000_000_000; return str(t), a.df["m"].to_list()
@probe
def p27_set_none():
    a = mk(2); a["w"] = None; return a.df["w"].to_list()
@probe
def p28_dtype_mix_string():
    a = mk(3); a[a["w"] == 1, "w"] = pl.Series(["dead"]); return str(a.df["w"].dtype), a.df["w"].to_list()
@probe
def p29_add_dtype_string():
    a = mk(2); a.add({"w": ["oops"]}); return str(a.df["w"].dtype), a.df["w"].to_list()
@probe
def p30_add_missing_and_extra_cols():
    a = mk(w=[1], x=[1]); a.add({"w": [2], "wealthh": [3]}); return a.df.drop("unique_id").to_dict(as_series=False)
@probe
def p31_set_unique_id():
    a = mk(2); a["unique_id"] = 0; return a.df["unique_id"].to_list(), len(a)
@probe
def p32_series_len1():
    a = mk(3); a["w"] = [7]; return a.df["w"].to_list()
@probe
def p33_set_two_attrs_two_vals():
    a = mk(x=[0, 0], y=[0, 0]); a[["x", "y"]] = [1, 2]; b = mk(x=[0]*3, y=[0]*3); return a.df.select("x", "y").rows()
@probe
def p34_np_scalar():
    a = mk(2); a["w"] = np.float64(1.5); return a.df["w"].to_list()
# ---------- attribute access
@probe
def p40_setattr_shadows():
    a = mk(3); a.w += 1; return "a.w", a.w.to_list(), "a.df", a.df["w"].to_list()
@probe
def p41_hasattr():
    return hasattr(mk(2), "nope")
@probe
def p42_getitem_mask():
    a = mk(3); return a[a["w"] > 1].shape
@probe
def p43_get_no_args():
    return mk(3).get().shape
@probe
def p44_get_expr():
    return "get(col*10) ->", mk(3).get(pl.col("w") * 10).to_list()
@probe
def p45_get_single_list():
    return type(mk(3)[["w"]]).__name__
@probe
def p46_getitem_active():
    return mk(3)["active"].shape
@probe
def p47_reversed():
    return len(list(reversed(mk(3))))
@probe
def p48_registry_getattr():
    m = Model(seed=1); r1 = m.sets.anything; a = mk(2, model=m, reg=True); return r1, m.sets.nope
# ---------- remove
@probe
def p50_discard_partial():
    a = mk(3); i = a.index; a.discard([i[0], 12345]); return "expected 2 left, got", len(a)
@probe
def p51_remove_leaves_ghost():
    a = mk(3, reg=True); m = a.model; m.space = Grid(m, [3, 1], capacity=1); m.space.place_agents(a, pl.DataFrame({"dim_0": [0, 1, 2], "dim_1": [0, 0, 0]}))
    a.remove(a.index[0]); a.remove(a.index[0])
    return "agents", len(a), "in space", len(m.space.agents), "empty cells", len(m.space.empty_cells), "remaining capacity", m.space.remaining_capacity
@probe
def p52_stale_ids_after_direct_add():
    a = mk(2, reg=True); a.add({"w": [9]}); return "len(set)", len(a), "sets.ids", a.model.sets.ids.len()
@probe
def p53_place_new_agent():
    a = mk(2, reg=True); m = a.model; m.space = Grid(m, [3, 3]); a.add({"w": [9]}); m.space.place_agents(a.index[2], [0, 0]); return len(m.space.agents)
@probe
def p54_remove_then_space_remove():
    a = mk(2, reg=True); m = a.model; m.space = Grid(m, [3, 3]); m.space.place_agents(a, [[0, 0], [1, 1]]); d = a.index[0]; a.do("remove", d); m.sets.do("step"); m.space.remove_agents(pl.Series([d])); return len(m.space.agents)
@probe
def p55_remove_all_then_add_seq():
    a = mk(2); a.remove("all"); return len(a), a.df.columns, len(a.active_agents)
# ---------- do
@probe
def p60_masked_do_add():
    class C(A):
        def birth(self): self["w"] -= 1; self.add({"w": [0] * len(self)})
    a = mk(4, cls=C); a.do("birth", mask=a["w"] > 2); return "expected 6 agents, got", len(a), a.df["w"].to_list()
@probe
def p61_masked_do_add_first():
    class C(A):
        def birth(self): self.add({"w": [0] * len(self)})
    a = mk(4, cls=C); a.do("birth", mask=a["w"] > 2); return "expected 6 agents, got", len(a)
@probe
def p62_masked_do_active():
    class C(A):
        def f(self): return len(self.active_agents)
    a = mk(4, cls=C); return a.do("f", mask=a["w"] > 2, return_results=True)
@probe
def p63_masked_do_copies_attrs():
    class C(A):
        def f(self): self.log.append(1); self["w"] += 0
    a = mk(4, cls=C); log = []; a.log = log; a.do("f"); a.do("f", mask=a["w"] > 2); a.do("f"); return "3 calls, external log has", len(log)
@probe
def p64_masked_do_selection():
    class C(A):
        def f(self): self["w"] += 0
    a = mk(4, cls=C); a.select(a["w"] == 1); a.do("f", mask=a["w"] > 2); return "selected w==1; active after masked do:", a.active_agents["w"].to_list()
@probe
def p65_masked_do_order():
    class C(A):
        def f(self): self["w"] += 10
    a = mk(4, cls=C); a.do("f", mask=pl.Series([a.index[3], a.index[0]])); return a.df["w"].to_list()
@probe
def p66_masked_do_remove():
    a = mk(4); x = a.index[3]; a.do("remove", x, mask=a["w"] > 2); return a.df["w"].to_list()
# ---------- registry
@probe
def p70_contains_alignment():
    m = Model(seed=1); s = [mk(1, model=m, cls=c, reg=True) for c in (A, B)]; new = mk(1, model=m)
    return "contains([new, s0])", m.sets.contains([new, s[0]]).to_list(), "contains([s1])", m.sets.contains([s[1]]).to_list()
@probe
def p71_registry_shuffle_default():
    m = Model(seed=1); a = mk(20, model=m, reg=True); o = a.index.to_list(); m.sets.shuffle(); return "rows shuffled:", o != m.sets[0].index.to_list()
@probe
def p72_registry_shuffle_order_of_sets():
    m = Model(seed=1); [mk(1, model=m, reg=True) for _ in range(6)]; o = [s.name for s in m.sets]; ch = False
    for _ in range(20): m.sets.shuffle(inplace=True); ch |= o != [s.name for s in m.sets]
    return "set order ever changed in 20 shuffles:", ch
@probe
def p73_add_not_inplace_renames():
    m = Model(seed=1); mk(1, model=m, reg=True); n = mk(1, model=m); b = n.name; _ = m.sets + n; return b, "->", n.name
@probe
def p74_sub_noop():
    m = Model(seed=1); a = mk(1, model=m, reg=True); return "len(sets - a) =", len(m.sets - a)
@probe
def p75_remove_copy_touches_space():
    a = mk(2, reg=True); m = a.model; m.space = Grid(m, [3, 3]); m.space.place_agents(a, [[0, 0], [1, 1]]); m.sets.remove("A", inplace=False); return "sets", len(m.sets), "agents in live space", len(m.space.agents)
@probe
def p76_set_removes_itself():
    class C(A):
        def step(self): self.model.sets.remove(self)
    m = Model(seed=1); mk(1, model=m, cls=C, reg=True); mk(1, model=m, cls=B, reg=True); m.sets.do("step", sets="C"); return "expected ['B'], got", [s.name for s in m.sets]
@probe
def p77_replace_dup_names():
    m = Model(seed=1); mk(1, model=m, reg=True); mk(1, model=m, cls=B, reg=True); x, y = mk(1, model=m, cls=B), mk(1, model=m, cls=B); x.rename("N"); y.rename("N"); m.sets.replace({0: x, 1: y}); return [s.name for s in m.sets]
@probe
def p78_do_results_stale_ids():
    m = Model(seed=1); a = mk(1, model=m, reg=True); m.sets.do("add", {"w": [2]}, return_results=True, sets="A"); return len(a), m.sets.ids.len()
@probe
def p79_empty_set_registered():
    m = Model(seed=1); m.sets.add(A(m)); m.sets.do("step"); return len(m.sets), m.sets.ids.len()
@probe
def p80_registry_step_call():
    a = mk(2, reg=True); return type(a.model.sets.step).__name__
@probe
def p81_selector_typo():
    a = mk(2, reg=True); r = a.model.sets.do("step", sets="Typo", return_results=True); a.model.sets.remove("Typo"); return r
# ---------- model
@probe
def p90_deepcopy_model():
    m = Model(seed=1); mk(2, model=m, reg=True); c = copy.deepcopy(m); return "copy.sets.model is original:", c.sets.model is m, "| set.model is original:", c.sets[0].model is m
@probe
def p91_deepcopy_model_rng():
    m = Model(seed=1); mk(8, model=m, reg=True); c = copy.deepcopy(m); s0 = m.random.bit_generator.state["state"]["state"]; c.sets[0].shuffle(); return "shuffling the copy advanced the original's RNG:", s0 != m.random.bit_generator.state["state"]["state"]
@probe
def p92_pickle_model():
    m = Model(seed=1); m.sets.add(mk(2, model=m)); c = pickle.loads(pickle.dumps(m)); c.step(); return c.steps, m.steps, c.sets.model is c
@probe
def p93_reset_none():
    m = Model(seed=5); m.reset_randomizer(None); return "seed after reset(None):", m.seed == 5
@probe
def p94_step_count_super():
    class M(Model):
        def step(self): super().step()
    m = M(); m.step(); m.step(); return m.steps
@probe
def p95_space_unset():
    a = mk(2); return a.space
@probe
def p96_pos_unset():
    a = mk(2); return a.pos
@probe
def p97_np_seed():
    return Model(seed=np.int64(4)).seed
@probe
def p98_rename_snake():
    return A(Model(), name=None).name, "docstring: converted to snake_case"
@probe
def p99_select_n_too_many():
    a = mk(3); a.select(n=10); return len(a.active_agents)

for f in PROBES:
    try: r = f()
    except BaseException as e: r = f"!! {type(e).__name__}: {str(e).splitlines()[0][:150]}"
    print(f"{f.__name__:36s}", r if isinstance(r, str) else (" ".join(map(str, r)) if isinstance(r, tuple) else r))
