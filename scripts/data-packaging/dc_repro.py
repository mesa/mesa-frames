"""Run each case in its own subprocess: python dc_repro.py [case]"""
import sys, os, subprocess, tempfile, time, glob
import polars as pl

def setup():
    import mesa_frames
    from mesa_frames import Model, AgentSet, DataCollector
    class A(AgentSet):
        def __init__(self, model, n=3, extra=None):
            super().__init__(model)
            self.add(pl.DataFrame({"w": list(range(n)), **(extra or {})}, schema_overrides={"w": pl.Int64}))
        def step(self): self["w"] += 1
    class B(A): pass
    return Model, A, B, DataCollector

def drain(dc): dc._executor.shutdown(wait=True)
def show(label, f):
    try: r = f()
    except BaseException as e: r = f"{type(e).__module__}.{type(e).__name__}: {str(e).splitlines()[0][:230]}"
    print(f"{label}: {r}")

def memory_flush():
    Model, A, B, DC = setup(); m = Model(); m.sets.add(A(m))
    dc = DC(m, model_reporters={"n": lambda m: 3}); dc.collect()
    print("rows before flush", dc.data["model"].height); dc.flush(); drain(dc)
    print("rows after flush ", dc.data["model"].height)
def missing_dir():
    Model, A, B, DC = setup(); m = Model(); m.sets.add(A(m)); d = tempfile.mkdtemp() + "/new"
    dc = DC(m, model_reporters={"n": lambda m: 3}, storage="csv", storage_uri=d); dc.collect(); dc.flush(); drain(dc)
    print("dir exists", os.path.exists(d), "| rows left in memory", dc.data["model"].height, "| no exception raised")
def two_sets_different_size():
    Model, A, B, DC = setup(); m = Model(); m.sets.add(A(m, 3)); m.sets.add(B(m, 2))
    dc = DC(m, agent_reporters={"w": "w"}); show("collect", dc.collect); show("data", lambda: dc.data["agent"])
def two_sets_one_has_one_agent():
    Model, A, B, DC = setup(); m = Model(); m.sets.add(A(m, 3)); m.sets.add(B(m, 1))
    dc = DC(m, agent_reporters={"w": "w"}); show("collect", dc.collect); show("data", lambda: dc.data["agent"])
def two_sets_only_one_has_column():
    Model, A, B, DC = setup(); m = Model(); m.sets.add(A(m, 3, {"age": [1, 2, 3]})); m.sets.add(B(m, 3))
    dc = DC(m, agent_reporters={"age": "age"}); show("collect", dc.collect); show("data", lambda: dc.data["agent"])
def population_change():
    Model, A, B, DC = setup(); m = Model(); a = A(m, 3); m.sets.add(a)
    dc = DC(m, agent_reporters={"w": "w"}); dc.collect(); s = m.sets["A"]
    s.remove(s["unique_id"][0]); m.step(); dc.collect(); s.add(pl.DataFrame({"w": [9, 9]})); m.step(); dc.collect()
    show("data", lambda: dc.data["agent"].select("w_A", "step").rows())
def dtype_change():
    Model, A, B, DC = setup(); m = Model(); m.sets.add(A(m))
    dc = DC(m, agent_reporters={"w": "w"}, model_reporters={"mean": lambda m: 0 if m.steps == 0 else .5})
    dc.collect(); m.step(); m.sets["A"]["w"] = pl.Series([.5, 1.5, 2.5]); dc.collect()
    show("data", lambda: dc.data["model"]); 
def none_then_value():
    Model, A, B, DC = setup(); m = Model(); m.sets.add(A(m))
    dc = DC(m, model_reporters={"x": lambda m: None if m.steps == 0 else 1.0}); dc.collect(); m.step(); dc.collect(); show("data", lambda: dc.data["model"])
def set_added_later():
    Model, A, B, DC = setup(); m = Model(); m.sets.add(A(m)); dc = DC(m, agent_reporters={"w": "w"}); dc.collect()
    m.step(); m.sets.add(B(m)); dc.collect(); show("data", lambda: dc.data["agent"])
def empty_set():
    Model, A, B, DC = setup(); m = Model(); m.sets.add(A(m)); dc = DC(m, agent_reporters={"w": "w"}); dc.collect()
    s = m.sets["A"]; s.remove("all") if False else s.remove(s["unique_id"]); m.step(); show("collect", dc.collect); show("data", lambda: dc.data["agent"].shape)
def no_reset_duplicates():
    Model, A, B, DC = setup(); m = Model(); m.sets.add(A(m)); d = tempfile.mkdtemp(); writes = []
    dc = DC(m, model_reporters={"n": lambda m: 3}, storage="csv", storage_uri=d, reset_memory=False)
    w = dc._writers["csv"]; dc._writers["csv"] = lambda uri, frames_to_flush: (writes.append(len(frames_to_flush)), w(uri=uri, frames_to_flush=frames_to_flush))
    for _ in range(4): m.step(); dc.collect(); dc.flush(); time.sleep(.05)
    drain(dc); print("frames written per flush (1 new frame each):", writes)
def second_run_overwrites():
    Model, A, B, DC = setup(); d = tempfile.mkdtemp()
    for seed in (1, 2):
        m = Model(seed=seed); m.sets.add(A(m)); dc = DC(m, model_reporters={"n": lambda m: 3}, storage="csv", storage_uri=d); dc.collect(); dc.flush(); drain(dc)
    f = glob.glob(d + "/*"); print(len(f), "file(s) after 2 runs:", [open(x).read() for x in f])
def reserved_name():
    Model, A, B, DC = setup(); m = Model(); m.sets.add(A(m)); dc = DC(m, model_reporters={"step": lambda m: 999, "seed": lambda m: "mine"}, agent_reporters={"step": lambda a: a["w"]}); dc.collect()
    print(dc.data["model"].rows(named=True)); show("agent", lambda: dc.data["agent"].columns)
def seed_none():
    Model, A, B, DC = setup(); m = Model(); dc = DC(m, model_reporters={"n": lambda m: 1}); dc.collect(); print("Model() seed column:", dc.data["model"]["seed"].to_list())
    m = Model(seed=42); dc = DC(m, model_reporters={"n": lambda m: 1}); dc.collect(); print("Model(seed=42):", dc.data["model"]["seed"].to_list())
def reporter_typeerror_masked():
    Model, A, B, DC = setup(); m = Model(); m.sets.add(A(m)); calls = []
    def rep(x): calls.append(type(x).__name__); return x["A"]["w"] + None + "x" if hasattr(x, "items") and type(x).__name__ == "AgentSetRegistry" and int(None) else x["w"]
    dc = DC(m, agent_reporters={"w": rep}); dc.collect(); print("TypeError in registry reporter swallowed; called with", calls)
def set_level_returns_scalar():
    Model, A, B, DC = setup(); m = Model(); m.sets.add(A(m)); dc = DC(m, agent_reporters={"w": lambda a: 5}); show("collect", dc.collect)
def exit_after_flush():
    Model, A, B, DC = setup(); m = Model(); m.sets.add(A(m, 200_000)); d = os.environ["OUT"]
    dc = DC(m, agent_reporters={"w": "w"}, storage="csv", storage_uri=d)
    for _ in range(20): m.step(); dc.collect()
    dc.flush(); print("listdir right after flush:", len(os.listdir(d)), "of 20"); 
def exit_without_flush():
    Model, A, B, DC = setup(); m = Model(); m.sets.add(A(m)); d = os.environ["OUT"]
    dc = DC(m, agent_reporters={"w": "w"}, storage="csv", storage_uri=d); dc.collect(); print("collected, exiting without flush")
def trigger_attr():
    Model, A, B, DC = setup(); m = Model(); m.sets.add(A(m)); dc = DC(m, model_reporters={"n": lambda m: 1}, trigger=lambda m: False)
    dc.trigger = lambda m: True; dc.conditional_collect(); print("rows after setting dc.trigger = always (as in tutorial 4):", dc.data["model"].height)
    dc = DC(m, model_reporters={"n": lambda m: 1}); dc.conditional_collect(); print("rows, no trigger given, conditional_collect():", dc.data["model"].height)
def api_doc_example():
    Model, A, B, DC = setup(); show("DataCollector(model_reporters=..., agent_reporters='x')", lambda: DC(model_reporters={"count": lambda m: 1}, agent_reporters="x"))
def threads_leak():
    import threading; Model, A, B, DC = setup(); d = tempfile.mkdtemp(); L = []
    for i in range(20):
        m = Model(); m.sets.add(A(m)); dc = DC(m, model_reporters={"n": lambda m: 1}, storage="csv", storage_uri=d); L.append(dc)
        for _ in range(4): dc.collect(); dc.flush()
    time.sleep(.5); print("threads alive with 20 kept collectors:", threading.active_count())
def copy_model():
    import copy; Model, A, B, DC = setup(); m = Model(); m.sets.add(A(m)); m.dc = DC(m, model_reporters={"n": lambda m: 1}); show("deepcopy(model)", lambda: copy.deepcopy(m)); import pickle; show("pickle.dumps(model)", lambda: len(pickle.dumps(m)))
def snapshot_isolation():
    Model, A, B, DC = setup(); m = Model(); a = A(m); m.sets.add(a); dc = DC(m, agent_reporters={"w": "w"}); dc.collect(); m.sets.do("step"); m.step(); dc.collect(); print(dc.data["agent"]["w_A"].to_list())
def invalid_storage():
    Model, A, B, DC = setup(); m = Model(); show("storage='sqlite'", lambda: DC(m, model_reporters={"n": lambda m: 1}, storage="sqlite", storage_uri="x"))
    dc = DC(m, model_reporters={"n": lambda m: 1}); dc.collect()

cases = [k for k, v in list(globals().items()) if callable(v) and getattr(v, "__module__", "") == "__main__" and k not in ("setup", "drain", "show")]
if len(sys.argv) > 1: globals()[sys.argv[1]]()
else:
    import mesa_frames; print(sys.version.split()[0], "polars", pl.__version__, mesa_frames.__file__)
    for c in cases:
        out = tempfile.mkdtemp(); r = subprocess.run([sys.executable, __file__, c], capture_output=True, text=True, encoding="utf8", env={**os.environ, "OUT": out})
        print(f"\n--- {c}\n{r.stdout.strip()}"); 
        if r.stderr.strip(): print("STDERR", r.stderr.strip().splitlines()[-1][:300])
        if c.startswith("exit"): print("files after exit:", len(os.listdir(out)))
