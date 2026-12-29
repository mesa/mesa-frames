"""Random operation sequences on AgentSet, compared with a plain list-of-dicts model."""
import sys, random, collections, warnings; warnings.simplefilter("ignore")
import polars as pl
from mesa_frames import AgentSet, Model
class A(AgentSet):
    def step(self): pass
    def inc(self): self["w"] += 1
CHECK_ACTIVE = "active" in sys.argv; FULLSET = "nofullset" not in sys.argv
OPS = ["add", "rm_ids", "rm_mask", "set_all", "set_mask", "set_ids", "sort", "shuffle", "select", "do_mask", "copy"]
def run(seed, steps=25):
    r = random.Random(seed); a = A(Model(seed=seed)); a.add({"w": [1, 2, 3], "x": [0, 0, 0]}); a.select(a["w"] > 0)
    ref = [dict(id=i, w=w, x=0, on=True) for i, w in zip(a.index, a["w"])]; trace = []
    for _ in range(steps):
        op = r.choice(OPS); trace.append(op); ids = [d["id"] for d in ref]
        try:
            if op == "add":
                k = r.randint(1, 3); w = [r.randint(0, 9) for _ in range(k)]; a.add({"w": w, "x": [0] * k})
                ref += [dict(id=i, w=v, x=0, on=True) for i, v in zip(a.index[-k:], w)]
            elif op == "rm_ids" and len(ref) > 2:
                s = r.sample(ids, 1); a.remove(pl.Series(s, dtype=pl.UInt64)); ref = [d for d in ref if d["id"] not in s]
            elif op == "rm_mask" and len(ref) > 4:
                t = r.randint(7, 9); a.remove(a["w"] == t); ref = [d for d in ref if d["w"] != t]
            elif op == "set_all":
                v = r.randint(0, 9); a["x"] = v; [d.update(x=v) for d in ref]
            elif op == "set_mask":
                t = r.randint(0, 9); a[a["w"] > t, "x"] = 5; [d.update(x=5) for d in ref if d["w"] > t]
            elif op == "set_ids":
                s = r.sample(ids, r.randint(1, len(ids))); v = [r.randint(0, 9) for _ in s]; a[pl.Series(s, dtype=pl.UInt64), "w"] = v; m = dict(zip(s, v)); [d.update(w=m[d["id"]]) for d in ref if d["id"] in m]
            elif op == "sort":
                a.sort("w", maintain_order=True); ref.sort(key=lambda d: d["w"])
            elif op == "shuffle":
                a.shuffle(); m = {d["id"]: d for d in ref}; assert set(m) == set(a.index), "shuffle lost ids"; ref = [m[i] for i in a.index]
            elif op == "select":
                t = r.randint(0, 9); a.select(a["w"] >= t); [d.update(on=d["w"] >= t) for d in ref]
            elif op == "do_mask":
                t = r.randint(0, 9); a.do("inc", mask=a["w"] > t); [d.update(w=d["w"] + 1) for d in ref if d["w"] > t]
            elif op == "copy": a = a.copy(deep=True)
        except Exception as e: return op, type(e).__name__, trace
        if a.df.select("unique_id", "w", "x").rows() != [(d["id"], d["w"], d["x"]) for d in ref]: return op, "DATA differs", trace
        if CHECK_ACTIVE and sorted(a.active_agents["unique_id"]) != sorted(d["id"] for d in ref if d["on"]): return op, "ACTIVE differs", trace
    return None
res = [run(s) for s in range(400)]; bad = [r for r in res if r]
print(f"{len(bad)}/400 sequences fail (active checked: {CHECK_ACTIVE})", collections.Counter((b[0], b[1]) for b in bad).most_common())
