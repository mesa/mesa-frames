"""Random operations on AgentSets and a Grid, compared after each step with a plain-Python model.
usage: fuzz.py N_SEEDS [FIRST_SEED] [STEPS]. A failing step ends that seed; failures are counted per operation."""
import sys, warnings, random, traceback
from collections import Counter
from itertools import product
warnings.simplefilter("ignore")
import numpy as np, polars as pl, mesa_frames as mf
from mesa_frames import AgentSet, Model, Grid

class S(AgentSet):
    def __init__(s, m, w, name): super().__init__(m, name); s.add({"w": w, "v": pl.Series([None if x % 3 == 0 else x for x in w], dtype=pl.Int64)})
    def step(s): ...
    def bump(s): s["w"] += 100
    def birth(s, w): s.add({"w": w, "v": w})
    def birth_place(s, w):
        s.add({"w": w, "v": w}); s.model.space.place_to_available(s["unique_id"][-len(w):])
    def die(s): s.remove(pl.col("w") % 2 == 0)
    def mix(s, w): s.add({"w": w, "v": w}); s.remove(pl.col("w") % 2 == 0); s.shuffle(); s["w"] += 1
    def walk(s, pos): s.model.space.move_agents(s, pos)

class Ref:  # one set: rows [id, w, v] in order; sel = set of ids
    def __init__(r): r.rows, r.sel = [], set()
    def ids(r): return [x[0] for x in r.rows]

def run(seed, steps):
    rnd = random.Random(seed); m = Model(seed)
    names = ["A", "B"][: rnd.choice([1, 2])]
    sets = [S(m, [rnd.randrange(50) for _ in range(rnd.randrange(1, 7))], n) for n in names]
    for s in sets: m.sets.add(s)
    dims = [rnd.randrange(2, 6), rnd.randrange(3, 6)]; torus = rnd.random() < .5
    cap0 = rnd.choice([1, 2, 3, None]); nb = rnd.choice(["moore", "von_neumann", "hexagonal"])
    g = m.space = Grid(m, dims, torus=torus, capacity=cap0, neighborhood_type=nb)
    refs = [Ref() for _ in sets]
    for r, s in zip(refs, sets): r.rows = [list(x) for x in s.df.select("unique_id", "w", "v").rows()]; r.sel = set(r.ids())
    pos, cap = {}, {c: (cap0 or float("inf")) for c in product(range(dims[0]), range(dims[1]))}
    load = lambda p=None: Counter((pos if p is None else p).values())
    log = []
    def wrap(p): return tuple(a % b for a, b in zip(p, dims)) if torus else tuple(p)
    def check():
        for r, s in zip(refs, sets):
            assert s.df.select("unique_id", "w", "v").rows() == [tuple(x) for x in r.rows], "rows"
            assert s.active_agents["unique_id"].to_list() == [i for i in r.ids() if i in r.sel], "selection"
            assert s.inactive_agents["unique_id"].to_list() == [i for i in r.ids() if i not in r.sel], "inactive"
        assert sorted(m.sets.ids) == sorted(i for r in refs for i in r.ids()), "registry ids"
        assert {a: (x, y) for a, x, y in g.agents.select("agent_id", "dim_0", "dim_1").rows()} == pos and len(g.agents) == len(pos), "grid agents"
        l = load(); free = {c: cap[c] - l[c] for c in cap}
        assert {c: g._cells_capacity[c] for c in cap} == free, "cell capacity"
        cells = lambda d: {tuple(x) for x in d.select("dim_0", "dim_1").rows()}
        assert cells(g.empty_cells) == {c for c in cap if not l[c]}, "empty"
        assert cells(g.available_cells) == {c for c in cap if free[c] > 0}, "available"
        assert cells(g.full_cells) == {c for c in cap if free[c] == 0}, "full"
    def mask(r, s):
        """a random mask, and the ids it stands for (in mask order for id masks)"""
        t, k = rnd.randrange(50), rnd.randrange(8); ids = r.ids()
        gt = lambda j: [x[0] for x in r.rows if x[j] is not None and x[j] > t]
        sample = rnd.sample(ids, rnd.randrange(0, len(ids) + 1))
        return [(None, ids), ("all", ids), ("active", [i for i in ids if i in r.sel]), (pl.col("w") > t, gt(1)), (pl.col("v") > t, gt(2)), (s["v"] > t, gt(2)),
                (pl.Series("unique_id", sample, dtype=pl.UInt64), sample), (s.df.join(pl.DataFrame({"unique_id": pl.Series(sample, dtype=pl.UInt64)}), on="unique_id", how="semi"), None)][k], sample
    def step():
        nonlocal g
        j = rnd.randrange(len(sets)); s, r = sets[j], refs[j]; ids = r.ids(); n = len(ids)
        if not n: r_new = [rnd.randrange(50)]; log.append("add"); s.add({"w": r_new, "v": r_new}); new = s["unique_id"][-1]; r.rows.append([new, r_new[0], r_new[0]]); r.sel.add(new); return
        (mk, sel), sample = mask(r, s)
        if sel is None: sel = [i for i in ids if i in set(sample)]
        op = rnd.choice(OPS); log.append(op); by = {x[0]: x for x in r.rows}
        def kill(dead):
            r.rows = [x for x in r.rows if x[0] not in dead]; r.sel -= set(dead)
            for i in dead: pos.pop(i, None)
        def born(k, w):
            new = s["unique_id"].to_list()[-k:] if k else []
            for i, x in zip(new, w): r.rows.append([i, x, x]); r.sel.add(i)
            return new
        if op == "sort":
            up = rnd.random() < .5; s.sort("w", ascending=up, maintain_order=True); r.rows.sort(key=lambda x: x[1], reverse=not up)
        elif op == "shuffle":
            s.shuffle(); new = s["unique_id"].to_list(); assert sorted(new) == sorted(ids); r.rows = [by[i] for i in new]
        elif op == "select":
            neg = rnd.random() < .3; s.select(mk, negate=neg); r.sel = set(ids) - set(sel) if neg else set(sel)
        elif op == "select_func":
            t = rnd.randrange(50); neg = rnd.random() < .3; s.select(mk, filter_func=lambda a: a["v"] > t, negate=neg)
            x = {i for i in sel if by[i][2] is not None and by[i][2] > t}; r.sel = set(ids) - x if neg else x
        elif op == "select_n":
            k = rnd.randrange(0, len(set(sel)) + 1); s.select(mk, n=k); got = s.active_agents["unique_id"].to_list(); assert len(got) == k and set(got) <= set(sel); r.sel = set(got)
        elif op == "set_scalar":
            s[mk, "w"] = 7
            for i in sel: by[i][1] = 7
        elif op == "set_add":
            s[mk, "w"] += 1
            for i in sel: by[i][1] += 1
        elif op == "set_list":
            vals = [rnd.randrange(50) for _ in sel]; s[mk, "w"] = pl.Series(vals, dtype=pl.Int64)
            for i, v in zip(sel, vals): by[i][1] = v
        elif op == "set_multi":
            s[mk, ["v", "w"]] += 1
            for i in sel: by[i][1] += 1; by[i][2] = None if by[i][2] is None else by[i][2] + 1
        elif op == "set_dup":
            try: s[pl.Series([ids[0], ids[0]], dtype=pl.UInt64), "w"] = 5
            except ValueError: pass
            else: raise AssertionError("accepted duplicate ids")
        elif op == "df_reverse": s.df = s.df.reverse(); r.rows.reverse()
        elif op == "df_with": s.df = s.df.with_columns(pl.col("w") * 2); [x.__setitem__(1, x[1] * 2) for x in r.rows]
        elif op == "add":
            w = [rnd.randrange(50) for _ in range(rnd.randrange(0, 4))]; s.add({"w": pl.Series(w, dtype=pl.Int64), "v": pl.Series(w, dtype=pl.Int64)}); born(len(w), w)
        elif op in ("remove", "discard"):
            if op == "discard" and mk is None: return log.pop()
            if mk is None: return log.pop()
            getattr(s, op)(mk); kill(sel)
        elif op == "remove_dup": s.remove([ids[0], ids[0]]); kill(ids[:1])
        elif op == "registry_remove": s2 = rnd.choice(names); k = names.index(s2); m.sets.do("remove", pl.col("w") > 30, sets=s2); s_, r_ = s, r; s, r = sets[k], refs[k]; kill([x[0] for x in r.rows if x[1] > 30])
        elif op == "do_bump":
            s.do("bump", mask=mk)
            for i in sel: by[i][1] += 100
        elif op == "do_birth":
            w = [rnd.randrange(50) for _ in range(rnd.randrange(1, 3))]; s.do("birth", w, mask=mk); born(len(w), w)
        elif op == "do_birth_place":
            free = [c for c in cap if cap[c] - load()[c] > 0]
            if not free: return log.pop()
            w = [rnd.randrange(50)]
            if mk is not None and len(set(sel)) < len(ids):  # refused with a partial mask, and nothing may change
                try: s.do("birth_place", w, mask=mk)
                except ValueError as e: assert "not in the model" in str(e); return
                raise AssertionError("not refused")
            s.do("birth_place", w, mask=mk); i = born(1, w)[0]; c = g.agents.filter(pl.col("agent_id") == i).select("dim_0", "dim_1").rows()[0]; assert c in free; pos[i] = c
        elif op == "do_die": s.do("die", mask=mk); kill([i for i in sel if by[i][1] % 2 == 0])
        elif op == "do_mix":
            w = [rnd.randrange(50) for _ in range(2)]; s.do("mix", w, mask=mk)
            if mk is not None and len(set(sel)) == len(ids): mk = None  # a mask with everybody is an ordinary do
            kill([i for i in sel if by[i][1] % 2 == 0]); live = [x for x in w if x % 2]; newids = [i for i in s["unique_id"].to_list() if i not in by]
            old = [i for i in ids if i in {x[0] for x in r.rows}]
            if mk is None: r.rows = [{x[0]: x for x in r.rows}[i] if i in by else None for i in s["unique_id"].to_list()]
            assert len(newids) == len(live); dfv = dict(s.df.select("unique_id", "v").rows())
            fresh = {i: [i, dfv[i], dfv[i]] for i in newids}; assert sorted(dfv[i] for i in newids) == sorted(live)
            if mk is None: r.rows = [x or fresh[i] for x, i in zip(r.rows, s["unique_id"].to_list())]
            else: r.rows += [fresh[i] for i in newids]
            r.sel |= set(newids); cur = {x[0]: x for x in r.rows}
            for i in [i for i in sel if i in cur] + newids: cur[i][1] += 1
        elif op == "do_copy":
            k = rnd.choice(["bump", "die", "shuffle"]); c = s.do(k, mask=mk, inplace=False); want = {i: x[1] + 100 * (k == "bump" and i in sel) for i, x in by.items() if not (k == "die" and i in sel and x[1] % 2 == 0)}
            assert dict(c.df.select("unique_id", "w").rows()) == want
        elif op == "copy":
            c = s.copy(deep=True); c.shuffle(); c["w"] = 0; c.remove(c["unique_id"][:1]); c.add({"w": [1], "v": [1]}); c.select(pl.col("w") > 0); assert len(c.active_agents) == 1
        elif op == "registry_copy": c = m.sets.do("remove", pl.col("w") >= 0, inplace=False); assert sum(map(len, c)) == 0
        elif op in ("place", "move", "do_walk"):
            who = sample if op != "do_walk" else [i for i in ids if i in set(sample)]
            if not who: return log.pop()
            p = [(rnd.randrange(-3 if torus else 0, dims[0] + 3 * torus), rnd.randrange(-3 if torus else 0, dims[1] + 3 * torus)) for _ in who]
            new = pos | {i: wrap(x) for i, x in zip(who, p)}; l = load(new); ok = all(l[wrap(x)] <= cap[wrap(x)] for x in p)
            P = rnd.choice([lambda: [list(x) for x in p], lambda: np.array(p), lambda: pl.DataFrame(p, schema=["dim_0", "dim_1"], orient="row")])()
            try:
                if op == "do_walk": s.do("walk", P, mask=pl.Series(who, dtype=pl.UInt64))
                else: getattr(g, op + "_agents")(pl.Series(who, dtype=pl.UInt64), P)
            except ValueError as e: assert not ok and "capacity" in str(e), f"refused: {e}"
            else: assert ok, "accepted over capacity"; pos.update(new)
        elif op == "oob":
            if torus: return log.pop()
            for bad in ([-1, 0], [0, dims[1]], [dims[0], 0]):
                try: g.place_agents(ids[:1], bad)
                except ValueError: pass
                else: raise AssertionError("out of bounds accepted")
        elif op in ("to_empty", "to_available"):
            who = sample; l = load(); free = {c: cap[c] - l[c] for c in cap}
            cells = [c for c in cap if (not l[c] if op == "to_empty" else free[c] > 0)]
            if not who or sum(free[c] for c in cells) < len(who): return log.pop()
            getattr(g, "move_" + op)(pl.Series(who, dtype=pl.UInt64)); got = {a: (x, y) for a, x, y in g.agents.select("agent_id", "dim_0", "dim_1").rows()}
            assert all(got[i] in cells for i in who), "wrong cell type"; pos.update({i: got[i] for i in who}); l = load(); assert all(l[c] <= cap[c] for c in cap)
        elif op == "grid_remove": g.remove_agents(pl.Series(sample, dtype=pl.UInt64)); [pos.pop(i, None) for i in sample]
        elif op == "swap":
            on = list(pos); rnd.shuffle(on); k = rnd.randrange(0, len(on) // 2 + 1)
            if not k: return log.pop()
            a, b = on[:k], on[k:2 * k]; g.swap_agents(pl.Series(a, dtype=pl.UInt64), pl.Series(b, dtype=pl.UInt64))
            for x, y in zip(a, b): pos[x], pos[y] = pos[y], pos[x]
        elif op == "set_cap":
            if cap0 is None: return log.pop()
            l = load(); cs = rnd.sample(list(cap), 2); k = [max(l[c], rnd.randrange(0, 4)) for c in cs]
            g.set_cells([list(c) for c in cs], {"capacity": k}); cap.update(zip(cs, k))
        elif op == "grid_copy": c = g.copy(deep=True); c.remove_agents(m.sets); assert len(c.agents) == 0
        elif op == "neigh":
            who = [i for i in rnd.sample(list(pos), len(pos))][:4]
            if not who: return log.pop()
            rad = rnd.choice([1, 2, 4, None]); each = [rad or rnd.randrange(1, 5) for _ in who]; ctr = rnd.random() < .5
            def dist(a, b):
                if nb == "hexagonal": return max(abs(a), abs(b), abs(a + b))
                if a and b and (nb == "von_neumann" or abs(a) != abs(b)): return None
                return max(abs(a), abs(b))
            want = []; occ = []
            for i, q in zip(who, each):
                c0 = pos[i]; found = {c0: 0} if ctr else {}
                for a, b in product(range(-q, q + 1), repeat=2):
                    c, d = (c0[0] + a, c0[1] + b), dist(a, b)
                    if torus: c = wrap(c)
                    if d is None or d > q or c not in cap or c == c0: continue
                    found[c] = min(d, found.get(c, d))
                want += [(*c, d, *c0) for c, d in found.items()]; occ += list(found)
            a = pl.Series(who, dtype=pl.UInt64); R_ = rad or rnd.choice([each, pl.Series(each), np.array(each)])
            cols = ["dim_0", "dim_1", "radius", "dim_0_center", "dim_1_center"]
            assert sorted(g.get_neighborhood(R_, agents=a, include_center=ctr).select(cols).rows()) == sorted(want), "neighborhood"
            assert sorted(set(g.get_neighbors(R_, agents=a, include_center=ctr)["agent_id"])) == sorted(i for i in pos if pos[i] in occ), "neighbors"
    check()
    for _ in range(steps):
        try: step()
        except Exception as e:
            return log[-1] if log else "?", f"{type(e).__name__}: {str(e)[:90]!r}", log[-4:]
        try: check()
        except Exception as e: return log[-1], f"after: {type(e).__name__}: {str(e).splitlines()[0][:90] if str(e) else ''}", log[-4:]
    DONE.update(log)
    return None

DONE = Counter()
OPS = "sort shuffle select select select_func select_n set_scalar set_add set_list set_multi set_dup df_reverse df_with add remove discard remove_dup registry_remove do_bump do_birth do_birth_place do_die do_mix do_copy copy registry_copy place place move do_walk oob to_empty to_available grid_remove swap set_cap grid_copy neigh neigh".split()
if __name__ == "__main__":
    n, first, steps = (list(map(int, sys.argv[1:])) + [0, 25][len(sys.argv) - 2:])[:3]
    print(mf.__file__, pl.__version__); fails = Counter(); ex = {}
    for seed in range(first, first + n):
        r = run(seed, steps)
        if r: fails[r[:2]] += 1; ex.setdefault(r[:2], (seed, r[2]))
    print(f"{n} seeds x {steps} steps, failing seeds: {sum(fails.values())}")
    print("done:", dict(DONE.most_common()))
    for k, c in fails.most_common(40): print(c, *k, "| seed", *ex[k])
