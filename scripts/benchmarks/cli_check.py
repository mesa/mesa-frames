"""What do the two Sugarscape backends of benchmarks/cli.py really run? Shares of time and differences in the model."""
import cProfile, pstats, sys, io, os, time
import numpy as np
from examples.sugarscape_ig.backend_mesa import model as mm
from examples.sugarscape_ig.backend_frames import model as fm
from examples.boltzmann_wealth import backend_mesa as bm, backend_frames as bf

if sys.argv[1] == "traits":
    a = mm.Sugarscape(20000, width=300, height=300, seed=1)
    d = fm.Sugarscape(fm.AntsParallel, 20000, width=300, height=300, seed=1).sets[0].df
    for t in ("sugar", "metabolism", "vision"):
        x = np.array([getattr(g, t) for g in a.agent_list]); y = d[t].to_numpy()
        print(f"{t:11} Mesa {x.min()}-{x.max()} mean {x.mean():.2f} | mesa-frames {y.min()}-{y.max()} mean {y.mean():.2f}")
    a = mm.Sugarscape(400, width=40, height=40, seed=1); a.run(60)
    print("Mesa after 60 steps: alive", len(a.agent_list), "| still in model.agents, so collected:", len(a.agents))
    b = fm.Sugarscape(fm.AntsParallel, 400, width=40, height=40, seed=1); b.run(60)
    print("mesa-frames after 60 steps: alive", len(b.sets[0]), "| still on the grid:", len(b.space.agents))
if sys.argv[1] == "survival":
    def alive(make, seeds=12):
        r = []
        for s in range(seeds):
            r.append(make(s))
        return f"{np.mean(r):.1f} (sd {np.std(r, ddof=1):.1f})"
    def mesa_run(s, same):
        rnd = mm.mesa.Model.random if False else None
        m = mm.Sugarscape(400, width=40, height=40, seed=s)
        if same:
            rng = np.random.default_rng(s)
            for g in m.agent_list:
                g.sugar, g.metabolism, g.vision = int(rng.integers(6, 25)), int(rng.integers(2, 5)), int(rng.integers(1, 6))
        m.run(60); return len(m.agent_list)
    def frames_run(s):
        m = fm.Sugarscape(fm.AntsParallel, 400, width=40, height=40, seed=s); m.run(60); return len(m.sets[0])
    print("alive after 60 steps, 400 agents: Mesa as shipped", alive(lambda s: mesa_run(s, False)))
    print("                                  Mesa with the trait ranges of the frames backend", alive(lambda s: mesa_run(s, True)))
    print("                                  mesa-frames as shipped", alive(frames_run))
if sys.argv[1] == "shares":
    n, steps = 5000, 20
    w = int(max(20, np.ceil(n**0.5) * 2))
    def share(label, run, keys):
        p = cProfile.Profile(); p.enable(); run(); p.disable()
        st = pstats.Stats(p); total = st.total_tt
        out = []
        for k in keys:
            t = sum(v[3] for f, v in st.stats.items() if f[2] == k[0] and k[1] in f[0].replace("\\", "/"))
            out.append(f"{k[0]} {100 * t / total:.0f}%")
        print(label, "|", ", ".join(out))
    share("Sugarscape Mesa", lambda: mm.simulate(agents=n, steps=steps, width=w, height=w, seed=1), [("move", "backend_mesa"), ("_harvest_and_survive", ""), ("_regrow", ""), ("collect", "datacollection"), ("__init__", "backend_mesa/model")])
    share("Sugarscape mesa-frames", lambda: fm.simulate(agents=n, steps=steps, width=w, height=w, seed=1), [("move", "backend_frames"), ("eat", ""), ("_advance_sugar_field", ""), ("collect", "abstract/datacollector"), ("shuffle", "")])
    share("Boltzmann Mesa", lambda: bm.simulate(agents=n, steps=50, seed=1), [("shuffle", "random"), ("collect", "datacollection"), ("step", "backend_mesa")])
    share("Boltzmann mesa-frames", lambda: bf.simulate(agents=n, steps=50, seed=1), [("step", "backend_frames"), ("collect", "abstract/datacollector"), ("gini", "")])
