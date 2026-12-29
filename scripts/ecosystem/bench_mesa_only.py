import gc,time,statistics,sys,mesa
class A(mesa.Agent):
    def __init__(s, m): super().__init__(m); s.wealth = 1
    def step(s):
        if s.wealth > 0:
            o = s.random.choice(s.model.lst); o.wealth += 1; s.wealth -= 1
class M(mesa.Model):
    def __init__(s, n):
        super().__init__(rng=1); s.lst = [A(s) for _ in range(n)]
    def step(s): s.agents.shuffle_do("step")
    def total(s): return sum(a.wealth for a in s.agents)

print("python",sys.version.split()[0],"mesa",mesa.__version__)
for n in (100,1_000,10_000,100_000,1_000_000):
    gc.collect(); m=M(n); ts=[]
    run=(lambda: m.run_for(1)) if mesa.__version__.startswith("4") else m.step
    for i in range(12 if n<1_000_000 else 6):
        t=time.perf_counter(); run(); ts.append(time.perf_counter()-t)
    print(f"{n:>9} mesa objects {1000*statistics.median(ts[1:]):10.3f} ms/step",flush=True)
