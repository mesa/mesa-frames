"""(a) where the README step spends time, vs a plain df write in the same AgentSet; (b) grid movement; (c) peak memory."""
import sys, time, statistics, cProfile, pstats, ctypes, ctypes.wintypes as W
import numpy as np, polars as pl, mesa_frames
from mesa_frames import AgentSet, Model, Grid
def rss():
    class C(ctypes.Structure):
        _fields_=[("cb",W.DWORD),("f",W.DWORD)]+[(n,ctypes.c_size_t) for n in "PeakWorkingSetSize WorkingSetSize a b c d e g".split()]
    c=C(); c.cb=ctypes.sizeof(c)
    k=ctypes.windll.kernel32; k.GetCurrentProcess.restype=W.HANDLE
    ctypes.windll.psapi.GetProcessMemoryInfo(W.HANDLE(k.GetCurrentProcess()),ctypes.byref(c),c.cb); return c.PeakWorkingSetSize/1e6
def med(f,k=8):
    ts=[]
    for i in range(k):
        t=time.perf_counter(); f(); ts.append(time.perf_counter()-t)
    return 1000*statistics.median(ts[1:])
class Money(AgentSet):
    def __init__(self,n,model):
        super().__init__(model); self+=pl.DataFrame({"wealth":np.ones(n,np.int64)})
    def step(self): self.readme()
    def readme(self):
        self.select(self.wealth>0)
        o=self.df.sample(n=len(self.active_agents),with_replacement=True)
        self["active","wealth"]-=1
        nw=o.group_by("unique_id").len()
        self[nw,"wealth"]+=nw["len"]
    def direct(self):
        w=self.df["wealth"].to_numpy(); d=w>0
        got=np.bincount(self.random.integers(len(w),size=int(d.sum())),minlength=len(w))
        self.df=self.df.with_columns(pl.col("wealth")-pl.Series(d.astype(np.int64))+pl.Series(got))
what=sys.argv[1]
if what=="time":
    for n in (1_000,100_000,1_000_000):
        m=Model(1); a=Money(n,m); m.sets+=a
        print(f"n={n}: README API {med(a.readme):.2f} ms/step; same AgentSet, direct df write {med(a.direct):.2f} ms/step")
    pr=cProfile.Profile(); m=Model(1); a=Money(100,m); m.sets+=a; a.readme(); pr.enable()
    for i in range(100): a.readme()
    pr.disable(); st=pstats.Stats(pr); print("100 agents, 100 steps: total s", round(st.total_tt,3))
    st.sort_stats("tottime").print_stats(6)
    for n in (1_000,10_000,100_000):
        side=int((n*2)**0.5)+1
        class W_(AgentSet):
            def step(s): pass
            def __init__(s,model):
                super().__init__(model); s+=pl.DataFrame({"w":np.ones(n,np.int64)})
        m=Model(1); a=W_(m); m.sets+=a; m.space=Grid(m,[side,side],capacity=1)
        t=time.perf_counter(); m.space.place_to_empty(a); p=1000*(time.perf_counter()-t)
        print(f"grid {side}x{side}, {n} agents: place_to_empty {p:.1f} ms; move_to_empty {med(lambda: m.space.move_to_empty(a),5):.1f} ms; get_neighborhood {med(lambda: m.space.get_neighborhood(radius=1,agents=a),5):.1f} ms")
else:
    base=rss(); n=1_000_000
    if what=="mf":
        m=Model(1); a=Money(n,m); m.sets+=a; a.direct()
    else:
        import mesa
        class A(mesa.Agent):
            def __init__(s,m): super().__init__(m); s.wealth=1
        m=mesa.Model(rng=1); [A(m) for _ in range(n)]
    print(what,"1e6 agents, 1 int attribute: peak working set increase", round(rss()-base), "MB")
