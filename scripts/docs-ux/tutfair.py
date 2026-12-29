"""Tutorial 2 Mesa baseline as printed vs. with the agent list cached. 100 steps."""
import time, mesa, warnings; warnings.simplefilter("ignore")
class A(mesa.Agent):
    def __init__(s,m): super().__init__(m); s.wealth=1
    def step(s):
        if s.wealth>0:
            o=s.model.random.choice(s.model.pool); o.wealth+=1; s.wealth-=1
class M(mesa.Model):
    def __init__(s,n,cached):
        super().__init__()
        for _ in range(n): A(s)
        s.pool=list(s.agents) if cached else s.agents
    def step(s): s.agents.shuffle_do("step")
print("mesa",mesa.__version__)
for c in (False,True):
    for n in (100,1001,2000):
        m=M(n,c); t=time.perf_counter()
        for _ in range(100): m.step()
        print("cached list" if c else "as printed ",n,round(time.perf_counter()-t,3),"s",flush=True)
