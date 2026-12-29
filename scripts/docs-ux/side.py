import sys,time; sys.path.insert(0,"<review>/scripts/docs-ux"); sys.argv=["x"]
import re,importlib.util
src=open("<review>/scripts/docs-ux/tut/2_introductory_tutorial.py",encoding="utf8").read()
src=src[:src.index("# Compare mesa and mesa-frames implementations")].replace("model = MoneyModel(1000, MoneyAgents)\nmodel.run_model(100)\n","").replace("wealth_dist = list(model.sets.df.values())[0]","").replace('print(wealth_dist.select(pl.col("wealth")).describe())',"")
ns={"__name__":"t"}; exec(compile(src,"t","exec"),ns)
class Fair(ns["MesaMoneyModel"]):
    def __init__(s,n): super().__init__(n); s.pool=list(s.agents)
class A(ns["MesaMoneyAgent"]):
    def step(s):
        if s.wealth>0: o=s.model.random.choice(s.model.pool); o.wealth+=1; s.wealth-=1
class Fair(ns["MesaMoneyModel"]):
    def __init__(s,n): ns["mesa"].Model.__init__(s); [A(s) for _ in range(n)]; s.pool=list(s.agents)
for n in (1000,2000,5000,10000,20000):
    r=[]
    for f in (lambda:Fair(n),lambda:ns["MoneyModel"](n,ns["MoneyAgentsConcise"]),lambda:ns["MoneyModel"](n,ns["MoneyAgentsNative"])):
        t=[]
        for _ in range(3): m=f(); a=time.perf_counter(); m.run_model(100); t.append(time.perf_counter()-a)
        r.append(round(min(t),3))
    print(n,"mesa (cached list), concise, native:",r,flush=True)
