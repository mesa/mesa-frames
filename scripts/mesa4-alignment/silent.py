"""Mesa 4 habits that do something else in mesa-frames without an error."""
import stubs, mesa, mesa_frames as mf, polars as pl
class A(mf.AgentSet):
    def __init__(s,m): super().__init__(m); s+=pl.DataFrame({"w":[3,1,2,5]})
    def step(s): s["w"]=s["w"]+1
def new():
    m=mf.Model(1); m.sets+=A(m); return m,m.sets["A"]
m,a=new(); r=a.select(pl.col("w")>2); print("select: same object?", r is a, "len", len(r), "active", len(r.active_agents))
r=a.shuffle(); print("shuffle inplace default:", r is a); r=a.sort("w"); print("sort:", r is a, a["w"].to_list())
r=m.sets.shuffle(); print("registry.shuffle inplace default:", r is m.sets)
class P(mesa.Agent):
    def __init__(s,m,w): super().__init__(m); s.w=w
mm=mesa.Model(rng=1); P.create_agents(mm,4,[3,1,2,5]); s=mm.agents
r=s.select(lambda x:x.w>2); print("Mesa select: same object?", r is s, len(r), len(s)); print("Mesa sort default:", [x.w for x in s.sort("w")])
m.running=False; m.stop=True; m.time=5; print("mesa-frames accepts model.time=5 and stop=True silently")
m,a=new(); m.step(); m.step(); print("mesa-frames step() twice: steps",m.steps,"w",a["w"].to_list())
m,a=new(); a.do("step", mask=pl.col("w")>2); print("do(mask) w:",a["w"].to_list())
