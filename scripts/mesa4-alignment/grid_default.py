import stubs, polars as pl, mesa_frames as mf
class A(mf.AgentSet):
    def __init__(s,m): super().__init__(m); s+=pl.DataFrame({"w":[1]*10})
    def step(s): pass
for cap in (None,1,5):
    for meth in ("place_to_empty","place_to_available"):
        m=mf.Model(1); m.sets+=A(m); g=mf.Grid(m,[10,10],capacity=cap)
        try: getattr(g,meth)(m.sets); print(cap,meth,"ok",len(g.agents))
        except Exception as e: print(cap,meth,type(e).__name__,e)
