import polars as pl
from mesa_frames import AgentSet, Model
class A(AgentSet):
    def step(self): pass
def t(n,f):
    a=A(Model(1))
    try: f(a); r=a.df.drop("unique_id").to_dict(as_series=False), len(a.active_agents)
    except Exception as e: r=f"RAISES {type(e).__name__}: {str(e).splitlines()[0][:90]}"
    print(f"{n:22}",r)
t("dict series,scalar",lambda a:a.set({"w":[1,2],"k":0}))
t("dict scalar,series",lambda a:a.set({"k":0,"w":[1,2]}))
t("expr",lambda a:a.set("w",pl.lit(3)))
def g(a): a["k"]=0; a["w"]=[1,2]
t("scalar then series",g)
def g(a): a["w"]=[1,2]; a["k"]=0
t("series then scalar",g)
def g(a): a["w"]=pl.DataFrame({"x":[1,2]})
t("DataFrame value",g)
