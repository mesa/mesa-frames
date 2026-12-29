import warnings; warnings.simplefilter("ignore")
import polars as pl
from mesa_frames import AgentSet, Model
class A(AgentSet):
    def step(self): pass
def new():
    a=A(Model(1)); a["w"]=pl.Series([1,2,3,4]); return a
def t(n,f):
    try: r=f(new())
    except Exception as e: r=f"RAISES {type(e).__name__}: {str(e).splitlines()[0]}"
    print(f"{n:34}",r)
def f(a): a.select(a["w"]>2); a.sort("w",ascending=False); return a.active_agents["w"].to_list()
t("Series mask, sort (want 4,3)",f)
def f(a): a.select(pl.col("w")>2); a.sort("w",ascending=False); return a.active_agents["w"].to_list()
t("Expr mask, sort (want 4,3)",f)
def f(a): a.select(a["w"]>2); a.sort("w",ascending=False); a["active","w"]=0; return a.df["w"].to_list()
t("..then set active (want 0,0,2,1)",f)
def f(a): a.select(a["w"]>2); a["active","w"]-=1; a["active","w"]-=1; return a.df["w"].to_list()
t("active -=1 twice (want 1,2,1,2)",f)
def f(a): a.select(pl.col("w")>2); a.add({"w":[1,9]}); return a.active_agents["w"].to_list()
t("Expr mask, add",f)
def f(a): a.select(a["w"]>2); a.add({"w":[1,9]}); return a.active_agents["w"].to_list()
t("Series mask, add",f)
def f(a): a.select(); a.add({"w":[1,9]}); return a.active_agents["w"].to_list()
t("select() then add",f)
def f(a): a.select(a["w"]>2); a.sort("w",ascending=False); a.add({"w":[7]}); return a.active_agents["w"].to_list()
t("Series, sort, add (want 4,3,7)",f)
