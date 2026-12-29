"""Same seeds on both trees: shipped examples and the advanced tutorial (its code up to the comparison section)."""
import sys, warnings, types, time, pathlib; warnings.simplefilter("ignore")
import polars as pl, mesa_frames as mf
print(mf.__file__, pl.__version__)
from examples.boltzmann_wealth.backend_frames import MoneyModel
from examples.sugarscape_ig.backend_frames.model import Sugarscape, AntsParallel
def sig(m): d=m.datacollector.data["model"]; return d.drop("seed","batch",strict=False).tail(1).rows()[0]
for s in (1,2):
    t=time.perf_counter(); m=MoneyModel(5000,seed=s); m.run(50); print("boltzmann",s,sig(m), m.sets[0].df["wealth"].sum(), file=sys.stdout); print(f"  {time.perf_counter()-t:.2f} s")
class Freed(AntsParallel):
    def _remove_starved(self):
        s=self.df.filter(pl.col("sugar")<=0)
        if len(s): self.space.remove_agents(s["unique_id"])
        super()._remove_starved()
def go(M,cls,s,n=400,k=60,w=40):
    t=time.perf_counter(); m=M(agent_type=cls,n_agents=n,width=w,height=w,seed=s); m.run(k); t=time.perf_counter()-t
    return tuple(round(x,4) if isinstance(x,float) else x for x in sig(m)), f"ghosts {len(m.space.agents)-len(m.sets[0])}", f"{t:.2f} s"
for s in (1,2) if "tut" not in sys.argv else (): print("sugarscape shipped",s,*go(Sugarscape,AntsParallel,s)); print("sugarscape freed  ",s,*go(Sugarscape,Freed,s))
src=(pathlib.Path(mf.__file__).parents[1]/"docs/general/tutorials/3_advanced_tutorial.py").read_text(encoding="utf-8").splitlines()
cut=next(i for i,l in enumerate(src) if l.startswith("GRID_WIDTH")); 
sys.modules["tut"]=types.ModuleType("tut"); ns=sys.modules["tut"].__dict__; exec(compile("\n".join(src[:cut-1]).replace("cache=True","cache=False"),"tut","exec"),ns)
for c in ("AntsSequential","AntsNumba","AntsParallel"):
    try: print("tutorial",c,*go(ns["Sugarscape"],ns[c],42,100,60,20))
    except Exception as e: print("tutorial",c,type(e).__name__,str(e)[:150])
