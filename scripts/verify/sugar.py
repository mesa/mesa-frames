import sys, warnings; warnings.simplefilter("ignore")
import numpy as np, polars as pl
from examples.sugarscape_ig.backend_frames.model import Sugarscape, AntsParallel
class Freed(AntsParallel):
    def _remove_starved(self):
        s=self.df.filter(pl.col("sugar")<=0)
        if len(s): self.space.remove_agents(s["unique_id"])
        super()._remove_starved()
def go(cls,seed,n):
    m=Sugarscape(agent_type=cls,n_agents=n,width=40,height=40,seed=seed); m.run(60)
    d=m.datacollector.data["model"]; f=m.space.cells
    return [d["agents_alive"][-1], d["total_sugar"][-1], d["mean_sugar"][-1], d["gini"][-1], len(m.space.agents)-len(m.sets[0])]
if len(sys.argv)>1:
    print(*[go(AntsParallel,s,400) for s in (1,2)]); sys.exit()
for n in (400,800):
    A=np.array([go(AntsParallel,s,n) for s in range(20)]); B=np.array([go(Freed,s,n) for s in range(20)])
    print("agents",n,"20 seeds, 60 steps")
    for i,k in enumerate(["alive","total","mean","gini","ghosts"]):
        d=A[:,i]-B[:,i]; print(f"  {k:7} shipped {A[:,i].mean():10.3f} freed {B[:,i].mean():10.3f} diff {d.mean():9.3f} ({100*d.mean()/max(B[:,i].mean(),1e-9):.1f}%) t={d.mean()/(d.std(ddof=1)/20**.5+1e-12):.1f}, shipped lower in {(d<0).sum()}/20")
