"""Sugarscape example as shipped vs. the same example freeing the cells of starved agents."""
import warnings; warnings.simplefilter("ignore")
import polars as pl
from examples.sugarscape_ig.backend_frames.model import Sugarscape, AntsParallel
class Freed(AntsParallel):
    def _remove_starved(self):
        ids = self.df.filter(pl.col("sugar") <= 0)["unique_id"]
        if len(ids): self.space.remove_agents(ids); self.discard(ids)
def go(cls, seed):
    m = Sugarscape(agent_type=cls, n_agents=400, width=40, height=40, max_sugar=4, seed=seed); m.run(60)
    a = m.sets[0]; return len(a), len(m.space.agents), int(a.df["sugar"].sum())
print("seed | shipped (alive, on grid, sugar) | cells freed")
for s in range(1, 6): print(s, go(AntsParallel, s), go(Freed, s))
