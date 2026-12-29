"""(b) SIR on a grid, blind first attempt from docs only."""
import polars as pl
from mesa_frames import AgentSet, DataCollector, Grid, Model

class People(AgentSet):
    def __init__(self, n, n_infected, model):
        super().__init__(model)
        self += pl.DataFrame({"state": ["I"] * n_infected + ["S"] * (n - n_infected)})

    def step(self):
        infected = self.df.filter(pl.col("state") == "I")
        nb = self.space.get_neighbors(radius=1, agents=infected["unique_id"])
        print(nb.head(3))
        raise SystemExit

class SIR(Model):
    def __init__(self, n, width, height, n_infected=5, seed=None):
        super().__init__(seed)
        self.space = Grid(self, (width, height), capacity=1)
        self.sets += People(n, n_infected, self)
        self.space.place_to_empty(self.sets)
    def step(self):
        self.sets.do("step")
SIR(100, 20, 20, seed=1).step()
