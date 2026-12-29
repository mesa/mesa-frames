import polars as pl
from mesa_frames import AgentSetPolars, ModelDF


class People(AgentSetPolars):
    def __init__(self, n, model):
        super().__init__(model)
        self += pl.DataFrame({"unique_id": pl.arange(n, eager=True), "wealth": [1] * n})

    def step(self):
        self["wealth"] += 1


class MyModel(ModelDF):
    def __init__(self, n, seed=None):
        super().__init__(seed)
        self.agents += People(n, self)


model = MyModel(5, seed=1)
model.step()
print(model.get_agents_of_type(People).agents)
