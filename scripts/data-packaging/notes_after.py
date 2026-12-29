import polars as pl
from mesa_frames import AgentSet, Model


class People(AgentSet):
    def __init__(self, n, model):
        super().__init__(model)
        self += pl.DataFrame({"wealth": [1] * n})

    def step(self):
        self["wealth"] += 1


class MyModel(Model):
    def __init__(self, n, seed=None):
        super().__init__(seed)
        self.sets += People(n, self)


model = MyModel(5, seed=1)
model.step()
print(model.sets["People"].df)
