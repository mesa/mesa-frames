import polars as pl
from mesa_frames import AgentSet, DataCollector, Model


class MoneyAgents(AgentSet):
    def __init__(self, n, model):
        super().__init__(model)
        self += pl.DataFrame({"wealth": [1] * n})

    def step(self):
        givers = self.df.filter(pl.col("wealth") > 0)["unique_id"]
        receivers = self.random.choice(self.df["unique_id"], size=len(givers))
        # An agent can receive several coins, so add them up first
        income = pl.DataFrame({"unique_id": receivers}).group_by("unique_id").len()
        self[givers, "wealth"] -= 1
        self[income["unique_id"], "wealth"] += income["len"]


class MoneyModel(Model):
    def __init__(self, n, seed=None):
        super().__init__(seed)
        self.sets += MoneyAgents(n, self)
        self.datacollector = DataCollector(
            self,
            model_reporters={
                "broke": lambda m: (m.sets["MoneyAgents"].df["wealth"] == 0).sum()
            },
        )

    def step(self):
        self.sets.do("step")
        self.datacollector.collect()


model = MoneyModel(10_000, seed=42)
for _ in range(100):
    model.step()

print(model.datacollector.data["model"].select("step", "broke").tail(3))
