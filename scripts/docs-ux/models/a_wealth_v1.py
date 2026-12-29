"""(a) wealth exchange, first attempt from the docs only."""
import polars as pl
from mesa_frames import AgentSet, DataCollector, Model


class MoneyAgents(AgentSet):
    def __init__(self, n, model):
        super().__init__(model)
        self += pl.DataFrame({"wealth": pl.ones(n, eager=True)})

    def step(self):
        self.select(self.wealth > 0)
        receivers = self.df.sample(n=len(self.active_agents), with_replacement=True)
        self["active", "wealth"] -= 1
        income = receivers.group_by("unique_id").len()
        self[income, "wealth"] += income["len"]


class MoneyModel(Model):
    def __init__(self, n, seed=None):
        super().__init__(seed)
        self.sets += MoneyAgents(n, self)
        self.dc = DataCollector(self, model_reporters={
            "total": lambda m: m.sets["MoneyAgents"].df["wealth"].sum(),
            "zero": lambda m: (m.sets["MoneyAgents"].df["wealth"] == 0).sum()})

    def step(self):
        self.sets.do("step")
        self.dc.collect()


for i in range(3):
    m = MoneyModel(1000, seed=42)
    for _ in range(50):
        m.step()
    print(m.dc.data["model"].tail(1).select("step", "total", "zero"))
print(m.sets["MoneyAgents"].df.head(2), m.steps)
