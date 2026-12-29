"""(a) wealth exchange: mesa-frames."""
import mesa_frames
import polars as pl
from mesa_frames import AgentSet, DataCollector, Model


class MoneyAgents(AgentSet):
    def __init__(self, n, model):
        super().__init__(model)
        self += pl.DataFrame({"wealth": [1] * n})

    def step(self):
        givers = self.df.filter(pl.col("wealth") > 0)["unique_id"]
        receivers = self.random.choice(self.df["unique_id"], size=len(givers))
        income = pl.DataFrame({"unique_id": receivers}).group_by("unique_id").len()
        self[givers, "wealth"] -= 1
        self[income["unique_id"], "wealth"] += income["len"]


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


if __name__ == "__main__":
    z = []
    for seed in range(20):
        m = MoneyModel(1000, seed=seed)
        for _ in range(200):
            m.step()
        d = m.dc.data["model"]; z.append(d["zero"][-1]); assert d["total"][-1] == 1000
    print("agents without money after 200 steps, mean of 20 seeds:", sum(z) / 20, "seed 0 twice:", z[0], end=" ")
    m = MoneyModel(1000, seed=0)
    for _ in range(200): m.step()
    print(m.dc.data["model"]["zero"][-1])
