"""(b) SIR on a grid with neighbour infection: mesa-frames."""
import sys

import polars as pl
from mesa_frames import AgentSet, DataCollector, Grid, Model


class People(AgentSet):
    def __init__(self, n, n_infected, model):
        super().__init__(model)
        self += pl.DataFrame({"state": ["I"] * n_infected + ["S"] * (n - n_infected)})

    def step(self):
        rng = self.random
        infected = self.df.filter(pl.col("state") == "I")["unique_id"]
        if infected.is_empty():
            return
        # Number of infected neighbours of each agent. get_neighbors() drops duplicates, so count via cells.
        cells = self.space.get_neighborhood(radius=1, agents=infected)
        exposure = (
            cells.join(self.space.agents, on=["dim_0", "dim_1"])
            .group_by("agent_id").len(name="k")
            .rename({"agent_id": "unique_id"})
        )
        p = (
            self.df.select("unique_id", "state")
            .join(exposure, on="unique_id", how="left", maintain_order="left")
            .with_columns(pl.col("k").fill_null(0), u=pl.Series(rng.random(len(self))))
        )
        beta, gamma = self.model.beta, self.model.gamma
        self["state"] = p.select(
            pl.when((pl.col("state") == "S") & (pl.col("u") < 1 - (1 - beta) ** pl.col("k"))).then(pl.lit("I"))
            .when((pl.col("state") == "I") & (pl.col("u") < gamma)).then(pl.lit("R"))
            .otherwise(pl.col("state")).alias("state")
        )["state"]


class SIR(Model):
    def __init__(self, n=1000, width=40, height=40, n_infected=10, beta=0.1, gamma=0.1, seed=None):
        super().__init__(seed)
        self.beta, self.gamma = beta, gamma
        self.space = Grid(self, (width, height), capacity=1)
        self.sets += People(n, n_infected, self)
        self.space.place_to_empty(self.sets)
        self.dc = DataCollector(self, model_reporters={
            s: (lambda m, s=s: (m.sets["People"].df["state"] == s).sum()) for s in "SIR"})

    def step(self):
        self.sets.do("step")
        self.dc.collect()


if __name__ == "__main__":
    for seed in (1, 1, 2):
        m = SIR(seed=seed)
        for _ in range(60):
            m.step()
        d = m.dc.data["model"]
        print("seed", seed, "peak I", d["I"].max(), "final S", d["S"][-1], "I", d["I"][-1], "R", d["R"][-1])
    m = SIR(seed=9)
    fin = []
    for seed in range(40):
        m = SIR(seed=100 + seed)
        for _ in range(60):
            m.step()
        d = m.dc.data["model"]; fin.append((d["R"][-1] + d["I"][-1], d["I"].max()))
    print("mean attacked, mean peak over 40 seeds:", sum(f[0] for f in fin) / 40, sum(f[1] for f in fin) / 40)
    import statistics as s; print("sd", s.stdev(f[0] for f in fin), s.stdev(f[1] for f in fin))
