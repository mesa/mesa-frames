"""Give 1 coin to each sampled receiver, the way a new user (or pandas/NumPy user) would write it."""
import polars as pl, mesa_frames
from mesa_frames import AgentSet, Model
class Money(AgentSet):
    def __init__(self, n, model):
        super().__init__(model); self += pl.DataFrame({"wealth": [1]*n})
    def step(self):
        receivers = self.df.sample(n=len(self), with_replacement=True, seed=1)
        self[receivers["unique_id"], "wealth"] += 1
m = Model(1); m.sets += Money(10, m)
s = m.sets["Money"]
for _ in range(8):
    print("agents:", len(s), "distinct ids:", s.df["unique_id"].n_unique(), "total wealth:", s.df["wealth"].sum(), flush=True)
    if len(s) > 5000: print("stopped: population exploded"); break
    m.sets.do("step")
