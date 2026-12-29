import sys, hashlib, polars as pl
from mesa_frames import AgentSet, Model
h = lambda x: hashlib.md5(str(x).encode()).hexdigest()[:8]
class A(AgentSet):
    def step(self): pass
def make(seed=42, n=1000):
    m = Model(seed=seed); a = A(m); a.add({"w": list(range(n))}); a.select(a["w"] >= 0); return a
class Money(AgentSet):           # README.md:112-129, verbatim logic
    def step(self): self.do("give_money")
    def give_money(self):
        self.select(self.wealth > 0)
        other_agents = self.df.sample(n=len(self.active_agents), with_replacement=True)
        self["active", "wealth"] -= 1
        new_wealth = other_agents.group_by("unique_id").len()
        self[new_wealth, "wealth"] += new_wealth["len"]
def money():
    m = Model(seed=42); a = Money(m); a += pl.DataFrame({"wealth": pl.ones(1000, eager=True)}); m.sets += a
    for _ in range(10): m.step()
    return h(a.df["wealth"].to_list())
a = make(); print("unique_id      ", h(a.index.to_list()))
a.shuffle(); print("shuffle        ", h(a.df["w"].to_list()))
b = make(); b.select(n=10); print("select(n=10)   ", h(sorted(b.active_agents["w"])))
c = make(); print("random.integers", h(c.random.integers(0, 100, 10).tolist()))
print("README model   ", money())
