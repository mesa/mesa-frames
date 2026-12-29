"""(b) SIR on a grid with neighbour infection: Mesa 4 (synchronous, same rule)."""
import mesa
from mesa.discrete_space import FixedAgent, OrthogonalMooreGrid


class Person(FixedAgent):
    def __init__(self, model, cell, state):
        super().__init__(model)
        self.cell = cell
        self.state = self.next_state = state

    def decide(self):
        if self.state == "S":
            k = sum(a.state == "I" for a in self.cell.neighborhood.agents)
            if self.random.random() < 1 - (1 - self.model.beta) ** k:
                self.next_state = "I"
        elif self.state == "I" and self.random.random() < self.model.gamma:
            self.next_state = "R"

    def advance(self):
        self.state = self.next_state


class SIR(mesa.Model):
    def __init__(self, n=1000, width=40, height=40, n_infected=10, beta=0.1, gamma=0.1, rng=None):
        super().__init__(rng=rng)
        self.beta, self.gamma = beta, gamma
        self.grid = OrthogonalMooreGrid((width, height), capacity=1, random=self.random)
        cells = self.random.sample(list(self.grid.all_cells), n)
        Person.create_agents(self, n, cells, ["I"] * n_infected + ["S"] * (n - n_infected))
        self.dc = mesa.DataCollector(model_reporters={
            s: (lambda m, s=s: sum(a.state == s for a in m.agents)) for s in "SIR"})

    def step(self):
        self.agents.do("decide")
        self.agents.do("advance")
        self.dc.collect(self)


if __name__ == "__main__":
    print(mesa.__version__); fin = []
    for seed in range(40):
        m = SIR(rng=100 + seed)
        m.run_for(60)
        d = m.dc.get_model_vars_dataframe(); fin.append((d["R"].iloc[-1] + d["I"].iloc[-1], d["I"].max()))
    print("mean attacked, mean peak over 40 seeds:", sum(f[0] for f in fin) / 40, sum(f[1] for f in fin) / 40)
    import statistics as s; print("sd", s.stdev(float(f[0]) for f in fin), s.stdev(float(f[1]) for f in fin))
