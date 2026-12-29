"""(a) wealth exchange: Mesa 4."""
import mesa


class MoneyAgent(mesa.Agent):
    def __init__(self, model):
        super().__init__(model)
        self.wealth = 1

    def give_money(self):
        if self.wealth > 0:
            other = self.random.choice(self.model.everyone)
            other.wealth += 1
            self.wealth -= 1


class MoneyModel(mesa.Model):
    def __init__(self, n, rng=None):
        super().__init__(rng=rng)
        MoneyAgent.create_agents(self, n)
        self.everyone = self.agents.to_list()
        self.dc = mesa.DataCollector(model_reporters={
            "total": lambda m: sum(a.wealth for a in m.everyone),
            "zero": lambda m: sum(a.wealth == 0 for a in m.everyone)})

    def step(self):
        self.agents.shuffle_do("give_money")
        self.dc.collect(self)


if __name__ == "__main__":
    print(mesa.__version__)
    z = []
    for seed in range(20):
        m = MoneyModel(1000, rng=seed)
        m.run_for(200)
        d = m.dc.get_model_vars_dataframe(); z.append(int(d["zero"].iloc[-1])); assert d["total"].iloc[-1] == 1000
    print("agents without money after 200 steps, mean of 20 seeds:", sum(z) / 20, "seed 0 twice:", z[0], end=" ")
    m = MoneyModel(1000, rng=0)
    m.run_for(200)
    print(sum(a.wealth == 0 for a in m.everyone))
