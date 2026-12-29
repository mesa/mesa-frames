from mesa_frames import AgentSet, Model
class T(AgentSet):
    def step(self): pass
a = T(Model(seed=1)); a.add({"w": [5, 6], "active": [True, True]}); a.select(a["w"] > 0); a["active"] = False
print(a.df.drop("unique_id").to_dict(as_series=False))
