"""(c) wolves, sheep and grass: births, deaths, two agent types. Marked W = workaround not in the docs."""
import polars as pl
from mesa_frames import AgentSet, DataCollector, Grid, Model

XY = ["dim_0", "dim_1"]


class Animals(AgentSet):
    gain = birth = 0.0

    def __init__(self, n, model):
        super().__init__(model)
        self += pl.DataFrame({"energy": self.random.uniform(0, 2 * self.gain, n)})
        self.select()  # W: on main remove() raises ShapeError unless select() ran once (fixed by #212)

    def move(self):
        # random neighbouring cell: there is no helper, so build and sample the options by hand
        cells = self.space.get_neighborhood(radius=1, agents=self.df["unique_id"])
        cells = cells.unique(["dim_0_center", "dim_1_center", *XY], maintain_order=True)
        options = self.pos.join(cells, left_on=XY, right_on=["dim_0_center", "dim_1_center"], suffix="_new")
        pos = options.with_columns(u=pl.Series(self.random.random(options.height))).sort("u").unique("unique_id", keep="first", maintain_order=True)
        self.space.move_agents(pos["unique_id"], pos.select(pl.col("dim_0_new").alias("dim_0"), pl.col("dim_1_new").alias("dim_1")))
        self["energy"] -= 1.0

    def die(self, ids):
        self.space.remove_agents(ids)  # W: the grid is not told when a set removes agents
        self.remove(ids)

    def starve(self):
        ids = self.df.filter(pl.col("energy") < 0)["unique_id"]
        if len(ids):
            self.die(ids)

    def reproduce(self):
        parents = self.df.filter(pl.Series(self.random.random(len(self))) < self.birth)["unique_id"]
        if parents.is_empty():
            return
        self[parents, "energy"] = self[parents, "energy"] / 2
        where = self.pos.join(pl.DataFrame({"unique_id": parents}), on="unique_id")
        energy = self[where["unique_id"], "energy"]
        self.add(pl.DataFrame({"energy": energy}))
        babies = self.df["unique_id"].tail(len(energy))  # W: add() does not return the new ids
        self.model.sets.replace({self.name: self})  # W: refresh the registry, else place_agents() raises
        self.space.place_agents(babies, where.select(XY))


class Sheep(Animals):
    gain, birth = 4.0, 0.04

    def step(self):
        if not len(self): return
        self.move()
        grass = self.model.grass
        here = self.pos.join(grass.filter(pl.col("wait") == 0), on=XY).unique(XY, maintain_order=True)
        if here.height:
            self[here["unique_id"], "energy"] += self.gain
            self.model.grass = grass.join(here.select(*XY, eaten=pl.lit(True)), on=XY, how="left", maintain_order="left").with_columns(
                wait=pl.when(pl.col("eaten")).then(30).otherwise(pl.col("wait"))).drop("eaten")
        self.starve(); self.reproduce()


class Wolves(Animals):
    gain, birth = 20.0, 0.05

    def step(self):
        if not len(self): return
        self.move()
        sheep = self.model.sets["Sheep"]
        if len(sheep):
            w = self.pos.unique(XY, maintain_order=True); s = sheep.pos.unique(XY, maintain_order=True)
            meals = w.join(s, on=XY, suffix="_prey")
            if meals.height:
                self[meals["unique_id"], "energy"] += self.gain
                sheep.die(meals["unique_id_prey"])
        self.starve(); self.reproduce()


class WolfSheep(Model):
    def __init__(self, sheep=100, wolves=50, size=20, seed=None):
        super().__init__(seed)
        self.space = Grid(self, (size, size), torus=False, capacity=1000)  # W: capacity=None crashes placement, torus loses neighbours
        self.grass = pl.DataFrame([(x, y) for x in range(size) for y in range(size)], schema=XY, orient="row").with_columns(
            wait=pl.Series(self.random.integers(0, 30, size * size) * self.random.integers(0, 2, size * size)).cast(pl.Int32))
        self.sets += Sheep(sheep, self)
        self.sets += Wolves(wolves, self)
        self.space.place_to_available(self.sets)
        self.dc = DataCollector(self, model_reporters={"sheep": lambda m: len(m.sets["Sheep"]), "wolves": lambda m: len(m.sets["Wolves"])})

    def step(self):
        self.grass = self.grass.with_columns(wait=(pl.col("wait") - 1).clip(0))
        self.sets.do("step")
        self.dc.collect()
        assert self.space.agents.height == sum(len(self.sets[n]) for n in ("Sheep", "Wolves")), "grid and sets disagree"


if __name__ == "__main__":
    import warnings; warnings.simplefilter("ignore")
    for seed in (1, 2, 3):
        m = WolfSheep(seed=seed)
        for _ in range(60): m.step()
        d = m.dc.data["model"]; print("seed", seed, d["sheep"][::10].to_list(), d["wolves"][::10].to_list())
