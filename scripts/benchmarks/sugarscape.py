"""Sugarscape with instant growback: move, eat, starve, regrow. 4 cells per agent, no births.

The rules and the initial distributions are those of examples/sugarscape_ig/backend_frames. An agent looks along
the four axes, takes the free cell with most sugar, then the closest, then the lowest coordinates.
"sequential": agents move one by one in random order. "simultaneous": conflicts are settled in lottery rounds.
"""
import math
import os

import numpy as np
from common import impl, mesa_impls, step_mesa


def size(n):
    return max(20, math.ceil(n**0.5) * 2)


def traits(n, rng):
    return {
        "sugar": rng.integers(6, 25, size=n),
        "metabolism": rng.integers(2, 5, size=n),
        "vision": rng.integers(1, 6, size=n),
    }


class Stats:
    def stats(self):
        s = np.asarray(self.sugars())
        on_grid = self.on_grid()
        return {"alive": len(s), "mean_sugar": float(s.mean()), "sd_sugar": float(s.std()), "on_grid": on_grid}


def kernel():
    """The compiled sequential move of the advanced tutorial (docs/general/tutorials/3_advanced_tutorial.py:805-992)."""
    import numba

    os.environ.setdefault("NUMBA_CACHE_DIR", os.path.join(os.path.dirname(__file__), "numba_cache"))
    source = os.path.join(os.environ["BENCH_MAIN"], "docs/general/tutorials/3_advanced_tutorial.py")
    text = open(source, encoding="utf-8").read()
    start = text.index("@njit(cache=True)\ndef _numba_should_replace")
    code = text[start : text.index("class AntsNumba(AntsBase)")].replace("@njit(cache=True)", "@njit")
    space = {"np": np, "njit": numba.njit}
    exec(code, space)
    return space["sequential_move_numba"]


def numba_impl():
    move = kernel()

    class NB(Stats):
        def __init__(self, n, seed):
            self.rng = np.random.default_rng(seed)
            w = size(n)
            self.max_sugar = self.rng.integers(0, 5, size=(w, w))
            self.field = self.max_sugar.copy()
            t = traits(n, self.rng)
            self.sugar, self.metabolism, self.vision = t["sugar"], t["metabolism"], t["vision"]
            self.x, self.y = np.divmod(self.rng.choice(w * w, n, replace=False), w)

        def step(self):
            order = self.rng.permutation(len(self.x))
            x, y = move(self.x[order], self.y[order], self.vision[order], self.field)
            sugar = self.sugar[order] + self.field[x, y] - self.metabolism[order]
            lives = sugar > 0
            self.x, self.y, self.sugar = x[lives], y[lives], sugar[lives]
            self.metabolism, self.vision = self.metabolism[order][lives], self.vision[order][lives]
            self.field = self.max_sugar.copy()
            self.field[self.x, self.y] = 0

        def sugars(self):
            return self.sugar

        def on_grid(self):
            return len(self.x)

    impl("numba", "sequential")(NB)
    return move


def _frames():
    import polars as pl
    from examples.sugarscape_ig.backend_frames import agents as ex_agents
    from examples.sugarscape_ig.backend_frames import model as ex_model
    from mesa_frames import AgentSet, Grid, Model

    branch = os.environ.get("BENCH_TREE") == "branch"

    class Result(Stats):
        def sugars(self):
            return self.sets[0].df["sugar"].to_numpy()

        def on_grid(self):
            return len(self.space.agents)

    class NoCollector:
        """The timing is about the model, so nothing is collected, as in the Mesa versions."""

        def __init__(self, **kwargs):
            pass

        def collect(self):
            pass

    ex_model.DataCollector = NoCollector

    def example(ants):
        class M(Result, ex_model.Sugarscape):
            def __init__(self, n, seed):
                super().__init__(ants, n, width=size(n), height=size(n), seed=seed)

        return M

    if branch:
        impl("mf_branch", "simultaneous")(example(ex_agents.AntsParallel))
        return

    class FreeCells:
        """main leaves the dead on the grid; Mesa and the branch free their cells."""

        def _remove_starved(self):
            starved = self.df.filter(pl.col("sugar") <= 0)
            if not starved.is_empty():
                self.space.remove_agents(starved["unique_id"])
                self.discard(starved)

    class Parallel(FreeCells, ex_agents.AntsParallel):
        pass

    impl("mf_docs_as_shipped", "simultaneous")(example(ex_agents.AntsParallel))
    impl("mf_docs", "simultaneous")(example(Parallel))

    move = numba_impl()

    class Numba(FreeCells, ex_agents.AntsBase):
        """AntsNumba of the advanced tutorial."""

        def move(self):
            state = self.df.join(self.pos, on="unique_id", how="left")
            if state.is_empty():
                return
            agent_ids = state["unique_id"]
            dim0 = state["dim_0"].to_numpy().astype(np.int64)
            dim1 = state["dim_1"].to_numpy().astype(np.int64)
            vision = state["vision"].to_numpy().astype(np.int64)
            sugar_array = (
                self.space.cells.sort(["dim_0", "dim_1"])
                .with_columns(pl.col("sugar").fill_null(0))["sugar"]
                .to_numpy()
                .reshape(self.space.dimensions)
            )
            new_dim0, new_dim1 = move(dim0, dim1, vision, sugar_array)
            coords = pl.DataFrame({"dim_0": new_dim0.tolist(), "dim_1": new_dim1.tolist()})
            self.space.move_agents(agent_ids, coords)

    impl("mf_docs_numba", "sequential")(example(Numba))

    class Ants(AgentSet):
        """Public API only: the sugar field is a NumPy array of the model, the grid keeps the positions."""

        def __init__(self, n, model):
            super().__init__(model)
            self += pl.DataFrame(traits(n, self.random))

        def step(self):
            self.shuffle()
            field = self.model.field
            state = self.df.join(self.space.agents, left_on="unique_id", right_on="agent_id", how="left", maintain_order="left")
            x, y = move(state["dim_0"].to_numpy(), state["dim_1"].to_numpy(), state["vision"].to_numpy(), field)
            self.space.move_agents(state["unique_id"], np.column_stack([x, y]))
            sugar = state["sugar"].to_numpy() + field[x, y] - state["metabolism"].to_numpy()
            lives = sugar > 0
            if not lives.all():
                self.space.remove_agents(self.df["unique_id"].filter(~pl.Series(lives)))
            self.df = self.df.with_columns(pl.Series("sugar", sugar)).filter(pl.Series(lives))
            self.select()
            field[:] = self.model.max_sugar
            field[x[lives], y[lives]] = 0

    class Fast(Result, Model):
        def __init__(self, n, seed):
            super().__init__(seed)
            w = size(n)
            self.max_sugar = self.random.integers(0, 5, size=(w, w))
            self.field = self.max_sugar.copy()
            self.space = Grid(self, [w, w], neighborhood_type="von_neumann", capacity=1)
            self.sets += Ants(n, self)
            self.space.place_to_empty(self.sets)

        def step(self):
            self.sets.do("step")

    impl("mf_fast", "sequential")(Fast)


def _mesa():
    import mesa
    from mesa.discrete_space import CellAgent, OrthogonalVonNeumannGrid

    new = mesa.__version__.startswith("4")
    ways = [(-1, 0), (0, -1), (0, 1), (1, 0)]  # lowest coordinates first, so ties need no comparison

    class Ant(CellAgent):
        def __init__(self, model, cell, sugar, metabolism, vision):
            super().__init__(model)
            self.cell = cell
            self.sugar = sugar
            self.metabolism = metabolism
            self.vision = vision

        def move(self):
            best = self.cell
            most, near = best.sugar, 0
            vision = self.vision
            for way in ways:
                cell = self.cell
                for distance in range(1, vision + 1):
                    cell = (cell.directions if new else cell.connections).get(way)
                    if cell is None:
                        break
                    if cell.is_empty:
                        sugar = cell.sugar
                        if sugar > most or (sugar == most and distance < near):
                            best, most, near = cell, sugar, distance
            self.cell = best

        def eat(self):
            self.sugar += int(self.cell.sugar) - self.metabolism
            if self.sugar <= 0:
                self.remove()

    def model(cls):
        class M(mesa.Model, Stats):
            def __init__(self, n, seed):
                super().__init__(rng=seed)
                w = size(n)
                self.grid = OrthogonalVonNeumannGrid((w, w), torus=False, capacity=1, random=self.random)
                self.max_sugar = self.rng.integers(0, 5, size=(w, w))
                self.grid.create_property_layer("sugar", 0, dtype=int)
                self.field = self.grid.sugar if new else self.grid.sugar.data
                self.empty = self.grid.property_layers["empty"] if new else self.grid.empty.data
                self.field[:] = self.max_sugar
                cells = self.random.sample(self.grid.all_cells.cells, n)
                cls.create_agents(self, n, cells, **{k: v.tolist() for k, v in traits(n, self.rng).items()})

            def step(self):
                self.agents.shuffle_do("move")
                self.eat()
                self.field[:] = np.where(self.empty, self.max_sugar, 0)

            def eat(self):
                self.agents.do("eat")

            advance = step_mesa

            def sugars(self):
                return [a.sugar for a in self.agents]

            def on_grid(self):
                return int(np.count_nonzero(~self.empty))

        return M

    impl("mesa", "sequential")(model(Ant))

    if new:
        from mesa.experimental.data_collection import AgentColumn

        class AntCol(Ant):
            sugar = AgentColumn(int, default=0)
            metabolism = AgentColumn(int, default=0)
            vision = AgentColumn(int, default=0)

        class Cols(model(AntCol)):
            """Moving stays per agent; eating and starving use the table."""

            def eat(self):
                table = self.agent_tables[AntCol]
                agents = table.agents
                x, y = np.array([a.cell.coordinate for a in agents]).T
                table.update(lambda t: {"sugar": t["sugar"] + self.field[x, y] - t["metabolism"]})
                for i in np.flatnonzero(table["sugar"] <= 0).tolist():
                    agents[i].remove()

        impl("col_table", "sequential")(Cols)


if os.environ["BENCH_LIB"] == "none":
    numba_impl()
mesa_impls(_mesa, _frames)
