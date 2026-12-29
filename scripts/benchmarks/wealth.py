"""Wealth exchange without space: everyone with money gives 1 to a random agent."""
import numpy as np
import polars as pl
from common import impl, mesa_impls, step_mesa


class Stats:
    def stats(self):
        w = np.asarray(self.wealth())
        return {"total": int(w.sum()), "broke": float((w == 0).mean()), "max": int(w.max()), "sd": float(w.std())}


@impl("numpy", "simultaneous")
class NP(Stats):
    def __init__(self, n, seed):
        self.w = np.ones(n, np.int64)
        self.rng = np.random.default_rng(seed)

    def step(self):
        gives = self.w > 0
        to = self.rng.integers(len(self.w), size=np.count_nonzero(gives))
        self.w += np.bincount(to, minlength=len(self.w)) - gives

    def wealth(self):
        return self.w


@impl("polars", "simultaneous")
class PL(Stats):
    """DataFrame code with ids and a join, without mesa-frames."""

    def __init__(self, n, seed):
        self.rng = np.random.default_rng(seed)
        self.df = pl.DataFrame({"unique_id": np.arange(n), "wealth": np.ones(n, np.int64)})

    def step(self):
        givers = (self.df["wealth"] > 0).sum()
        gains = (
            self.df.select(pl.col("unique_id").sample(givers, with_replacement=True, seed=int(self.rng.integers(2**31))))
            .group_by("unique_id").len()
        )
        self.df = self.df.join(gains, on="unique_id", how="left", maintain_order="left").select(
            "unique_id",
            pl.col("wealth") - (pl.col("wealth") > 0).cast(pl.Int64) + pl.col("len").fill_null(0).cast(pl.Int64),
        )

    def wealth(self):
        return self.df["wealth"].to_numpy()


def _frames():
    from mesa_frames import AgentSet, Model

    class Readme(AgentSet):
        """README quick start, unchanged."""

        def __init__(self, n, model):
            super().__init__(model)
            self += pl.DataFrame({"wealth": pl.ones(n, eager=True)})

        def give_money(self):
            self.select(self.wealth > 0)
            other_agents = self.df.sample(n=len(self.active_agents), with_replacement=True)
            self["active", "wealth"] -= 1
            new_wealth = other_agents.group_by("unique_id").len()
            self[new_wealth, "wealth"] += new_wealth["len"]

        def step(self):
            self.do("give_money")

    class Example(AgentSet):
        """examples/boltzmann_wealth/backend_frames.py, MoneyAgents."""

        def __init__(self, n, model):
            super().__init__(model)
            self += pl.DataFrame({"wealth": pl.Series(np.ones(n, dtype=np.int64))})

        def step(self):
            self.select(pl.col("wealth") > 0)
            if len(self.active_agents) == 0:
                return
            recipients = self.df.sample(
                n=len(self.active_agents), with_replacement=True,
                seed=int(self.random.integers(np.iinfo(np.int32).max)),
            )
            gains = recipients.group_by("unique_id").len()
            self.df = (
                self.df.join(gains, on="unique_id", how="left")
                .with_columns(
                    (
                        pl.col("wealth")
                        + pl.when(pl.col("wealth") > 0).then(-1).otherwise(0)
                        + pl.col("len").fill_null(0)
                    ).alias("wealth")
                )
                .drop("len")
            )

    class Fast(AgentSet):
        """Public API only: rows by position, one write of the whole column."""

        def __init__(self, n, model):
            super().__init__(model)
            self += pl.DataFrame({"wealth": np.ones(n, np.int64)})

        def step(self):
            wealth = self.df["wealth"].to_numpy()
            gives = wealth > 0
            to = self.random.integers(len(wealth), size=np.count_nonzero(gives))
            new = wealth - gives + np.bincount(to, minlength=len(wealth))
            self.df = self.df.with_columns(pl.Series("wealth", new))

    class Draft(AgentSet):
        """The example of drafts/README.md."""

        def __init__(self, n, model):
            super().__init__(model)
            self += pl.DataFrame({"wealth": [1] * n})

        def step(self):
            givers = self.df.filter(pl.col("wealth") > 0)["unique_id"]
            receivers = self.random.choice(self.df["unique_id"], size=len(givers))
            income = pl.DataFrame({"unique_id": receivers}).group_by("unique_id").len()
            self[givers, "wealth"] -= 1
            self[income["unique_id"], "wealth"] += income["len"]

    def model(cls):
        class M(Model, Stats):
            def __init__(self, n, seed):
                super().__init__(seed)
                self.sets += cls(n, self)

            def step(self):
                self.sets.do("step")

            def wealth(self):
                return self.sets[0].df["wealth"].to_numpy()

        return M

    impl("mf_readme", "simultaneous")(model(Readme))
    impl("mf_draft", "simultaneous")(model(Draft))
    impl("mf_example", "simultaneous")(model(Example))
    impl("mf_fast", "simultaneous")(model(Fast))


def _mesa():
    import mesa

    class Money(mesa.Agent):
        def __init__(self, model):
            super().__init__(model)
            self.wealth = 1

        def step(self):
            if self.wealth > 0:
                other = self.random.choice(self.model.everyone)
                other.wealth += 1
                self.wealth -= 1

    def model(cls):
        class M(mesa.Model, Stats):
            def __init__(self, n, seed):
                super().__init__(rng=seed)
                cls.create_agents(self, n)
                self.everyone = self.agents.to_list()  # a fixed population: look it up once

            def step(self):
                self.agents.shuffle_do("step")

            advance = step_mesa

            def wealth(self):
                return [a.wealth for a in self.agents]

        return M

    impl("mesa", "sequential")(model(Money))

    if mesa.__version__.startswith("4"):
        from mesa.experimental.data_collection import AgentColumn

        class MoneyCol(Money):
            wealth = AgentColumn(int, default=1)

            def __init__(self, model):
                mesa.Agent.__init__(self, model)

        impl("col_agents", "sequential")(model(MoneyCol))

        class Cols(mesa.Model, Stats):
            def __init__(self, n, seed):
                super().__init__(rng=seed)
                MoneyCol.create_agents(self, n)

            def give(self, table):
                wealth = table["wealth"]
                gives = wealth > 0
                to = self.rng.integers(len(wealth), size=np.count_nonzero(gives))
                return {"wealth": wealth - gives + np.bincount(to, minlength=len(wealth))}

            def step(self):
                self.agent_tables[MoneyCol].update(self.give)

            advance = step_mesa

            def wealth(self):
                return self.agent_tables[MoneyCol]["wealth"]

        impl("col_table", "simultaneous")(Cols)


mesa_impls(_mesa, _frames)
