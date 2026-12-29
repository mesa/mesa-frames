"""Ageing with births and deaths: a cheap update of everybody, about 3% deaths and 3% births per step.

Agents don't influence each other, so activation order can't matter and all versions have the same distribution.
"""
import numpy as np
import polars as pl
from common import impl, mesa_impls, step_mesa

MAX_AGE = 100
DEATH = 0.02
BIRTH = 0.0307  # keeps the expected population constant


class Stats:
    def stats(self):
        a = np.asarray(self.ages())
        return {"n": len(a), "mean_age": float(a.mean()), "newborn": float((a == 0).mean()), "max": int(a.max())}


@impl("numpy", "independent")
class NP(Stats):
    def __init__(self, n, seed):
        self.rng = np.random.default_rng(seed)
        self.age = self.rng.integers(MAX_AGE, size=n)
        self.ids = np.arange(n)
        self.next_id = n

    def step(self):
        age = self.age + 1
        n = len(age)
        lives = (age < MAX_AGE) & (self.rng.random(n) >= DEATH)
        births = np.count_nonzero(lives & (self.rng.random(n) < BIRTH))
        self.age = np.concatenate([age[lives], np.zeros(births, np.int64)])
        self.ids = np.concatenate([self.ids[lives], np.arange(self.next_id, self.next_id + births)])
        self.next_id += births

    def ages(self):
        return self.age


@impl("polars", "independent")
class PL(Stats):
    def __init__(self, n, seed):
        self.rng = np.random.default_rng(seed)
        self.df = pl.DataFrame({"unique_id": np.arange(n), "age": self.rng.integers(MAX_AGE, size=n)})
        self.next_id = n

    def step(self):
        n = len(self.df)
        df = self.df.with_columns(pl.col("age") + 1).filter(
            pl.col("age") < MAX_AGE, pl.Series(self.rng.random(n)) >= DEATH
        )
        births = self.rng.binomial(len(df), BIRTH)
        babies = pl.DataFrame(
            {"unique_id": np.arange(self.next_id, self.next_id + births), "age": np.zeros(births, np.int64)}
        )
        self.next_id += births
        self.df = pl.concat([df, babies])

    def ages(self):
        return self.df["age"].to_numpy()


def _frames():
    from mesa_frames import AgentSet, Model

    class Docs(AgentSet):
        """The calls the guide and tutorials teach: self[col] += x, discard(frame), add(frame)."""

        def __init__(self, n, model):
            super().__init__(model)
            self += pl.DataFrame({"age": self.random.integers(MAX_AGE, size=n)})

        def step(self):
            self["age"] += 1
            dies = self.df.filter((pl.col("age") >= MAX_AGE) | (pl.Series(self.random.random(len(self))) < DEATH))
            self.discard(dies)
            births = self.random.binomial(len(self), BIRTH)
            self.add(pl.DataFrame({"age": np.zeros(births, np.int64)}))

    class Fast(Docs):
        """Public API only: one write of the frame, then add(). select() resets the selection to the new length."""

        def step(self):
            self.df = self.df.with_columns(pl.col("age") + 1).filter(
                pl.col("age") < MAX_AGE, pl.Series(self.random.random(len(self))) >= DEATH
            )
            self.select()
            births = self.random.binomial(len(self), BIRTH)
            self.add(pl.DataFrame({"age": np.zeros(births, np.int64)}))

    def model(cls):
        class M(Model, Stats):
            def __init__(self, n, seed):
                super().__init__(seed)
                self.sets += cls(n, self)

            def step(self):
                self.sets.do("step")

            def ages(self):
                return self.sets[0].df["age"].to_numpy()

        return M

    impl("mf_docs", "independent")(model(Docs))
    impl("mf_fast", "independent")(model(Fast))


def _mesa():
    import mesa

    class Person(mesa.Agent):
        def __init__(self, model, age):
            super().__init__(model)
            self.age = age

        def step(self):
            self.age += 1
            if self.age >= MAX_AGE or self.random.random() < DEATH:
                self.remove()
            elif self.random.random() < BIRTH:
                type(self)(self.model, 0)

    def model(cls):
        class M(mesa.Model, Stats):
            def __init__(self, n, seed):
                super().__init__(rng=seed)
                cls.create_agents(self, n, age=self.rng.integers(MAX_AGE, size=n).tolist())

            def step(self):
                self.agents.do("step")

            advance = step_mesa

            def ages(self):
                return [a.age for a in self.agents]

        return M

    impl("mesa", "independent")(model(Person))

    if mesa.__version__.startswith("4"):
        from mesa.experimental.data_collection import AgentColumn

        class PersonCol(Person):
            age = AgentColumn(int, default=0)

        class Cols(mesa.Model, Stats):
            def __init__(self, n, seed):
                super().__init__(rng=seed)
                PersonCol.create_agents(self, n, age=self.rng.integers(MAX_AGE, size=n).tolist())

            def step(self):
                table = self.agent_tables[PersonCol]
                table.update(lambda t: {"age": t["age"] + 1})
                age = table["age"]
                dies = (age >= MAX_AGE) | (self.rng.random(len(age)) < DEATH)
                agents = table.agents
                for i in np.flatnonzero(dies).tolist():
                    agents[i].remove()
                births = int(self.rng.binomial(np.count_nonzero(~dies), BIRTH))
                PersonCol.create_agents(self, births, age=0)

            advance = step_mesa

            def ages(self):
                return self.agent_tables[PersonCol]["age"]

        impl("col_table", "independent")(Cols)


mesa_impls(_mesa, _frames)
