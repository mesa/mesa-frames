"""SIR in households and workplaces: two group-bys and two joins per step.

Everybody decides on the state at the start of the step, in all versions, so they are the same model.
"""
import numpy as np
import polars as pl
from common import impl, mesa_impls, step_mesa

HOME, WORK, RECOVER = 0.03, 0.15, 0.1
S, I, R = 0, 1, 2


def population(n, rng):
    return {
        "home": rng.integers(max(1, n // 3), size=n),
        "work": rng.integers(max(1, n // 20), size=n),
        "state": (rng.random(n) < 0.05).astype(np.int64),
    }


class Stats:
    def stats(self):
        s = np.asarray(self.health())
        return {"S": float((s == S).mean()), "I": float((s == I).mean()), "R": float((s == R).mean())}


@impl("numpy", "simultaneous")
class NP(Stats):
    def __init__(self, n, seed):
        self.rng = np.random.default_rng(seed)
        p = population(n, self.rng)
        self.home, self.work, self.state = p["home"], p["work"], p["state"]

    def step(self):
        self.state = new_state(self.home, self.work, self.state, self.rng)

    def health(self):
        return self.state


def new_state(home, work, state, rng):
    ill = state == I
    ill_home = np.bincount(home, ill)[home]
    share_work = (np.bincount(work, ill) / np.maximum(np.bincount(work), 1))[work]
    p = 1 - (1 - HOME) ** ill_home * np.exp(-WORK * share_work)
    u = rng.random(len(state))
    new = state.copy()
    new[(state == S) & (u < p)] = I
    new[ill & (u < RECOVER)] = R
    return new


def joined(df, u):
    """The step in DataFrame style: group-by, join, one expression."""
    ill = pl.col("state") == I
    per_home = df.group_by("home").agg(ill.sum().alias("ill_home"))
    per_work = df.group_by("work").agg(ill.mean().alias("share_work"))
    p = 1 - (1 - HOME) ** pl.col("ill_home") * (-WORK * pl.col("share_work")).exp()
    return (
        df.join(per_home, on="home", how="left")
        .join(per_work, on="work", how="left")
        .with_columns(pl.Series("u", u))
        .with_columns(
            pl.when((pl.col("state") == S) & (pl.col("u") < p)).then(I)
            .when(ill & (pl.col("u") < RECOVER)).then(R)
            .otherwise(pl.col("state")).cast(pl.Int64).alias("state")
        )
        .drop("ill_home", "share_work", "u")
    )


@impl("polars", "simultaneous")
class PL(Stats):
    def __init__(self, n, seed):
        self.rng = np.random.default_rng(seed)
        self.df = pl.DataFrame({"unique_id": np.arange(n), **population(n, self.rng)})

    def step(self):
        self.df = joined(self.df, self.rng.random(len(self.df)))

    def health(self):
        return self.df["state"].to_numpy()


def _frames():
    from mesa_frames import AgentSet, Model

    class People(AgentSet):
        """The guide's network contagion pattern: join, group-by, expression, self.df = ..."""

        def __init__(self, n, model):
            super().__init__(model)
            self += pl.DataFrame(population(n, self.random))

        def step(self):
            self.df = joined(self.df, self.random.random(len(self)))


    class Fast(People):
        """Public API only: counts with NumPy, one write of the column."""

        def step(self):
            home, work, state = (self.df[c].to_numpy() for c in ("home", "work", "state"))
            self.df = self.df.with_columns(pl.Series("state", new_state(home, work, state, self.random)))

    def model(cls):
        class M(Model, Stats):
            def __init__(self, n, seed):
                super().__init__(seed)
                self.sets += cls(n, self)

            def step(self):
                self.sets.do("step")

            def health(self):
                return self.sets[0].df["state"].to_numpy()

        return M

    impl("mf_docs", "simultaneous")(model(People))
    impl("mf_fast", "simultaneous")(model(Fast))


def _mesa():
    import mesa

    class Person(mesa.Agent):
        def __init__(self, model, home, work, state):
            super().__init__(model)
            self.home = home
            self.work = work
            self.state = state

        def step(self):
            if self.state == S:
                model = self.model
                stay_healthy = model.safe_home[self.home] * model.safe_work[self.work]
                if self.random.random() >= stay_healthy:
                    self.state = I
            elif self.state == I and self.random.random() < RECOVER:
                self.state = R

    class M(mesa.Model, Stats):
        def __init__(self, n, seed):
            super().__init__(rng=seed)
            p = population(n, self.rng)
            Person.create_agents(self, n, **{k: v.tolist() for k, v in p.items()})
            self.staff = np.bincount(p["work"])
            self.homes = max(1, n // 3)

        def step(self):
            # count once per group, then everybody looks up the group
            ill = [a for a in self.agents if a.state == I]
            ill_home = np.bincount(np.array([a.home for a in ill], int), minlength=self.homes)
            ill_work = np.bincount(np.array([a.work for a in ill], int), minlength=len(self.staff))
            self.safe_home = ((1 - HOME) ** ill_home).tolist()
            self.safe_work = np.exp(-WORK * ill_work / np.maximum(self.staff, 1)).tolist()
            self.agents.do("step")

        advance = step_mesa

        def health(self):
            return [a.state for a in self.agents]

    impl("mesa", "simultaneous")(M)

    if mesa.__version__.startswith("4"):
        from mesa.experimental.data_collection import AgentColumn

        class PersonCol(mesa.Agent):
            home = AgentColumn(int, default=0)
            work = AgentColumn(int, default=0)
            state = AgentColumn(int, default=S)

            def __init__(self, model, home, work, state):
                super().__init__(model)
                self.home, self.work, self.state = home, work, state

        class Cols(mesa.Model, Stats):
            def __init__(self, n, seed):
                super().__init__(rng=seed)
                PersonCol.create_agents(self, n, **{k: v.tolist() for k, v in population(n, self.rng).items()})

            def step(self):
                self.agent_tables[PersonCol].update(
                    lambda t: {"state": new_state(t["home"], t["work"], t["state"], self.rng)}
                )

            advance = step_mesa

            def health(self):
                return self.agent_tables[PersonCol]["state"]

        impl("col_table", "simultaneous")(Cols)


mesa_impls(_mesa, _frames)
