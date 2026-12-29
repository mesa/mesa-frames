"""
Collect data of the model and its agents while the model runs.

Usage:
    from mesa_frames import DataCollector

    class MyModel(Model):
        def __init__(self, rng=None):
            super().__init__(rng=rng)
            self.sets += People(100, self)
            self.datacollector = DataCollector(
                self,
                model_reporters={"total": lambda m: m.sets["People"]["wealth"].sum()},
                agent_reporters={"wealth": "wealth"},
            )

        def step(self):
            self.sets.do("step")
            self.datacollector.collect()

    model = MyModel(rng=42)
    model.run_for(10)
    model.datacollector.data["agent"]
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import polars as pl

from mesa_frames.concrete.agentset import AgentSet
from mesa_frames.concrete.model import Model


class DataCollector:
    """Collect data of the model and its agents, in memory or in files."""

    def __init__(
        self,
        model: Model,
        model_reporters: dict[str, Callable] | None = None,
        agent_reporters: dict[str, str | Callable] | None = None,
        trigger: Callable[[Any], bool] | None = None,
        storage: Literal["memory", "csv", "parquet"] = "memory",
        storage_uri: str | Path | None = None,
    ) -> None:
        """Create a DataCollector.

        Parameters
        ----------
        model : Model
            The model to collect data from.
        model_reporters : dict[str, Callable] | None
            A function of the model for each column of the model data.
        agent_reporters : dict[str, str | Callable] | None
            For each column of the agent data, the name of a column of the agents, or a
            function of an agent set that returns a Series with a value per agent. The
            function is called for each set, and can return None to skip a set. Agents
            of sets that don't have a column get a missing value.
        trigger : Callable[[Any], bool] | None
            A function of the model that says if ``collect`` collects. Without one,
            it always does.
        storage : Literal["memory", "csv", "parquet"]
            Where ``flush`` writes to. With "memory", read the data from ``data``.
        storage_uri : str | Path | None
            The folder for the files. It is created if needed, and can't have data
            files of another run.

        Raises
        ------
        FileExistsError
            If the folder has data files already.
        """
        self._model = model
        self._reporters = {
            "model": model_reporters or {},
            "agent": agent_reporters or {},
        }
        self._trigger = trigger
        self._storage = storage
        self._frames: dict[str, list[pl.DataFrame]] = {"model": [], "agent": []}
        self._time: float | None = None
        self._batch = 0  # Counts the collections at the same model time
        self._n_files = {"model": 0, "agent": 0}
        self._seen_columns: set[str] = set()  # Columns that an agent set has had
        self._agent_types: dict[str, Any] = {}  # Of the collected columns

        taken = {"time", "seed", "batch", "agent_set", "unique_id"}
        if clash := taken & {*self._reporters["model"], *self._reporters["agent"]}:
            raise ValueError(f"The data has these columns already: {sorted(clash)}.")
        if storage not in ("memory", "csv", "parquet"):
            raise ValueError(f"storage is 'memory', 'csv' or 'parquet', not {storage}.")
        if storage != "memory":
            if storage_uri is None:
                raise ValueError(f"storage='{storage}' needs a folder as storage_uri.")
            self._folder = Path(storage_uri)
            for kind in self._frames:
                for path in self._folder.glob(f"{kind}_*.{storage}"):
                    raise FileExistsError(
                        f"{path} exists already. Use another folder for each run."
                    )

    @property
    def seed(self) -> str:
        """The seed of the model, as text because it can be a very large number."""
        seed = self._model.rng.bit_generator.seed_seq
        # Seeds spawned from the same one differ only in their spawn key
        return ":".join(map(str, [seed.entropy, *seed.spawn_key]))

    def collect(self, force: bool = False) -> None:
        """Collect the data now, unless the trigger returns False.

        Parameters
        ----------
        force : bool
            Collect without asking the trigger, for example at the end of a run.

        Raises
        ------
        KeyError
            If no agent set has ever had a column that is reported by name.
        TypeError
            If a column of the agent data gets values of another kind than before,
            such as text after numbers.
        """
        if not (force or self._trigger is None or self._trigger(self._model)):
            return
        if self._time != self._model.time:
            self._time, self._batch = self._model.time, 0
        run = [
            pl.lit(self._time).alias("time"),
            pl.lit(self.seed).alias("seed"),
            pl.lit(self._batch, pl.Int64).alias("batch"),
        ]
        frames = []
        if self._reporters["model"]:
            row = {k: f(self._model) for k, f in self._reporters["model"].items()}
            frames.append(("model", pl.DataFrame([row]).select(*run, pl.all())))
        if self._reporters["agent"]:
            for agentset in self._model.sets:
                if columns := self._collect_agents(agentset):
                    agents = agentset.index.to_frame().with_columns(**columns)
                    name = pl.lit(agentset.name).alias("agent_set")
                    frames.append(("agent", agents.select(*run, name, pl.all())))
            self._check_columns_exist()
            self._agent_types = self._check_types(
                [frame for kind, frame in frames if kind == "agent"]
            )
        # Only now, so that an error in a reporter leaves no half collection
        for kind, frame in frames:
            self._frames[kind].append(frame)
        self._batch += 1

    def _collect_agents(self, agentset: AgentSet) -> dict[str, pl.Series | None]:
        """Return the reported columns of a set, or nothing if it has none of them."""
        columns = {}
        for name, reporter in self._reporters["agent"].items():
            if isinstance(reporter, str):
                if reporter in agentset.df.columns:
                    columns[name] = agentset.df[reporter]
                continue
            values = reporter(agentset)
            if values is None:
                continue
            if not isinstance(values, pl.Series) or len(values) != len(agentset):
                raise TypeError(
                    f"The agent reporter '{name}' must return a Series with a value for "
                    f"each of the {len(agentset)} agents in '{agentset.name}'."
                )
            columns[name] = values
        # The same columns for each set, in the order of the reporters
        return columns and {
            name: columns.get(name) for name in self._reporters["agent"]
        }

    def _check_columns_exist(self) -> None:
        """Raise if no set ever had a reported column, unless one has no columns yet."""
        columns = [agentset.df.columns for agentset in self._model.sets]
        self._seen_columns.update(*columns)
        if any(len(names) == 1 for names in columns):
            return
        for reporter in self._reporters["agent"].values():
            if isinstance(reporter, str) and reporter not in self._seen_columns:
                raise KeyError(f"No agent set has a column '{reporter}'.")

    def _check_types(self, frames: list[pl.DataFrame]) -> dict[str, Any]:
        """Return the types of the agent columns, or raise if they don't go together.

        Without this, ``data`` would turn numbers into text.
        """

        def family(dtype: Any) -> object:
            if dtype.is_numeric():
                return "number"
            if dtype in (pl.String, pl.Categorical, pl.Enum):
                return "text"
            return dtype.base_type()

        types = dict(self._agent_types)
        for frame in frames:
            for name in self._reporters["agent"]:
                dtype = frame.schema[name]
                if dtype == pl.Null:  # A set without this column
                    continue
                first = types.setdefault(name, dtype)
                if family(first) != family(dtype):
                    raise TypeError(
                        f"The agent data '{name}' has values of type {first}, "
                        f"not {dtype}."
                    )
        return types

    @property
    def data(self) -> dict[str, pl.DataFrame]:
        """The collected data that is in memory.

        Returns
        -------
        dict[str, pl.DataFrame]
            Under "model" a row for each collection, and under "agent" a row for each
            agent and collection, with its ``agent_set`` and ``unique_id``.
        """
        return {
            kind: pl.concat(frames, how="diagonal_relaxed")
            if frames
            else pl.DataFrame()
            for kind, frames in self._frames.items()
        }

    def flush(self) -> None:
        """Write the collected data to the folder, and clear it from memory.

        Each call makes new files, such as ``model_0.csv`` and ``agent_0.csv``. If
        writing fails, the data that isn't written stays in memory.

        Raises
        ------
        ValueError
            If the storage is "memory", because there is nowhere to write to.
        FileExistsError
            If another run wrote to the same folder.
        """
        if self._storage == "memory":
            raise ValueError(
                "There is nothing to flush to with storage='memory'. "
                "Read the `data` property, or choose another storage."
            )
        self._folder.mkdir(parents=True, exist_ok=True)
        for kind, data in self.data.items():
            if data.is_empty():
                continue
            path = self._folder / f"{kind}_{self._n_files[kind]}.{self._storage}"
            with path.open("xb") as file:  # x: never overwrite
                try:
                    getattr(data, f"write_{self._storage}")(file)
                except BaseException:
                    file.close()
                    path.unlink()
                    raise
            self._frames[kind] = []
            self._n_files[kind] += 1
