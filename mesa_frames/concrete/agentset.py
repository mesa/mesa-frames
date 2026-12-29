"""
Polars-based implementation of AgentSet for mesa-frames.

This module provides a concrete implementation of the AgentSet class using Polars
as the backend for DataFrame operations. It defines the AgentSet class,
which combines the abstract AbstractAgentSet functionality with Polars-specific
operations for efficient agent management and manipulation.

Classes:
    AgentSet(AbstractAgentSet, PolarsMixin):
        A Polars-based implementation of the AgentSet. This class uses Polars
        DataFrames to store and manipulate agent data, providing high-performance
        operations for large numbers of agents.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Iterator, Sequence
from typing import Any, Self, overload

import numpy as np
import polars as pl

from mesa_frames.abstract.agentset import AbstractAgentSet
from mesa_frames.concrete.mixin import PolarsMixin
from mesa_frames.types_ import AgentMask, AgentPolarsMask, IntoExpr, PolarsIdsLike
from mesa_frames.utils import copydoc
import mesa_frames


@copydoc(AbstractAgentSet)
class AgentSet(AbstractAgentSet, PolarsMixin):
    """Polars-based implementation of AgentSet."""

    _df: pl.DataFrame
    _copy_with_method: dict[str, tuple[str, list[str]]] = {
        "_df": ("clone", []),
    }
    _copy_only_reference: list[str] = ["_model", "_mask"]
    _mask: pl.Series

    def __init__(
        self, model: mesa_frames.concrete.model.Model, name: str | None = None
    ) -> None:
        """Initialize a new AgentSet.

        Parameters
        ----------
        model : mesa_frames.concrete.model.Model
            The model that the agent set belongs to.
        name : str | None
            Name for this agent set. If None, the class name is used.
        """
        self._model = model
        self._name = name if name is not None else self.__class__.__name__
        self._df = pl.DataFrame(schema={"unique_id": pl.Int64})
        self._mask = pl.Series(dtype=pl.Boolean)

    def rename(self, new_name: str) -> Self:
        if self in self.model.sets and any(
            s is not self and s.name == new_name for s in self.model.sets
        ):
            raise ValueError(f"The model already has an agent set named '{new_name}'.")
        self._name = new_name
        return self

    def add(self, agents: pl.DataFrame | Sequence[Any] | dict[str, Any]) -> Self:
        """Add agents to the AgentSet.

        Parameters
        ----------
        agents : pl.DataFrame | Sequence[Any] | dict[str, Any]
            The agents to add: a DataFrame or dict with a column per attribute, or
            the values of one agent in the order of the columns. They get a new
            ``unique_id``.

        Returns
        -------
        Self
            The updated AgentSet.
        """
        if isinstance(agents, AbstractAgentSet):
            raise TypeError(
                "AgentSet.add() does not accept AgentSet objects. "
                "Extract the DataFrame with agents.df.drop('unique_id') first."
            )
        elif isinstance(agents, pl.DataFrame):
            if "unique_id" in agents.columns:
                raise ValueError("Dataframe should not have a unique_id column.")
            new_agents = agents
        elif isinstance(agents, dict):
            if "unique_id" in agents:
                raise ValueError("Dictionary should not have a unique_id key.")
            new_agents = pl.DataFrame(agents)
        else:  # Sequence
            columns = [col for col in self._df.columns if col != "unique_id"]
            if not columns:
                raise ValueError(
                    "Cannot add a sequence to an empty AgentSet. Use a DataFrame or dict with column names."
                )
            if len(agents) != len(columns):
                raise ValueError(
                    f"Length of data ({len(agents)}) must match the number of columns in the AgentSet (excluding unique_id): {len(columns)}"
                )
            new_agents = pl.DataFrame([list(agents)], schema=columns, orient="row")

        new_agents = new_agents.with_columns(
            self.model._new_ids(len(new_agents)).alias("unique_id")
        )
        self._df = self._concat(self._df, new_agents)
        # Keep the existing selection and mark the appended agents as active.
        self._mask = self._mask.extend_constant(True, len(new_agents))
        return self

    @overload
    def contains(self, agents: int) -> bool: ...

    @overload
    def contains(self, agents: PolarsIdsLike) -> pl.Series: ...

    def contains(self, agents: PolarsIdsLike) -> bool | pl.Series:
        if isinstance(agents, (pl.Series, Collection)):
            return pl.Series(agents, dtype=pl.Int64).is_in(self.index.implode())
        return agents in self.index

    def do(
        self,
        method_name: str,
        *args: Any,
        return_results: bool = False,
        **kwargs: Any,
    ) -> Self | Any:
        result = getattr(self, method_name)(*args, **kwargs)
        return result if return_results else self

    def get(
        self,
        attr_names: IntoExpr | Iterable[IntoExpr] | None = None,
        mask: AgentPolarsMask = None,
    ) -> pl.Series | pl.DataFrame:
        df = self._get_masked_df(mask)
        if attr_names is None:
            return df.drop("unique_id")
        df = df.select(attr_names)
        if isinstance(attr_names, (str, pl.Expr)) and df.width == 1:
            return df.to_series()
        return df

    def discard(self, agents: PolarsIdsLike | AgentMask) -> Self:
        if agents is None:
            return self
        return self.remove(self._get_bool_mask(agents))

    def remove(self, agents: PolarsIdsLike | AgentMask) -> Self:
        if agents is not None:
            ids = self._get_masked_df(agents)["unique_id"]
            self.df = self._df.filter(~self.index.is_in(ids.implode()))
        return self

    def _free_cells(self, ids: pl.Series) -> None:
        """Take agents off the grid, unless this is a copy of the set in the model."""
        if self.model._space is not None and any(s is self for s in self.model.sets):
            self.model.space.remove_agents(ids)

    def set(
        self,
        attr_names: str | Collection[str] | dict[str, Any] | None = None,
        values: Any | None = None,
        mask: AgentPolarsMask = None,
    ) -> Self:
        if attr_names is None:
            attr_names = [col for col in self._df.columns if col != "unique_id"]
        if isinstance(attr_names, dict):
            columns = attr_names
        elif isinstance(attr_names, str):
            columns = {attr_names: values}
        elif isinstance(values, pl.DataFrame):
            columns = {name: values[name] for name in attr_names}
        elif isinstance(values, np.ndarray) and values.ndim == 2:
            columns = dict(zip(attr_names, values.T, strict=True))
        elif isinstance(values, (list, tuple)) and len(values) == len(attr_names):
            columns = dict(zip(attr_names, values))
        elif isinstance(values, Collection) and not isinstance(values, str):
            raise ValueError(
                "For several columns, use a DataFrame, a list with the values of each "
                "column, or one value for all."
            )
        else:
            columns = dict.fromkeys(attr_names, values)
        if "unique_id" in columns:
            raise ValueError("The unique_id of agents can't be changed.")

        if self._df.width == 1 and len(self) == 0 and mask is None:
            # A new set: these values are the first agents
            new_agents = pl.DataFrame()
            for name, value in columns.items():
                column = self._to_column(name, value, len(new_agents))
                new_agents = new_agents.with_columns(column) if new_agents.width else column.to_frame()  # fmt: skip
            return self.add(new_agents)

        masked_df = self._get_masked_df(mask)
        if (
            isinstance(values, pl.DataFrame)
            and "unique_id" in values.columns
            and not values["unique_id"].equals(masked_df["unique_id"])
        ):
            raise ValueError("The values are for other agents, or in another order.")
        masked_df = masked_df.with_columns(
            self._to_column(name, value, len(masked_df))
            for name, value in columns.items()
        )
        # Text stays a category
        masked_df = masked_df.cast(
            {
                name: dtype
                for name, dtype in self._df.schema.items()
                if dtype in (pl.Enum, pl.Categorical)
                and masked_df.schema[name] == pl.String
            }
        )
        if mask is not None:
            b_mask = self._get_bool_mask(mask)
            if b_mask.sum() != len(masked_df):
                raise ValueError("Some agents are in the mask more than once.")
            masked_df = self.index.to_frame().join(
                self._concat(self._df.filter(~b_mask), masked_df),
                on="unique_id",
                how="left",
                maintain_order="left",
            )
        self._df = masked_df
        return self

    @staticmethod
    def _to_column(name: str, values: Any, n: int) -> pl.Series | pl.Expr:
        """Turn a value for one column into a column of ``n`` values."""
        if isinstance(values, pl.Expr):
            return values.alias(name)
        if isinstance(values, pl.DataFrame):
            if values.width != 1:
                raise ValueError(f"'{name}' takes one column, got {values.columns}.")
            values = values.to_series()
        if isinstance(values, (pl.Series, Collection)) and not isinstance(values, str):
            return pl.Series(name, values)
        # Through a Series, because a literal would make integers Int32
        return pl.Series(name, [values]).new_from_index(0, n)

    @staticmethod
    def _concat(old: pl.DataFrame, new: pl.DataFrame) -> pl.DataFrame:
        """Put two parts of the agents below each other, with the types of ``old``.

        Integers become floats if needed, but nothing else changes type.
        """
        casts = {}
        for name, dtype in new.schema.items():
            have = old.schema.get(name, dtype)
            same_kind = have.base_type() == dtype.base_type()
            if have == dtype or pl.Null in (have, dtype):
                continue
            if (
                (have.is_integer() and dtype.is_integer())
                or (have.is_float() and dtype.is_numeric())
                or (have in (pl.Enum, pl.Categorical) and dtype == pl.String)
                or (same_kind and not have.is_nested())
            ):
                casts[name] = have
            elif not same_kind and not (have.is_numeric() and dtype.is_float()):
                raise TypeError(f"'{name}' has values of type {have}, not {dtype}.")
        return pl.concat([old, new.cast(casts)], how="diagonal_relaxed")

    def select(
        self,
        mask: AgentPolarsMask = None,
        filter_func: Callable[[Self], pl.Series | pl.Expr] | None = None,
        n: int | None = None,
        negate: bool = False,
    ) -> Self:
        mask = self._get_bool_mask(mask)
        if filter_func:
            mask = mask & self._get_bool_mask(filter_func(self))
        if n is not None:
            ids = self.index.filter(mask).sample(n, seed=self._draw_seed())
            mask = self.index.is_in(ids.implode())
        self._mask = ~mask if negate else mask
        return self

    def shuffle(self) -> Self:
        self.df = self._df.sample(fraction=1, shuffle=True, seed=self._draw_seed())
        return self

    def sort(
        self,
        by: str | Sequence[str],
        ascending: bool | Sequence[bool] = True,
        **kwargs: Any,
    ) -> Self:
        if isinstance(ascending, bool):
            descending = not ascending
        else:
            descending = [not a for a in ascending]
        self.df = self._df.sort(by=by, descending=descending, **kwargs)
        return self

    def _draw_seed(self) -> int:
        """Draw a seed for a Polars function from the generator of the model."""
        return int(self.rng.integers(np.iinfo(np.int32).max))

    def _normalize_mask(self, mask: AgentPolarsMask) -> pl.Series:
        """Turn any mask into a boolean value for each agent, or into a Series of ids."""
        if isinstance(mask, str):
            if mask == "active":
                return self._mask
            if mask != "all":
                raise KeyError(f"'{mask}' is not a mask. Use 'all' or 'active'.")
            mask = None
        if mask is None:
            return pl.repeat(True, len(self), dtype=pl.Boolean, eager=True)
        if isinstance(mask, pl.Expr):
            if self._df.width == 1 and len(self) == 0:
                return pl.Series(dtype=pl.Boolean)  # No columns to refer to yet
            mask = self._df.with_columns(_mask=mask)["_mask"]
        elif isinstance(mask, pl.DataFrame):
            if "unique_id" in mask.columns:
                mask = mask["unique_id"]
            elif mask.dtypes == [pl.Boolean]:
                mask = mask.to_series()
            else:
                raise KeyError(
                    "DataFrame must have a 'unique_id' column or a single boolean column."
                )
        elif not isinstance(mask, pl.Series):
            mask = pl.Series(mask if isinstance(mask, Collection) else [mask])

        if mask.dtype == pl.Boolean:
            if len(mask) != len(self):
                raise ValueError(
                    f"The mask has {len(mask)} values for {len(self)} agents."
                )
            return mask.fill_null(False)
        if mask.null_count():
            raise ValueError("Some ids in the mask are missing.")
        if len(mask) > 0 and not mask.dtype.is_integer():
            raise TypeError(f"A mask has booleans or agent ids, not {mask.dtype}.")
        return mask.cast(pl.Int64)

    def _get_bool_mask(self, mask: AgentPolarsMask = None) -> pl.Series:
        """Return a boolean value for each agent. Unknown ids are ignored."""
        mask = self._normalize_mask(mask)
        return mask if mask.dtype == pl.Boolean else self.index.is_in(mask.implode())

    def _get_masked_df(self, mask: AgentPolarsMask = None) -> pl.DataFrame:
        """Return the masked agents, in the order of the ids if the mask has ids."""
        if mask is None:
            return self._df
        mask = self._normalize_mask(mask)
        if mask.dtype == pl.Boolean:
            return self._df.filter(mask)
        if not mask.is_in(self.index.implode()).all():
            raise KeyError("Some 'unique_id' of mask are not present in this AgentSet.")
        return mask.to_frame("unique_id").join(
            self._df, on="unique_id", how="left", maintain_order="left"
        )

    def __setattr__(self, name: str, value: Any) -> None:
        # Otherwise ``agents.wealth += 1`` makes an attribute that hides the column
        df = self.__dict__.get("_df")
        if df is not None and name in df.columns and not hasattr(type(self), name):
            raise AttributeError(
                f"'{name}' is a column. Use agents['{name}'] = ... to change it."
            )
        if name == "_df" and (hidden := self.__dict__.keys() & set(value.columns)):
            raise AttributeError(
                f"The attributes {sorted(hidden)} would hide the columns with that name."
            )
        super().__setattr__(name, value)

    def __getattr__(self, key: str) -> Any:
        super().__getattr__(key)
        if key in self._df.columns:
            return self._df[key]
        raise AttributeError(
            f"'{type(self).__name__}' has no attribute or column '{key}'"
        )

    def __iter__(self) -> Iterator[dict[str, Any]]:
        return self._df.iter_rows(named=True)

    def __len__(self) -> int:
        return len(self._df)

    @property
    def df(self) -> pl.DataFrame:
        return self._df

    @df.setter
    def df(self, agents: pl.DataFrame) -> None:
        if "unique_id" not in agents.columns:
            raise KeyError("DataFrame must have a unique_id column.")
        old, new = self.index, agents["unique_id"]
        if not new.equals(old, check_dtypes=True):
            if new.dtype != pl.Int64:
                raise TypeError(f"unique_id must be Int64, not {new.dtype}.")
            if new.null_count() or not new.is_in(old.implode()).all():
                raise ValueError(
                    "The DataFrame has agents that are not in this AgentSet. "
                    "Add new agents with add(), which gives them an id."
                )
            if new.n_unique() != len(new):
                raise ValueError("Some agents are in the DataFrame more than once.")
            # The selection follows the agents, and removed agents leave the grid
            active = old.filter(self._mask)
            if len(new) < len(old):
                self._free_cells(old.filter(~old.is_in(new.implode())))
            self._mask = new.is_in(active.implode())
        self._df = agents

    @property
    def active_agents(self) -> pl.DataFrame:
        return self.df.filter(self._mask)

    @active_agents.setter
    def active_agents(self, mask: AgentPolarsMask) -> None:
        self.select(mask=mask)

    @property
    def inactive_agents(self) -> pl.DataFrame:
        return self.df.filter(~self._mask)

    @property
    def index(self) -> pl.Series:
        return self._df["unique_id"]

    @property
    def name(self) -> str:
        """Return the name of the AgentSet."""
        return self._name

    @name.setter
    def name(self, value: str) -> None:
        """Set the name of the AgentSet."""
        self.rename(value)
