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

The AgentSet class is designed to be used within Model instances or as
part of an AgentSetRegistry collection. It leverages the power of Polars for fast and
efficient data operations on agent attributes and behaviors.

Usage:
    The AgentSet class can be used directly in a model or as part of an
    AgentSetRegistry collection:

    from mesa_frames.concrete.model import Model
    from mesa_frames.concrete.agentset import AgentSet
    import polars as pl

    class MyAgents(AgentSet):
        def __init__(self, model):
            super().__init__(model)
            # Initialize with some agents
            self.add(pl.DataFrame({'id': range(100), 'wealth': 10}))

        def step(self):
            # Implement step behavior using Polars operations
            self.sets = self.sets.with_columns(new_wealth = pl.col('wealth') + 1)

    class MyModel(Model):
        def __init__(self):
            super().__init__()
            self.sets += MyAgents(self)

        def step(self):
            self.sets.step()

Features:
    - Efficient storage and manipulation of large agent populations
    - Fast vectorized operations on agent attributes
    - Support for lazy evaluation and query optimization
    - Seamless integration with other mesa-frames components

Note:
    This implementation relies on Polars, so users should ensure that Polars
    is installed and imported. The performance characteristics of this class
    will depend on the Polars version and the specific operations used.

For more detailed information on the AgentSet class and its methods,
refer to the class docstring.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Iterator, Sequence
from typing import Any, Literal, Self, overload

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
            Name for this agent set. If None, class name is used.
            Will be converted to snake_case if in camelCase.
        """
        # Model reference
        self._model = model
        # Set proposed name (no uniqueness guarantees here)
        self._name = name if name is not None else self.__class__.__name__
        # No definition of schema with unique_id, as it becomes hard to add new agents
        self._df = pl.DataFrame()
        self._mask = pl.repeat(True, len(self._df), dtype=pl.Boolean, eager=True)

    def rename(self, new_name: str, inplace: bool = True) -> Self:
        """Rename this agent set. If attached to AgentSetRegistry, delegate for uniqueness enforcement.

        Parameters
        ----------
        new_name : str
            Desired new name.

        inplace : bool
            Whether to perform the rename in place. If False, a renamed copy is
            returned, by default True.

        Returns
        -------
        Self
            The updated AgentSet (or a renamed copy when ``inplace=False``).

        Raises
        ------
        ValueError
            If name conflicts occur and delegate encounters errors.
        """
        # Respect inplace semantics consistently with other mutators
        obj = self._get_obj(inplace)

        # Always delegate to the container's accessor if available through the model's sets
        # Check if we have a model and can find the AgentSetRegistry that contains this set
        try:
            if self in self.model.sets:
                # Track the index of this set so we can retrieve the renamed copy even
                # when the registry canonicalizes the requested name.
                target_idx = next(
                    i for i, aset in enumerate(self.model.sets) if aset is self
                )
                reg = self.model.sets.rename(self, new_name, inplace=inplace)
                if inplace:
                    return self
                return reg[target_idx]
        except KeyError:
            pass

        # Fall back to local rename if isn't found in a an AgentSetRegistry
        obj._name = new_name
        return obj

    def add(
        self,
        agents: pl.DataFrame | Sequence[Any] | dict[str, Any],
        inplace: bool = True,
    ) -> Self:
        """Add agents to the AgentSet.

        Parameters
        ----------
        agents : pl.DataFrame | Sequence[Any] | dict[str, Any]
            The agents to add.
        inplace : bool
            Whether to add the agents in place, by default True.

        Returns
        -------
        Self
            The updated AgentSet.
        """
        obj = self._get_obj(inplace)
        if isinstance(agents, AbstractAgentSet):
            raise TypeError(
                "AgentSet.add() does not accept AgentSet objects. "
                "Extract the DataFrame with agents.agents.drop('unique_id') first."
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
            if len(obj._df) != 0:
                # For non-empty AgentSet, check column count
                expected_columns = len(obj._df.columns) - 1  # Exclude unique_id
                if len(agents) != expected_columns:
                    raise ValueError(
                        f"Length of data ({len(agents)}) must match the number of columns in the AgentSet (excluding unique_id): {expected_columns}"
                    )
                new_agents = pl.DataFrame(
                    [list(agents)],
                    schema=[col for col in obj._df.schema if col != "unique_id"],
                    orient="row",
                )
            else:
                # For empty AgentSet, cannot infer schema from sequence
                raise ValueError(
                    "Cannot add a sequence to an empty AgentSet. Use a DataFrame or dict with column names."
                )

        new_agents = new_agents.with_columns(
            self._generate_unique_ids(len(new_agents)).alias("unique_id")
        )

        obj._df = pl.concat([obj._df, new_agents], how="diagonal_relaxed")

        # Keep the existing selection and mark the appended agents as active.
        obj._mask = obj._mask.extend_constant(True, len(new_agents))

        return obj

    @overload
    def contains(self, agents: int) -> bool: ...

    @overload
    def contains(self, agents: PolarsIdsLike) -> pl.Series: ...

    def contains(
        self,
        agents: PolarsIdsLike,
    ) -> bool | pl.Series:
        if isinstance(agents, pl.Series):
            return agents.is_in(self._df["unique_id"])
        elif isinstance(agents, Collection) and not isinstance(agents, str):
            return pl.Series(agents, dtype=pl.UInt64).is_in(self._df["unique_id"])
        else:
            return agents in self._df["unique_id"]

    @overload
    def do(
        self,
        method_name: str,
        *args,
        mask: AgentMask | None = None,
        return_results: Literal[False] = False,
        inplace: bool = True,
        **kwargs,
    ) -> Self: ...

    @overload
    def do(
        self,
        method_name: str,
        *args,
        mask: AgentMask | None = None,
        return_results: Literal[True],
        inplace: bool = True,
        **kwargs,
    ) -> Any: ...

    def do(
        self,
        method_name: str,
        *args,
        mask: AgentMask | None = None,
        return_results: bool = False,
        inplace: bool = True,
        **kwargs,
    ) -> Self | Any:
        obj = self._get_obj(inplace)
        ids = (
            None
            if mask is None
            else obj._get_masked_df(mask).get_column("unique_id", default=None)
        )
        if ids is None or ids.n_unique() == len(obj):
            result = getattr(obj, method_name)(*args, **kwargs)
        else:
            # Run on a part with only these agents. Meanwhile the model still sees them all.
            part = object.__new__(type(obj))
            part.__dict__.update(obj.__dict__)
            b_mask = obj.index.is_in(ids.implode())
            part._df, part._mask = obj._df.filter(b_mask), obj._mask.filter(b_mask)
            result = getattr(part, method_name)(*args, **kwargs)
            obj._merge_part(part, ids)
        return result if return_results else obj

    def _merge_part(self, part: Self, ids: pl.Series) -> None:
        """Replace the agents in ``ids`` by those in ``part``. New agents go at the end."""
        order = self.index
        b_mask = order.is_in(ids.implode())
        others = self._df.filter(~b_mask)
        active = pl.concat(
            [part.index.filter(part._mask), order.filter(~b_mask & self._mask)]
        )
        df = pl.concat([part._df, others], how="diagonal_relaxed")
        self.__dict__.update(part.__dict__)
        self._df = pl.concat(
            [
                order.to_frame().join(
                    df, on="unique_id", how="inner", maintain_order="left"
                ),
                df.filter(~df["unique_id"].is_in(order.implode())),
            ],
            how="diagonal_relaxed",
        )
        self._update_mask(active)
        self._free_cells(order.filter(~order.is_in(self.index.implode())))

    def get(
        self,
        attr_names: IntoExpr | Iterable[IntoExpr] | None,
        mask: AgentPolarsMask = None,
    ) -> pl.Series | pl.DataFrame:
        masked_df = self._get_masked_df(mask)
        if attr_names is None:
            # Return all columns except unique_id
            return masked_df.select(pl.exclude("unique_id"))
        attr_names = self.df.select(attr_names).columns.copy()
        if not attr_names:
            return masked_df
        masked_df = masked_df.select(attr_names)
        if masked_df.shape[1] == 1:
            return masked_df[masked_df.columns[0]]
        return masked_df

    def discard(self, agents: PolarsIdsLike | AgentMask, inplace: bool = True) -> Self:
        if agents is None or len(self) == 0:
            return self._get_obj(inplace)
        return self.remove(self._get_bool_mask(agents), inplace=inplace)

    def remove(self, agents: PolarsIdsLike | AgentMask, inplace: bool = True) -> Self:
        if isinstance(agents, str) and agents == "active":
            agents = self.active_agents
        if agents is None or (isinstance(agents, Iterable) and len(agents) == 0):
            return self._get_obj(inplace)
        obj = self._get_obj(inplace)
        # Normalize to Series of unique_ids
        ids = obj._df_index(obj._get_masked_df(agents), "unique_id")
        # Validate presence
        if not ids.is_in(obj._df["unique_id"]).all():
            raise KeyError("Some 'unique_id' of mask are not present in this AgentSet.")
        obj._free_cells(ids)
        return obj._discard(ids)

    def _free_cells(self, ids: pl.Series) -> None:
        """Take agents off the grid, unless this is a copy of the set in the model."""
        if self.model._space is not None and any(s is self for s in self.model.sets):
            self.model.space.remove_agents(ids)

    def set(
        self,
        attr_names: str | Collection[str] | dict[str, Any] | None = None,
        values: Any | None = None,
        mask: AgentPolarsMask = None,
        inplace: bool = True,
    ) -> Self:
        obj = self._get_obj(inplace)
        masked_df = obj._get_masked_df(mask)

        if not attr_names:
            attr_names = masked_df.columns
            attr_names.remove("unique_id")

        def process_single_attr(
            masked_df: pl.DataFrame, attr_name: str, values: Any
        ) -> pl.DataFrame:
            if isinstance(values, pl.DataFrame):
                if values.width != 1:
                    raise ValueError(
                        f"'{attr_name}' takes one column, got {values.columns}."
                    )
                values_series = values.to_series()
            elif isinstance(values, (pl.Series, Collection)) and not isinstance(
                values, str
            ):
                values_series = pl.Series(values)
            else:
                values_series = pl.repeat(values, len(masked_df))
            if masked_df.width == 0 and isinstance(values_series, pl.Series):
                return values_series.to_frame(attr_name)
            return masked_df.with_columns(values_series.alias(attr_name))

        if isinstance(attr_names, str) and values is not None:
            masked_df = process_single_attr(masked_df, attr_names, values)
        elif isinstance(attr_names, Collection) and values is not None:
            if isinstance(values, pl.DataFrame):
                for attribute in attr_names:
                    masked_df = masked_df.with_columns(values[attribute])
            elif (
                isinstance(values, Collection)
                and not isinstance(values, str)
                and len(attr_names) == len(values)
            ):
                for attribute, val in zip(attr_names, values):
                    masked_df = process_single_attr(masked_df, attribute, val)
            else:
                for attribute in attr_names:
                    masked_df = process_single_attr(masked_df, attribute, values)
        elif isinstance(attr_names, dict):
            for key, val in attr_names.items():
                masked_df = process_single_attr(masked_df, key, val)
        else:
            raise ValueError(
                "attr_names must be a string, a collection of string or a dictionary with columns as keys and values."
            )
        unique_id_column = None

        if "unique_id" not in obj._df:
            unique_id_column = self._generate_unique_ids(len(masked_df)).alias(
                "unique_id"
            )
            obj._df = (
                unique_id_column.to_frame()
                if obj._df.width == 0
                else obj._df.with_columns(unique_id_column)
            )
            masked_df = masked_df.with_columns(unique_id_column)

        b_mask = obj._get_bool_mask(mask)
        if b_mask.sum() != len(masked_df):
            raise ValueError("Some agents are in the mask more than once.")
        non_masked_df = obj._df.filter(b_mask.not_())
        original_index = obj._df.select("unique_id")
        obj._df = pl.concat([non_masked_df, masked_df], how="diagonal_relaxed")
        obj._df = original_index.join(obj._df, on="unique_id", how="left")
        if unique_id_column is not None:
            obj._mask = pl.repeat(True, len(obj._df), dtype=pl.Boolean, eager=True)
        return obj

    def select(
        self,
        mask: AgentPolarsMask = None,
        filter_func: Callable[[Self], pl.Series] | None = None,
        n: int | None = None,
        negate: bool = False,
        inplace: bool = True,
    ) -> Self:
        obj = self._get_obj(inplace)
        mask = obj._get_bool_mask(mask)
        if filter_func:
            mask = mask & obj._get_bool_mask(filter_func(obj))
        if n is not None:
            mask = (obj._df["unique_id"]).is_in(
                obj._df.filter(mask).sample(
                    n, seed=obj.random.integers(np.iinfo(np.int32).max)
                )["unique_id"]
            )
        if negate:
            mask = mask.not_()
        obj._mask = mask
        return obj

    def shuffle(self, inplace: bool = True) -> Self:
        obj = self._get_obj(inplace)
        active = obj.index.filter(obj._mask)
        obj._df = obj._df.sample(
            fraction=1,
            shuffle=True,
            seed=obj.random.integers(np.iinfo(np.int32).max),
        )
        obj._update_mask(active)
        return obj

    def sort(
        self,
        by: str | Sequence[str],
        ascending: bool | Sequence[bool] = True,
        inplace: bool = True,
        **kwargs,
    ) -> Self:
        obj = self._get_obj(inplace)
        if isinstance(ascending, bool):
            descending = not ascending
        else:
            descending = [not a for a in ascending]
        active = obj.index.filter(obj._mask)
        obj._df = obj._df.sort(by=by, descending=descending, **kwargs)
        obj._update_mask(active)
        return obj

    def _get_bool_mask(
        self,
        mask: AgentPolarsMask = None,
    ) -> pl.Series:
        def bool_mask_from_series(mask: pl.Series) -> pl.Series:
            if (
                isinstance(mask, pl.Series)
                and mask.dtype == pl.Boolean
                and len(mask) == len(self._df)
            ):
                return mask.fill_null(False)
            return self._df["unique_id"].is_in(mask)

        if isinstance(mask, pl.Expr):
            if self._df.width == 0:
                return pl.Series(dtype=pl.Boolean)
            return self._df.with_columns(_mask=mask)["_mask"].fill_null(False)
        elif isinstance(mask, pl.Series):
            return bool_mask_from_series(mask)
        elif isinstance(mask, pl.DataFrame):
            if "unique_id" in mask.columns:
                return bool_mask_from_series(mask["unique_id"])
            elif len(mask.columns) == 1 and mask.dtypes[0] == pl.Boolean:
                return bool_mask_from_series(mask[mask.columns[0]])
            else:
                raise KeyError(
                    "DataFrame must have a 'unique_id' column or a single boolean column."
                )
        elif mask is None or mask == "all":
            return pl.repeat(True, len(self._df), dtype=pl.Boolean, eager=True)
        elif mask == "active":
            return self._mask
        elif isinstance(mask, Collection):
            return bool_mask_from_series(pl.Series(mask, dtype=pl.UInt64))
        else:
            return bool_mask_from_series(pl.Series([mask], dtype=pl.UInt64))

    def _get_masked_df(
        self,
        mask: AgentPolarsMask = None,
    ) -> pl.DataFrame:
        if (isinstance(mask, pl.Series) and mask.dtype == pl.Boolean) or isinstance(
            mask, pl.Expr
        ):
            return self._df.filter(mask)
        elif isinstance(mask, pl.DataFrame):
            if not mask["unique_id"].is_in(self._df["unique_id"]).all():
                raise KeyError(
                    "Some 'unique_id' of mask are not present in DataFrame 'unique_id'."
                )
            return mask.select("unique_id").join(self._df, on="unique_id", how="left")
        elif isinstance(mask, pl.Series):
            if not mask.is_in(self._df["unique_id"]).all():
                raise KeyError(
                    "Some 'unique_id' of mask are not present in DataFrame 'unique_id'."
                )
            mask_df = mask.to_frame("unique_id")
            return mask_df.join(self._df, on="unique_id", how="left")
        elif mask is None or mask == "all":
            return self._df
        elif mask == "active":
            return self._df.filter(self._mask)
        else:
            if isinstance(mask, Collection):
                mask_series = pl.Series(mask, dtype=pl.UInt64)
            else:
                mask_series = pl.Series([mask], dtype=pl.UInt64)
            if not mask_series.is_in(self._df["unique_id"]).all():
                raise KeyError(
                    "Some 'unique_id' of mask are not present in DataFrame 'unique_id'."
                )
            mask_df = mask_series.to_frame("unique_id")
            return mask_df.join(self._df, on="unique_id", how="left")

    @overload
    def _get_obj_copy(self, obj: pl.Series) -> pl.Series: ...

    @overload
    def _get_obj_copy(self, obj: pl.DataFrame) -> pl.DataFrame: ...

    def _get_obj_copy(self, obj: pl.Series | pl.DataFrame) -> pl.Series | pl.DataFrame:
        return obj.clone()

    def _discard(self, ids: PolarsIdsLike) -> Self:
        keep = ~self._get_bool_mask(ids)
        self._df = self._df.filter(keep)
        self._mask = self._mask.filter(keep)
        return self

    def _update_mask(self, active_ids: pl.Series) -> None:
        """Select the agents in ``active_ids``."""
        self._mask = self.index.is_in(active_ids.implode())

    def __getattr__(self, key: str) -> Any:
        if key == "name":
            return self.name
        super().__getattr__(key)
        return self._df[key]

    def _generate_unique_ids(self, n: int) -> pl.Series:
        return pl.Series(
            self.random.integers(1, np.iinfo(np.uint64).max, size=n, dtype=np.uint64)
        )

    @overload
    def __getitem__(
        self,
        key: str | tuple[AgentPolarsMask, str],
    ) -> pl.Series: ...

    @overload
    def __getitem__(
        self,
        key: (
            AgentPolarsMask
            | Collection[str]
            | tuple[
                AgentPolarsMask,
                Collection[str],
            ]
        ),
    ) -> pl.DataFrame: ...

    def __getitem__(
        self,
        key: (
            str
            | Collection[str]
            | AgentPolarsMask
            | tuple[AgentPolarsMask, str]
            | tuple[
                AgentPolarsMask,
                Collection[str],
            ]
        ),
    ) -> pl.Series | pl.DataFrame:
        attr = super().__getitem__(key)
        assert isinstance(attr, (pl.Series, pl.DataFrame))
        return attr

    def __iter__(self) -> Iterator[dict[str, Any]]:
        return iter(self._df.iter_rows(named=True))

    def __len__(self) -> int:
        return len(self._df)

    def __reversed__(self) -> Iterator:
        return reversed(iter(self._df.iter_rows(named=True)))

    @property
    def df(self) -> pl.DataFrame:
        return self._df

    @df.setter
    def df(self, agents: pl.DataFrame) -> None:
        if "unique_id" not in agents.columns:
            raise KeyError("DataFrame must have a unique_id column.")
        # The selection follows the agents; new agents are active, as in ``add``
        inactive = self.index.filter(~self._mask)
        self._df = agents
        self._mask = ~self.index.is_in(inactive.implode())

    @property
    def active_agents(self) -> pl.DataFrame:
        return self.df.filter(self._mask)

    @active_agents.setter
    def active_agents(self, mask: AgentPolarsMask) -> None:
        self.select(mask=mask, inplace=True)

    @property
    def inactive_agents(self) -> pl.DataFrame:
        return self.df.filter(~self._mask)

    @property
    def index(self) -> pl.Series:
        # A freshly created AgentSet has no columns at all (see ``__init__``),
        # so there is no ``unique_id`` column to read yet.
        if "unique_id" not in self._df.columns:
            return pl.Series(name="unique_id", dtype=pl.UInt64)
        return self._df["unique_id"]

    @property
    def pos(self) -> pl.DataFrame:
        return super().pos

    @property
    def name(self) -> str:
        """Return the name of the AgentSet."""
        return self._name

    @name.setter
    def name(self, value: str) -> None:
        """Set the name of the AgentSet."""
        self.rename(value)
