"""
Abstract base classes for agent containers in mesa-frames.

This module defines the core abstractions for agent containers in the mesa-frames
extension. It provides the foundation for implementing agent storage and
manipulation using DataFrame-based approaches.

Classes:
    AbstractAgentSetRegistry(CopyMixin):
        An abstract base class that defines the common interface for all agent
        containers in mesa-frames. It inherits from CopyMixin to provide fast
        copying functionality.

    AbstractAgentSet(AbstractAgentSetRegistry, DataFrameMixin):
        An abstract base class for agent sets that use DataFrames as the underlying
        storage mechanism. It inherits from both AbstractAgentSetRegistry and DataFrameMixin
        to combine agent container functionality with DataFrame operations.

These abstract classes are designed to be subclassed by concrete implementations
that use Polars library as their backend.

Usage:
    These classes should not be instantiated directly. Instead, they should be
    subclassed to create concrete implementations:

    from mesa_frames.abstract.agents import AbstractAgentSet

    class AgentSet(AbstractAgentSet):
        def __init__(self, model):
            super().__init__(model)
            # Implementation using a DataFrame backend
            ...

        # Implement other abstract methods

Note:
    The abstract methods in these classes use Python's @abstractmethod decorator,
    ensuring that concrete subclasses must implement these methods.

Attributes and methods of each class are documented in their respective docstrings.
"""

from __future__ import annotations  # PEP 563: postponed evaluation of type annotations

from abc import abstractmethod
from collections.abc import Collection, Iterator
from typing import Any, Self, overload

from numpy.random import Generator
import mesa_frames
from mesa_frames.abstract.agentset import AbstractAgentSet
from mesa_frames.abstract.mixin import CopyMixin
from mesa_frames.types_ import BoolSeries, Series

_OneSelector = AbstractAgentSet | type[AbstractAgentSet] | str
AgentSetSelector = _OneSelector | Collection[_OneSelector] | None


class AbstractAgentSetRegistry(CopyMixin):
    """An abstract class for containing agents. Defines the common interface for AbstractAgentSet and AgentSetRegistry."""

    _copy_only_reference: list[str] = [
        "_model",
    ]
    _model: mesa_frames.concrete.model.Model

    @abstractmethod
    def __init__(self) -> None: ...

    @abstractmethod
    def discard(
        self,
        sets: AgentSetSelector,
    ) -> Self:
        """Remove AgentSets selected by ``sets``. Ignores missing.

        Parameters
        ----------
        sets : AgentSetSelector
            Which AgentSets to remove (instance, type, name, or collection thereof).

        Returns
        -------
        Self
            The updated AbstractAgentSetRegistry.
        """
        ...

    @abstractmethod
    def add(
        self,
        sets: (
            mesa_frames.abstract.agentset.AbstractAgentSet
            | Collection[mesa_frames.abstract.agentset.AbstractAgentSet]
        ),
    ) -> Self:
        """Add AgentSets to the AbstractAgentSetRegistry.

        Parameters
        ----------
        sets : mesa_frames.abstract.agentset.AbstractAgentSet | Collection[mesa_frames.abstract.agentset.AbstractAgentSet]
            The AgentSet(s) to add.

        Returns
        -------
        Self
            The updated AbstractAgentSetRegistry.
        """
        ...

    @overload
    @abstractmethod
    def contains(
        self,
        sets: (
            mesa_frames.abstract.agentset.AbstractAgentSet
            | type[mesa_frames.abstract.agentset.AbstractAgentSet]
            | str
        ),
    ) -> bool: ...

    @overload
    @abstractmethod
    def contains(
        self,
        sets: Collection[
            mesa_frames.abstract.agentset.AbstractAgentSet
            | type[mesa_frames.abstract.agentset.AbstractAgentSet]
            | str
        ],
    ) -> BoolSeries: ...

    @abstractmethod
    def contains(self, sets: AgentSetSelector) -> bool | BoolSeries:
        """Check if selected AgentSets are present in the registry.

        Parameters
        ----------
        sets : AgentSetSelector
            An AgentSet instance, class/type, name string, or a collection of
            those. For collections, returns a BoolSeries aligned with input order.

        Returns
        -------
        bool | BoolSeries
            Boolean for single selector values; BoolSeries for collections.
        """

    @abstractmethod
    def do(
        self,
        method_name: str,
        *args: Any,
        sets: AgentSetSelector = None,
        return_results: bool = False,
        **kwargs: Any,
    ) -> Self | dict[str, Any]:
        """Call a method on each AgentSet.

        Parameters
        ----------
        method_name : str
            The name of the method to invoke.
        *args : Any
            Positional arguments to pass to the method
        sets : AgentSetSelector
            Which AgentSets to target (instance, type, name, or collection thereof). Defaults to all.
        return_results : bool
            Whether to return the results in a dictionary by name of the set, by default False.
        **kwargs : Any
            Keyword arguments to pass to the method

        Returns
        -------
        Self | dict[str, Any]
            The registry, or the results of the method.

        Raises
        ------
        KeyError
            If ``sets`` has a name or instance that isn't in the registry.
        """
        ...

    @overload
    @abstractmethod
    def get(
        self, key: int, default: None = ...
    ) -> mesa_frames.abstract.agentset.AbstractAgentSet | None: ...

    @overload
    @abstractmethod
    def get(
        self, key: str, default: None = ...
    ) -> mesa_frames.abstract.agentset.AbstractAgentSet | None: ...

    @overload
    @abstractmethod
    def get(
        self,
        key: type[mesa_frames.abstract.agentset.AbstractAgentSet],
        default: None = ...,
    ) -> list[mesa_frames.abstract.agentset.AbstractAgentSet]: ...

    @overload
    @abstractmethod
    def get(
        self,
        key: int | str | type[mesa_frames.abstract.agentset.AbstractAgentSet],
        default: mesa_frames.abstract.agentset.AbstractAgentSet
        | list[mesa_frames.abstract.agentset.AbstractAgentSet]
        | None,
    ) -> (
        mesa_frames.abstract.agentset.AbstractAgentSet
        | list[mesa_frames.abstract.agentset.AbstractAgentSet]
        | None
    ): ...

    @abstractmethod
    def get(
        self,
        key: int | str | type[mesa_frames.abstract.agentset.AbstractAgentSet],
        default: mesa_frames.abstract.agentset.AbstractAgentSet
        | list[mesa_frames.abstract.agentset.AbstractAgentSet]
        | None = None,
    ) -> (
        mesa_frames.abstract.agentset.AbstractAgentSet
        | list[mesa_frames.abstract.agentset.AbstractAgentSet]
        | None
    ):
        """Safe lookup for AgentSet(s) by index, name, or type."""

    @abstractmethod
    def remove(
        self,
        sets: AgentSetSelector,
    ) -> Self:
        """Remove AgentSets from the AbstractAgentSetRegistry.

        Parameters
        ----------
        sets : AgentSetSelector
            Which AgentSets to remove (instance, type, name, or collection thereof).

        Returns
        -------
        Self
            The updated AbstractAgentSetRegistry.
        """
        ...

    def __contains__(
        self, sets: mesa_frames.abstract.agentset.AbstractAgentSet
    ) -> bool:
        """Check if an AgentSet is in the AbstractAgentSetRegistry."""
        return bool(self.contains(sets=sets))

    @overload
    def __getitem__(
        self, key: int
    ) -> mesa_frames.abstract.agentset.AbstractAgentSet: ...

    @overload
    def __getitem__(
        self, key: str
    ) -> mesa_frames.abstract.agentset.AbstractAgentSet: ...

    @overload
    def __getitem__(
        self, key: type[mesa_frames.abstract.agentset.AbstractAgentSet]
    ) -> list[mesa_frames.abstract.agentset.AbstractAgentSet]: ...

    def __getitem__(
        self, key: int | str | type[mesa_frames.abstract.agentset.AbstractAgentSet]
    ) -> (
        mesa_frames.abstract.agentset.AbstractAgentSet
        | list[mesa_frames.abstract.agentset.AbstractAgentSet]
    ):
        """Retrieve AgentSet(s) by index, name, or type."""

    def __iadd__(
        self,
        other: (
            mesa_frames.abstract.agentset.AbstractAgentSet
            | Collection[mesa_frames.abstract.agentset.AbstractAgentSet]
        ),
    ) -> Self:
        """Add AgentSets to the registry through the += operator.

        Parameters
        ----------
        other : mesa_frames.abstract.agentset.AbstractAgentSet | Collection[mesa_frames.abstract.agentset.AbstractAgentSet]
            The AgentSets to add.

        Returns
        -------
        Self
            The updated AbstractAgentSetRegistry.
        """
        return self.add(sets=other)

    def __isub__(
        self,
        other: (
            mesa_frames.abstract.agentset.AbstractAgentSet
            | Collection[mesa_frames.abstract.agentset.AbstractAgentSet]
        ),
    ) -> Self:
        """Remove AgentSets from the registry through the -= operator.

        Parameters
        ----------
        other : mesa_frames.abstract.agentset.AbstractAgentSet | Collection[mesa_frames.abstract.agentset.AbstractAgentSet]
            The AgentSets to remove.

        Returns
        -------
        Self
            The updated AbstractAgentSetRegistry.
        """
        return self.discard(other)

    @abstractmethod
    def __iter__(self) -> Iterator[mesa_frames.abstract.agentset.AbstractAgentSet]:
        """Iterate over AgentSets in the registry."""
        ...

    @abstractmethod
    def __len__(self) -> int:
        """Get the number of AgentSets in the registry."""
        ...

    @abstractmethod
    def __repr__(self) -> str:
        """Get a string representation of the AgentSets in the registry."""
        pass

    @abstractmethod
    def __reversed__(self) -> Iterator:
        """Iterate over AgentSets in reverse order."""
        ...

    @abstractmethod
    def __str__(self) -> str:
        """Get a string representation of the AgentSets in the registry."""
        ...

    def keys(self) -> Iterator[str]:
        """Iterate over the names of the AgentSets."""
        for agentset in self:
            yield agentset.name

    def items(
        self,
    ) -> Iterator[tuple[str, mesa_frames.abstract.agentset.AbstractAgentSet]]:
        """Iterate over the names and AgentSets."""
        for agentset in self:
            yield agentset.name, agentset

    def values(self) -> Iterator[mesa_frames.abstract.agentset.AbstractAgentSet]:
        """Iterate contained AgentSets (values view)."""
        yield from self

    @property
    def model(self) -> mesa_frames.concrete.model.Model:
        """The model that the AbstractAgentSetRegistry belongs to.

        Returns
        -------
        mesa_frames.concrete.model.Model
        """
        return self._model

    @property
    def rng(self) -> Generator:
        """The random number generator of the model.

        Returns
        -------
        Generator
        """
        return self.model.rng

    @property
    def space(self) -> mesa_frames.abstract.space.Space | None:
        """The space of the model.

        Returns
        -------
        mesa_frames.abstract.space.Space | None
        """
        return self.model.space

    @property
    @abstractmethod
    def ids(self) -> Series:
        """Public view of all agent unique_id values across contained sets.

        Returns
        -------
        Series
            Concatenated unique_id Series for all AgentSets.
        """
        ...
