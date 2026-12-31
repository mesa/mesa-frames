"""The registry of agent sets, which each model has as ``model.sets``."""

from __future__ import annotations  # For forward references

from collections.abc import Collection, Iterable, Iterator
from typing import Any, Self, overload

import polars as pl

from mesa_frames.abstract.agentsetregistry import (
    AbstractAgentSetRegistry,
)
from mesa_frames.concrete.agentset import AgentSet

_OneSelector = AgentSet | type[AgentSet] | str
AgentSetSelector = _OneSelector | Collection[_OneSelector] | None


class AgentSetRegistry(AbstractAgentSetRegistry):
    """A collection of AgentSets. All agents of the model are stored here."""

    _agentsets: list[AgentSet]

    def __init__(self, model: mesa_frames.concrete.model.Model) -> None:
        """Initialize a new AgentSetRegistry.

        Parameters
        ----------
        model : mesa_frames.concrete.model.Model
            The model associated with the AgentSetRegistry.
        """
        self._model = model
        self._agentsets = []

    def add(self, sets: AgentSet | Iterable[AgentSet]) -> Self:
        new = [sets] if isinstance(sets, AgentSet) else list(sets)
        for i, agentset in enumerate(new):
            if agentset in self._agentsets or agentset in new[:i]:
                raise ValueError(
                    "Some agentsets are already present in the AgentSetRegistry."
                )
            if agentset.model is not self.model:
                raise ValueError(f"'{agentset.name}' belongs to another model.")
        if pl.concat([self.ids] + [s.index for s in new]).is_duplicated().any():
            raise ValueError("Some agents are in another set already, as in a copy.")
        for agentset in new:
            # Number the names, so that they are unique
            names, base, i = set(self.keys()), agentset.name, 0
            while agentset._name in names:
                i += 1
                agentset._name = f"{base}_{i}"
            self._agentsets.append(agentset)
        return self

    @overload
    def contains(self, sets: AgentSet | type[AgentSet] | str) -> bool: ...

    @overload
    def contains(
        self,
        sets: Iterable[AgentSet] | Iterable[type[AgentSet]] | Iterable[str],
    ) -> pl.Series: ...

    def contains(
        self,
        sets: AgentSet
        | type[AgentSet]
        | str
        | Iterable[AgentSet]
        | Iterable[type[AgentSet]]
        | Iterable[str],
    ) -> bool | pl.Series:
        if isinstance(sets, (AgentSet, type, str)):
            return bool(self._find(sets))
        return pl.Series([bool(self._find(s)) for s in sets], dtype=pl.Boolean)

    def do(
        self,
        method_name: str,
        *args: Any,
        sets: AgentSetSelector = None,
        return_results: bool = False,
        **kwargs: Any,
    ) -> Self | dict[str, Any]:
        results = {
            agentset.name: getattr(agentset, method_name)(*args, **kwargs)
            for agentset in self._resolve_selector(sets)
            if self._find(agentset)  # A set before it can have removed it
        }
        return results if return_results else self

    @overload
    def get(self, key: int, default: None = ...) -> AgentSet | None: ...

    @overload
    def get(self, key: str, default: None = ...) -> AgentSet | None: ...

    @overload
    def get(self, key: type[AgentSet], default: None = ...) -> list[AgentSet]: ...

    @overload
    def get(
        self,
        key: int | str | type[AgentSet],
        default: AgentSet | list[AgentSet] | None,
    ) -> AgentSet | list[AgentSet] | None: ...

    def get(
        self,
        key: int | str | type[AgentSet],
        default: AgentSet | list[AgentSet] | None = None,
    ) -> AgentSet | list[AgentSet] | None:
        try:
            return self[key]
        except (IndexError, KeyError):
            return default

    def remove(self, sets: AgentSetSelector) -> Self:
        if sets is None:
            raise TypeError("Say which agent sets to remove.")
        selected = self._resolve_selector(sets)
        if self.model._space is not None and self is self.model.sets:
            self.model.space.remove_agents(selected)
        self._agentsets = [s for s in self._agentsets if s not in selected]
        return self

    def discard(self, sets: AgentSetSelector) -> Self:
        if sets is None or isinstance(sets, (AgentSet, type, str)):
            sets = [sets]
        return self.remove([s for s in sets if s is not None and self._find(s)])

    def _find(self, selector: AgentSet | type[AgentSet] | str) -> list[AgentSet]:
        """Return the AgentSets with this name or type, or this one if it is here."""
        if isinstance(selector, str):
            return [s for s in self._agentsets if s.name == selector]
        if isinstance(selector, type):
            return [s for s in self._agentsets if isinstance(s, selector)]
        if isinstance(selector, AgentSet):
            return [s for s in self._agentsets if s is selector]
        raise TypeError(f"Expected an agent set, its type or its name, not {selector}.")

    def _resolve_selector(self, selector: AgentSetSelector) -> list[AgentSet]:
        """Return the selected AgentSets once each, or raise if one doesn't exist."""
        if selector is None:
            return list(self._agentsets)
        if isinstance(selector, (AgentSet, type, str)):
            selector = [selector]
        selected = []
        for item in selector:
            found = self._find(item)
            if not found and not isinstance(item, type):
                name = item if isinstance(item, str) else item.name
                raise KeyError(f"Agent set '{name}' not found")
            selected.extend(s for s in found if s not in selected)
        return selected

    def __setitem__(self, key: int | str, value: AgentSet) -> None:
        # Python calls this for ``model.sets["People"] += agents``
        if value is not self[key]:
            raise TypeError("Use add() and remove() to change the agent sets.")

    def __iter__(self) -> Iterator[AgentSet]:
        return iter(self._agentsets)

    def __len__(self) -> int:
        return len(self._agentsets)

    def __repr__(self) -> str:
        return "\n".join([repr(agentset) for agentset in self._agentsets])

    def __reversed__(self) -> Iterator[AgentSet]:
        return reversed(self._agentsets)

    def __str__(self) -> str:
        return "\n".join([str(agentset) for agentset in self._agentsets])

    @property
    def ids(self) -> pl.Series:
        """Public view of all agent unique_id values across contained sets."""
        return pl.concat(
            [pl.Series(name="unique_id", dtype=pl.Int64)]
            + [s.index for s in self._agentsets]
        )

    @overload
    def __getitem__(self, key: int) -> AgentSet: ...

    @overload
    def __getitem__(self, key: str) -> AgentSet: ...

    @overload
    def __getitem__(self, key: type[AgentSet]) -> list[AgentSet]: ...

    def __getitem__(self, key: int | str | type[AgentSet]) -> AgentSet | list[AgentSet]:
        """Retrieve AgentSet(s) by index, name, or type."""
        if isinstance(key, int):
            return self._agentsets[key]
        if isinstance(key, str):
            for s in self._agentsets:
                if s.name == key:
                    return s
            raise KeyError(f"Agent set '{key}' not found")
        if isinstance(key, type) and issubclass(key, AgentSet):
            return [s for s in self._agentsets if isinstance(s, key)]
        raise TypeError("Key must be int, str (name), or AgentSet type")
