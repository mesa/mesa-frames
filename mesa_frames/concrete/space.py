"""
Polars-based implementation of spatial structures for mesa-frames.

This module provides concrete implementations of spatial structures using Polars
as the backend for DataFrame operations. It defines the Grid class, which
implements a grid using Polars DataFrames for efficient spatial
operations and agent positioning.

Classes:
    Grid(AbstractGrid, PolarsMixin):
        A Polars-based implementation of a grid. This class uses Polars
        DataFrames to store and manipulate spatial data, providing high-performance
        operations for large-scale spatial simulations.
"""

from collections.abc import Callable, Sequence
from math import inf
from typing import Literal

import numpy as np
import polars as pl

from mesa_frames.abstract.space import AbstractGrid
from mesa_frames.concrete.mixin import PolarsMixin
from mesa_frames.types_ import Infinity
from mesa_frames.utils import copydoc


@copydoc(AbstractGrid)
class Grid(AbstractGrid, PolarsMixin):
    """Polars-based implementation of AbstractGrid."""

    _agents: pl.DataFrame
    _copy_with_method: dict[str, tuple[str, list[str]]] = {
        "_agents": ("clone", []),
        "_cells": ("clone", []),
        "_cells_capacity": ("copy", []),
    }
    _cells: pl.DataFrame
    _cells_capacity: np.ndarray

    def _empty_cell_condition(self, cap: np.ndarray) -> np.ndarray:
        # Create a boolean mask of the same shape as cap
        empty_mask = np.ones_like(cap, dtype=bool)

        if not self._agents.is_empty():
            # Get the coordinates of all agents
            agent_coords = self._agents[self._pos_col_names].to_numpy()

            # Mark cells containing agents as not empty
            empty_mask[tuple(agent_coords.T)] = False

        return empty_mask

    def _generate_empty_grid(
        self, dimensions: Sequence[int], capacity: int | None
    ) -> np.ndarray:
        if capacity is None:
            capacity = np.inf
        return np.full(dimensions, capacity)

    def _sample_cells(
        self,
        n: int | None,
        with_replacement: bool,
        condition: Callable[[np.ndarray], np.ndarray],
        respect_capacity: bool = True,
    ) -> pl.DataFrame:
        # Get the coordinates of cells that meet the condition
        coords = np.array(np.where(condition(self._cells_capacity))).T

        if n is not None:
            if respect_capacity:
                capacities = self._cells_capacity[tuple(coords.T)]
                coords, capacities = coords[capacities > 0], capacities[capacities > 0]
            if with_replacement:
                if respect_capacity:
                    if n > capacities.sum():
                        raise ValueError(
                            f"There is only room for {int(capacities.sum())} agents, not {n}."
                        )

                sampled_coords = np.empty((0, coords.shape[1]), dtype=coords.dtype)
                while len(sampled_coords) < n:
                    remaining_samples = n - len(sampled_coords)
                    sampled_indices = self.rng.choice(
                        len(coords),
                        size=remaining_samples,
                        replace=True,
                    )
                    unique_indices, counts = np.unique(
                        sampled_indices, return_counts=True
                    )

                    if respect_capacity:
                        # Calculate valid counts for each unique index
                        # (as integers: the capacities are floats, and can be infinite)
                        valid_counts = np.minimum(
                            counts, capacities[unique_indices]
                        ).astype(int)
                        # Update capacities
                        capacities[unique_indices] -= valid_counts
                    else:
                        valid_counts = counts

                    # Create array of repeated coordinates
                    new_coords = np.repeat(coords[unique_indices], valid_counts, axis=0)
                    # Extend sampled_coords
                    sampled_coords = np.vstack((sampled_coords, new_coords))

                    if respect_capacity:
                        # Update coords and capacities
                        mask = capacities > 0
                        coords = coords[mask]
                        capacities = capacities[mask]

                sampled_coords = sampled_coords[:n]
                self.rng.shuffle(sampled_coords)
            else:
                if n > len(coords):
                    raise ValueError(
                        f"There are only {len(coords)} such cells, not {n}."
                    )
                sampled_indices = self.rng.choice(len(coords), size=n, replace=False)
                sampled_coords = coords[sampled_indices]
        else:
            sampled_coords = coords

        # Convert the coordinates to a DataFrame
        sampled_cells = pl.DataFrame(
            sampled_coords, schema=self._pos_col_names, orient="row"
        )
        return sampled_cells

    def _update_capacity_agents(
        self,
        agents: pl.DataFrame | pl.Series,
        operation: Literal["movement", "removal"],
    ) -> np.ndarray:
        # Update capacity for agents that were already on the grid
        masked_df = self._df_get_masked_df(
            self._agents, index_cols="agent_id", mask=agents
        )

        if operation == "movement":
            # Increase capacity at old positions
            old_positions = tuple(masked_df[self._pos_col_names].to_numpy().T)
            np.add.at(self._cells_capacity, old_positions, 1)

            # Decrease capacity at new positions
            new_positions = tuple(agents[self._pos_col_names].to_numpy().T)
            np.add.at(self._cells_capacity, new_positions, -1)

            if (self._cells_capacity[new_positions] < 0).any():
                np.add.at(self._cells_capacity, new_positions, 1)
                np.add.at(self._cells_capacity, old_positions, -1)
                raise ValueError("Not enough capacity in the cells for all agents")
        elif operation == "removal":
            # Increase capacity at the positions of removed agents
            positions = tuple(masked_df[self._pos_col_names].to_numpy().T)
            np.add.at(self._cells_capacity, positions, 1)
        return self._cells_capacity

    def _update_capacity_cells(self, cells: pl.DataFrame) -> np.ndarray:
        index = tuple(cells[self._pos_col_names].to_numpy().T)
        agents_in_cells = np.zeros_like(self._cells_capacity)
        np.add.at(
            agents_in_cells, tuple(self._agents[self._pos_col_names].to_numpy().T), 1
        )
        default = np.inf if self._capacity is None else self._capacity
        capacity = cells["capacity"].cast(pl.Float64).fill_null(default).to_numpy()
        new_capacity = capacity - agents_in_cells[index]
        if not (new_capacity >= 0).all():  # Also if it's not a number
            raise ValueError(
                "New capacity of a cell cannot be less than the number of agents in it."
            )
        self._cells_capacity[index] = new_capacity
        return self._cells_capacity

    @property
    def remaining_capacity(self) -> int | Infinity:
        capacity = self._cells_capacity.sum()
        return inf if np.isinf(capacity) else int(capacity)
