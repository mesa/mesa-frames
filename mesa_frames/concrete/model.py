"""
Concrete implementation of the model class for mesa-frames.

The Model class is the base class for models. It holds the agent sets, the space and
the random number generator, and runs the model. The names are those of Mesa 4.

Usage:
    from mesa_frames import AgentSet, Model

    class People(AgentSet):
        def __init__(self, n, model):
            super().__init__(model)
            self += {"age": [0] * n}

        def step(self):
            self["age"] += 1

    class MyModel(Model):
        def __init__(self, n, rng=None):
            super().__init__(rng=rng)
            self.sets += People(n, self)

        def step(self):
            self.sets.do("step")

    model = MyModel(100, rng=42)
    model.run_for(10)
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from copy import deepcopy

import numpy as np
import polars as pl

from mesa_frames.abstract.space import Space
from mesa_frames.concrete.agentsetregistry import AgentSetRegistry


class Model:
    """Base class for models in the mesa-frames library.

    Overload ``step`` with what happens in one step, and run the model with ``run_for``
    or ``run_until``. The first step is at time 1.
    """

    rng: np.random.Generator
    _sets: AgentSetRegistry  # Where the agent sets are stored
    _space: Space | None

    def __init__(
        self,
        *,
        rng: int
        | np.integer
        | Sequence[int]
        | np.random.SeedSequence
        | np.random.BitGenerator
        | np.random.Generator
        | None = None,
    ) -> None:
        """Create a new model.

        Always start your own ``__init__`` with ``super().__init__(rng=rng)``.

        Parameters
        ----------
        rng : int | np.integer | Sequence[int] | np.random.SeedSequence | np.random.BitGenerator | np.random.Generator | None
            The seed of the model, or a generator, of which the model uses a copy.
            By default, each model gets another seed.
        """
        self.rng = np.random.default_rng(deepcopy(rng))
        self._sets = AgentSetRegistry(self)
        self._space = None
        self._next_id = 1
        self._time = 0.0
        self._next_step = 1.0
        self._running = False
        self._stopped = False

        self._user_step = self.step
        self.step = self._called_step

    @property
    def time(self) -> float:
        """The current time. It only moves when the model runs."""
        return self._time

    @property
    def stopped(self) -> bool:
        """Whether the run has been ended with ``stop()``."""
        return self._stopped

    def step(self) -> None:
        """Run a single step. By default, this calls ``step`` of all agent sets.

        Overload this method, but don't call it yourself: use ``run_for(1)``.
        """
        self.sets.do("step")

    def _called_step(self) -> None:
        if not self._running:
            raise RuntimeError(
                "Calling model.step() doesn't advance the model. Use model.run_for(1)."
            )
        self._user_step()

    def run_for(self, duration: float | int) -> None:
        """Run the model for a duration. ``run_for(10)`` does ten steps.

        Parameters
        ----------
        duration : float | int
            How much time to add to the current time.
        """
        self.run_until(self._time + duration)

    def run_until(self, end_time: float | int) -> None:
        """Run the model until a time, with a step at each whole number on the way.

        Parameters
        ----------
        end_time : float | int
            The time to stop at. A step at this time is included.

        Raises
        ------
        ValueError
            If ``end_time`` isn't finite, or before the current time.
        RuntimeError
            If the model is running already, or has been stopped.
        """
        if self._running:
            raise RuntimeError("The model is already running.")
        if self._stopped:
            raise RuntimeError("This model has been stopped. Create a new one.")
        if not math.isfinite(end_time) or end_time < self._time:
            raise ValueError(
                f"Can't run until {end_time}, the time is {self._time} already."
            )
        self._running = True
        try:
            while self._next_step <= end_time and not self._stopped:
                self._time = self._next_step
                self._next_step += 1.0
                self._user_step()
            if not self._stopped:
                self._time = float(end_time)
        finally:
            self._running = False

    def stop(self) -> None:
        """End the run after the current step. The model can't run again."""
        self._stopped = True

    def __getstate__(self) -> dict:
        # A copy made during a step isn't running itself
        return self.__dict__ | {"_running": False}

    def __copy__(self) -> None:
        raise TypeError("Use copy.deepcopy(): a shallow copy would share its agents.")

    def _new_ids(self, n: int) -> pl.Series:
        """Return ``n`` ids that no agent in this model has had."""
        first, self._next_id = self._next_id, self._next_id + n
        return pl.int_range(first, self._next_id, dtype=pl.Int64, eager=True)

    @property
    def sets(self) -> AgentSetRegistry:
        """Get the AgentSetRegistry object containing all agent sets in the model.

        Returns
        -------
        AgentSetRegistry
            The AgentSetRegistry object containing all agent sets in the model.

        Raises
        ------
        ValueError
            If the model has not been initialized properly with super().__init__().
        """
        try:
            return self._sets
        except AttributeError:
            raise RuntimeError(
                "You haven't called super().__init__() in your model. Make sure to call it in your __init__ method."
            ) from None

    @sets.setter
    def sets(self, sets: AgentSetRegistry) -> None:
        # ``model.sets += agents`` ends up here as well, with the registry itself
        if sets is not self._sets:
            raise ValueError("Add agent sets with model.sets.add(), or with +=.")

    @property
    def space(self) -> Space:
        """Get the space object associated with the model.

        Returns
        -------
        Space
            The space object associated with the model.

        Raises
        ------
        ValueError
            If the space has not been set for the model.
        """
        if self._space is None:
            raise ValueError(
                "You haven't set the space for the model. Use model.space = your_space"
            )
        return self._space

    @space.setter
    def space(self, space: Space) -> None:
        """Set the space of the model.

        Parameters
        ----------
        space : Space
        """
        self._space = space
