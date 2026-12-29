"""
mesa-frames: agent-based models with many simple agents, stored in Polars DataFrames.

Main components:
- AgentSet: all agents of one type, with a row per agent
- Model: the base class for models
- Grid: positions of agents, neighbourhoods and properties of cells
- DataCollector: records data while the model runs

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

    model = MyModel(100, rng=42)
    model.run_for(10)

Developed by: Project Mesa, Adam Amer
License: Apache-2.0
GitHub: https://github.com/mesa/mesa-frames
"""

from __future__ import annotations

import os

# Enable runtime type checking if requested via environment variable
if os.getenv("MESA_FRAMES_RUNTIME_TYPECHECKING", "").lower() in ("1", "true", "yes"):
    try:
        from beartype.claw import beartype_this_package

        beartype_this_package()
    except ImportError:
        import warnings

        warnings.warn(
            "MESA_FRAMES_RUNTIME_TYPECHECKING is enabled but beartype is not installed.",
            ImportWarning,
            stacklevel=2,
        )

from mesa_frames.concrete.agentset import AgentSet
from mesa_frames.concrete.agentsetregistry import AgentSetRegistry
from mesa_frames.concrete.model import Model

# DataCollector has to be imported after Model or a circular import error will occur
from mesa_frames.concrete.datacollector import DataCollector
from mesa_frames.concrete.space import Grid

__all__ = ["AgentSetRegistry", "AgentSet", "Model", "Grid", "DataCollector"]

__version__ = "0.2.0rc1"
