Model
=====

.. currentmodule:: mesa_frames

Quick intro
-----------

The ``Model`` orchestrates the simulation lifecycle: creating and registering ``AgentSet`` objects, stepping the simulation, and integrating with ``DataCollector`` and spatial ``Grid`` objects. Typical usage:

- Instantiate ``Model``, add ``AgentSet`` instances to ``model.sets``.
- Say what happens in a step in ``step``. By default, it calls ``step`` of all sets.
- Run the model with ``model.run_for(10)`` or ``model.run_until(10)``. Don't call ``step`` yourself.
- Use ``DataCollector`` to sample model- and agent-level columns each step.

Minimal example
---------------

.. code-block:: python

    from mesa_frames import Model, AgentSet, DataCollector
    import polars as pl

    class People(AgentSet):
        def step(self):
            self.add(pl.DataFrame({'wealth': [1, 2, 3]}))

    class MyModel(Model):
        def __init__(self):
            super().__init__()
            self.sets += People(self)
            self.dc = DataCollector(self, model_reporters={'avg_wealth': lambda m: m.sets['People'].df['wealth'].mean()})

    m = MyModel()
    m.run_for(10)

API reference
-------------

.. tab-set::

    .. tab-item:: Overview

        .. rubric:: Lifecycle / Core

        .. autosummary::
            :nosignatures:
            :toctree:

            Model.__init__
            Model.step
            Model.run_for
            Model.run_until
            Model.stop

        .. rubric:: Accessors / Properties

        .. autosummary::
            :nosignatures:
            :toctree:

            Model.time
            Model.stopped
            Model.sets
            Model.space

    .. tab-item:: Full API

        .. autoclass:: Model
            :autosummary:
            :autosummary-nosignatures:
