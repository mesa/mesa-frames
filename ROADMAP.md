# Roadmap

As of December 2026. mesa-frames is for models whose population is naturally a table and whose rules work on whole groups, with roughly 100,000 agents or more on one machine. What it should become, and whether to go on with it next to Mesa 4's own columns, is discussed in [#235](https://github.com/mesa/mesa-frames/discussions/235).

## Next: 0.3.0

- **Speed**, mostly of agents that choose a cell on a grid: [#108](https://github.com/mesa/mesa-frames/issues/108) and [#225](https://github.com/mesa/mesa-frames/issues/225). This comes from the `performance-improvement-sugarscape` branch and will change the grid.

## Later, if somebody wants to work on it

- A model that also is a `mesa.Model`, after Mesa 4.0, so that Mesa's events and recording work: [#213](https://github.com/mesa/mesa-frames/issues/213).
- Examples in mesa-examples: [#92](https://github.com/mesa/mesa-frames/issues/92).
- A paper: [#90](https://github.com/mesa/mesa-frames/issues/90).

## Not planned, unless somebody wants to own it

LazyFrames ([#52](https://github.com/mesa/mesa-frames/issues/52)), other DataFrame libraries than Polars, support for GPUs, networks, continuous space, and visualisation.

See the [contribution guide](/mesa-frames/contributing/) and the [open issues](https://github.com/mesa/mesa-frames/issues).
