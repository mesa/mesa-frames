# Benchmarks

Measured on 29 December 2026 with `scripts/benchmarks`. Four models, each written several ways: Mesa 3.5.5 and Mesa 4 (028b5fb8, 4.0.0a4.dev) with ordinary agents, Mesa 4 with the experimental `AgentColumn`, mesa-frames as the docs teach it, mesa-frames written for speed (public API only: whole columns with NumPy, and Numba for Sugarscape), and plain NumPy, Polars or Numba as a lower bound.

## Conclusion

- **mesa-frames as documented overtakes Mesa at about 8,000 to 14,000 agents without a grid, and at 40,000 to 55,000 in Sugarscape.** Below that, Mesa is faster.
- **"10x faster on 10k+ agents" doesn't hold.** The example in the README (`mf_readme`) is slower than Mesa at 10,000 agents, 4 times faster at 100,000 and 6 times at a million.
- **How a model is written matters more than which library it uses.** At 100,000 agents, the fast versions are 2 to 16 times faster than the documented ones.
- **Mesa 4's `AgentColumn` is as fast as the fast versions in the wealth and epidemic models**, and faster than the documented style there at every size. It helps little where agents move, are born or die one by one.
- **The draft fixes for 0.2.0 make ageing twice as fast** (17 to 7.7 ms at 100,000 agents). They make each `self.df = ...` slower, because the selection has to follow the agents: about 0.1 ms at 1,000 agents and 0.35 ms at 100,000, confirmed in a separate alternating run. That only shows in versions that take about a millisecond per step.
- A few documented calls are slow for no good reason, see the last table.

## Milliseconds per step

Median of the runs. "0.2.0" is main with the four open pull requests (#206, #210, #211, #212) and the draft fixes; "main" is 8abb26f.

| Model | Version | 1,000 | 10,000 | 100,000 | 1,000,000 |
|---|---|--:|--:|--:|--:|
| Wealth | Mesa 3.5.5 | 0.47 | 5.0 | 76 | 1,140 |
| | Mesa 4 | 0.47 | 5.2 | 76 | 1,100 |
| | Mesa 4 `AgentColumn` | 0.03 | 0.06 | 1.2 | 14 |
| | mesa-frames main, old README | 4.8 | 6.9 | 20 | 196 |
| | mesa-frames 0.2.0, new README | 4.9 | 6.3 | 21 | 249 |
| | mesa-frames 0.2.0, `examples/` | 1.6 | 2.1 | 6.2 | 46 |
| | mesa-frames 0.2.0, fast | 0.16 | 0.26 | 1.3 | 13 |
| | NumPy | 0.01 | 0.04 | 0.95 | 11 |
| Ageing, 3% births and deaths | Mesa 3.5.5 | 0.35 | 3.6 | 38 | 523 |
| | Mesa 4 | 0.35 | 3.6 | 40 | 556 |
| | Mesa 4 `AgentColumn` | 0.23 | 1.8 | 25 | 363 |
| | mesa-frames main, documented | 3.8 | 4.0 | 17 | 177 |
| | mesa-frames 0.2.0, documented | 2.9 | 2.9 | 7.7 | 51 |
| | mesa-frames 0.2.0, fast | 0.96 | 1.1 | 1.7 | 9.0 |
| | NumPy | 0.02 | 0.08 | 1.6 | 16 |
| Epidemic, homes and workplaces | Mesa 3.5.5 | 0.32 | 2.9 | 31 | 485 |
| | Mesa 4 | 0.29 | 2.9 | 30 | 488 |
| | Mesa 4 `AgentColumn` | 0.06 | 0.26 | 4.0 | 46 |
| | mesa-frames 0.2.0, documented | 3.1 | 3.0 | 8.3 | 55 |
| | mesa-frames 0.2.0, fast | 0.22 | 0.46 | 4.0 | 49 |
| | NumPy | 0.03 | 0.22 | 3.7 | 50 |
| Sugarscape, 4 cells per agent | Mesa 3.5.5 | 4.0 | 63 | 848 | 9,290 |
| | Mesa 4 | 4.3 | 67 | 980 | 16,800 |
| | Mesa 4 `AgentColumn` | 5.1 | 70 | 906 | 11,200 |
| | mesa-frames 0.2.0, documented | 53 | 115 | 680 | 8,050 |
| | mesa-frames 0.2.0, tutorial with Numba | 20 | 36 | 205 | 2,760 |
| | mesa-frames 0.2.0, fast | 4.9 | 10 | 45 | 634 |
| | branch `performance-improvement-sugarscape` | 6.9 | 18 | 154 | 2,450 |
| | Numba | 0.11 | 1.0 | 17 | 249 |

Creating a million agents takes about 0.06 s in mesa-frames and 2.2 to 3.5 s in Mesa without a grid, and 1.5 to 1.7 s against 22 to 25 s in Sugarscape. Peak memory in Sugarscape at a million agents: Mesa about 4 GB, mesa-frames 11 GB as documented and 1 GB in the fast version.

## Slow calls that are cheap to fix

Single calls on main, against the prototype in `prototypes/benchmarks-proto.diff`. Milliseconds at 100,000 agents. The prototype passes no new tests of its own and predates the draft fixes, so use it as a list of ideas.

| Call | main | prototype |
|---|--:|--:|
| `self[col] += 1` | 5.0 | 0.15 |
| `self["active", col] += 1` | 5.0 | 1.8 |
| `self[ids, col] += 1` | 12 | 5.7 |
| `add` 3% | 3.3 | 0.44 |
| `remove` 3% | 10 | 2.5 |
| `grid.move_agents` | 29 | 7.8 |
| `grid.move_to_empty` | 128 | 14 |
| `grid.sample_cells` | 96 | 5.6 |
| `grid.get_neighborhood` | 21 | 15 |
| `grid.cells` | 38 | 42 |

In whole models at 100,000 agents the prototype halves the new README example (25 to 10 ms) and makes ageing 4 times faster (17 to 4 ms). Documented Sugarscape doesn't change (660 ms): the time is in its own joins.

## How it was measured

- Laptop with an i7-12700H (14 cores), Windows 11, Python 3.13, Polars 1.36.1. Every measurement ran in a fresh process, one at a time, in random order.
- Every case in the tables of models ran 3 times, the single calls twice, and the cases with 10 million agents once (only in `raw.csv`).
- **The laptop was in use.** Other programs used about 2 of the 14 cores (median; at most 8). `raw.csv` lists the load and the time of a fixed calibration loop for every run. Don't read anything into differences below about 20%, or a third at a million agents.
- The wealth model isn't the same model in both libraries: in Mesa agents act in turn, in mesa-frames all at once. After 100 steps 46% against 41% have nothing. Ageing and epidemic give the same outcomes in all versions. In Sugarscape, the spread of sugar differs slightly between the simultaneous and the sequential versions (`same_model.csv`).
- The Sugarscape example on main keeps dead agents on the grid; the timed "documented" version frees their cells, as Mesa does.

## Not checked

Linux, macOS, GPUs, Polars 2, Python 3.14 and later, and models with several agent types.
