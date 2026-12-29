# mesa-frames: ecosystem, demand and positioning (2026-12-28)

## Conclusion

There is a place for mesa-frames, but it is narrow, and since 2026-12-26 it has been narrower: Mesa 4 now has NumPy-backed agent columns ([#4600](https://github.com/mesa/mesa/pull/4600), in [4.0.0a3](https://github.com/mesa/mesa/releases/tag/v4.0.0a3)) that run a whole-column update as fast as hand-written NumPy. "Faster than Mesa" is no longer enough. What remains distinctive is the population-as-a-table model: low memory and cheap creation at 10^6 agents and up, joins and group-bys as agent logic, and Polars/Parquet in and out.

Demonstrated demand for mesa-frames itself is very small. Ship the release anyway, because it is cheap compared with what is already built and the only thing on PyPI is a 2024 alpha that others are benchmarking. Ship it as a focused, honest 0.x, and decide beforehand what result after 6 to 12 months would mean stopping.

Positioning: **mesa-frames is for modellers whose population is naturally a table and whose rules are set operations: agents are rows in a Polars DataFrame, for roughly 10^5 to 10^7 agents on one machine, in plain Python.**

## Findings by grade

### BLOCKER

**B1. README performance claims do not hold for the README's own code. VERIFIED.** `README.md` says "10x faster bulk updates on 10k+ agents" and gives classic Mesa a practical maximum of ~10^3 agents. Median ms/step, Boltzmann wealth, Python 3.13.7, Polars 1.36.1, mesa-frames 8abb26f, Windows laptop with 20 threads (`scripts/ecosystem/bench.py`, output `bench_locked.txt`; wealth total conserved in all runs):

| Agents | Mesa 3.3.1 objects | mesa-frames, README code | hand-written Polars | NumPy |
|---|---|---|---|---|
| 100 | 0.057 | 5.4 | 0.068 | 0.011 |
| 1,000 | 1.3 | 6.1 | 0.059 | 0.016 |
| 10,000 | 8.2 | 8.7 | 0.114 | 0.065 |
| 100,000 | 139 | 26 | 0.70 | 0.67 |
| 1,000,000 | 1262 | 312 | 15.3 | 15.1 |

So at 10k there is no speed-up, and at 1M it is 4x, not 10x. Mesa at 10^4 is perfectly usable. Caveats: Mesa activates sequentially, the others update synchronously, so they are not the same model; few repetitions, and Mesa at 1M varied between runs (1.3 to 2.2 s across versions). The repo's benchmark script uses a different, join-based backend (`examples/boltzmann_wealth/backend_frames.py:52`), which I did not time. Fix: rewrite the claims from a reproducible script, and state the crossover size.

**B2. Known, confirmed in passing: `import mesa_frames` fails without beartype ([#209](https://github.com/mesa/mesa-frames/issues/209)). VERIFIED** on the newest environment: `mesa_frames/types_.py:12: ModuleNotFoundError: No module named 'beartype'`. Fix is open in #210. Together with #204 and #207 this is the minimum bar.

### SHOULD

**S1. The documented indexing API costs about 20x over a direct DataFrame write in the same AgentSet. VERIFIED** (`scripts/ecosystem/bench_extra.py`, `bench_extra.txt`):

```
n=1000: README API 8.70 ms/step; same AgentSet, direct df write 0.15 ms/step
n=100000: README API 31.66 ms/step; same AgentSet, direct df write 1.85 ms/step
n=1000000: README API 386.52 ms/step; same AgentSet, direct df write 19.40 ms/step
```

A profile at 100 agents shows 2,700 `PyLazyFrame.collect` calls in 100 steps (27 per step), about half of the time, plus `find_stacklevel` calls that suggest warnings are being raised (not confirmed). The storage design is not the bottleneck; the `select` / `__setitem__` path is. Either optimise that path or show `self.df = self.df.with_columns(...)` as the idiom for hot loops. This matters more for positioning than any new feature.

**S2. Grid operations are the next cost. VERIFIED** (same script): on 100,000 agents `place_to_empty` 283 ms, `move_to_empty` 297 ms, `get_neighborhood(radius=1)` 51 ms. I did not compare with Mesa's grid. Do not advertise speed for spatial models until measured. The unmerged performance branch targets this; whether it belongs in 0.x is a maintainer decision.

**S3. Licence metadata contradicts the licence file. VERIFIED.** `LICENSE` is Apache-2.0 and the README says so; `pyproject.toml:19` and `:29` declare MIT (the 0.1.0a0 release was MIT). A competitor's [comparison table](https://github.com/RemiPelloux/Modelly/blob/main/paper/data/features_sources.md) already records the discrepancy.

**S4. Publish to PyPI, because the public artefact is badly stale. VERIFIED.** The only release is [0.1.0a0, 2024-08-28](https://pypi.org/project/mesa-frames/0.1.0a0/), requiring `numpy~=1.26` and pandas, with a different API (`AgentSetPolars`, `ModelDF`). Third parties benchmark exactly that: [bam-engine needs a separate venv for it because of `numpy<2`](https://github.com/kganitis/bam-engine/blob/main/comparison/runners/mesa_frames/README.md), [AMBER](https://github.com/a11to1n3/AMBER/blob/main/docs/comparison.rst) and [Modelly](https://github.com/RemiPelloux/Modelly/blob/main/paper/data/features_sources.md) pin it too.

**S5. Say how mesa-frames relates to Mesa 4's `AgentColumn`, and when to use which. VERIFIED** (see the counter-argument below). "In sync with Mesa 4" currently means only the release date: mesa-frames never imports `mesa`. The docs should not imply API compatibility.

**S6. Cap or test Polars versions honestly.** [Polars 2.0](https://pola.rs/posts/release-polars-2/) (2026-10-06, now 2.2.0) is what a new user gets; `pyproject.toml` says `polars>=1.30.0` with no cap and CI on main is red on it. Run CI on both 1.x and 2.x, or declare `<2`. I recommend supporting 2.x.

### LATER

- **Lazy / streaming / GPU roadmap.** Polars 2 changes the Lazy API to [default to the streaming engine, which does not guarantee row order for joins and group-bys](https://docs.pola.rs/releases/upgrade/2/); eager operations are unaffected. Any move to LazyFrames (#144) must handle order explicitly, or results can be silently wrong. The [GPU engine](https://docs.pola.rs/user-guide/gpu-support/) is open beta, lazy-only, NVIDIA on Linux/WSL; it is not available to mesa-frames' eager code. Remove "GPU support" from the README roadmap until someone owns it. [Distributed GPU is in the commercial Polars Nanook](https://pola.rs/posts/nanook-gpu-support/).
- **Extension point.** Polars has [expression plugins](https://docs.pola.rs/user-guide/plugins/) (Rust) and 2.0 lets deterministic ones join common-subexpression elimination. A plugin adds a Rust build chain; Numba or NumPy on extracted columns is the cheaper route for conflict resolution.
- **Mesa's [extensions page](https://github.com/mesa/mesa/blob/main/docs/mesa_extension.md) is stale** ("pandas or Polars", "similar to Mesa"). Update it at release.
- **Narwhals / Ibis / DuckDB (#89):** see DROP.

### DROP

- **A backend abstraction (#89, Ibis/Narwhals).** [Narwhals](https://github.com/narwhals-dev/narwhals) is healthy (2.31.0, MIT) and [Ibis](https://github.com/ibis-project/ibis) too, but neither fixes the costs that hurt here (per-operation overhead and immutable columns), there is one backend and no observed user asking for another. Close it.
- **"Auto-vectorize existing Mesa models via decorator"** (README roadmap, #2). AMBER spends much of its effort on exactly this; nobody is working on it here.
- **#10's Dask / multi-node GPU ambitions.**

## 1. Users and demand

**Demand for scale in Python ABM exists, but the Mesa-side evidence is thin.** In Mesa I found few direct requests: ["would it handle 10^6 or 10^8 agents?"](https://github.com/mesa/mesa/discussions/2807) (answered by pointing to mesa-frames), [a 10,000 x 10,000 grid](https://github.com/mesa/mesa/discussions/1931), [a synthetic health population loaded from Parquet](https://github.com/mesa/mesa/discussions/3181), plus performance work on [discrete_space movement](https://github.com/mesa/mesa/issues/3379). A Mesa maintainer's [view](https://github.com/mesa/mesa/discussions/2972) is that user code dominates runtime in non-trivial models. Outside Mesa, array-based domain frameworks have real usage: [Starsim](https://github.com/starsimhub/starsim) ([13,634 downloads last month](https://pypistats.org/packages/starsim)) and [Covasim](https://github.com/starsimhub/covasim) ([6,696](https://pypistats.org/packages/covasim)). Downloads include CI and do not count users.

**mesa-frames usage.**
- [pypistats without mirrors](https://pypistats.org/api/packages/mesa-frames/overall?mirrors=false): July 59, August 33, September 12, October 29, November 125, December 65 (to date). [Last 30 days: 69](https://pypistats.org/packages/mesa-frames). Mesa: [60,205](https://pypistats.org/packages/mesa). AMBER (`ambr`): [1,759](https://pypistats.org/packages/ambr), which includes its own CI and frequent releases.
- 46 stars, 27 forks; GitHub's [dependents page](https://github.com/mesa/mesa-frames/network/dependents) shows 0.
- Code search: adamamer20's own projects ([beam-preventive-behavior-abm](https://github.com/adamamer20/beam-preventive-behavior-abm), [lovebug](https://github.com/adamamer20/lovebug), [streetcrime](https://github.com/adamamer20/streetcrime)); one independent modelling project, [Project-Asimov](https://github.com/GrokkingGrok/Project-Asimov) (git dependency, `mesa<4`, last push 2025-11); and three competitors' benchmark harnesses (AMBER, bam-engine, Modelly). Code search is not exhaustive.
- Citations: an [OpenAlex search for "mesa-frames"](https://api.openalex.org/works?search=%22mesa-frames%22) returned 6 hits, none evidently about this package. No JOSS paper (#90, #107 open since 2024).

## 2. Alternatives

Status fetched 2026-12-28 from GitHub and PyPI. "Scale" is the project's own claim unless stated.

| Tool | Latest | Licence | Style, spaces, hardware | Notes |
|---|---|---|---|---|
| [Mesa](https://github.com/mesa/mesa) | 3.5.5 stable, 4.0.0a3 | Apache-2.0 | Objects, plus experimental NumPy [`AgentColumn`](https://github.com/mesa/mesa/pull/4600); grid, network, continuous, Voronoi; CPU | The default choice |
| [AMBER](https://github.com/a11to1n3/AMBER) (`ambr`) | 0.14.0, 2026-12-28 | BSD-3 | Polars table with agent objects as row views, column ops, CuPy GPU; grid, continuous, network; Mesa adapter | New in 2026, closest competitor; 10 stars, essentially one author; [paper](https://arxiv.org/abs/2601.16292) is a self-evaluation |
| [Modelly](https://github.com/RemiPelloux/Modelly) | repo created 2026-10 | Apache-2.0 | NumPy columns, Mesa migration codemod | New entrant, no stars; claims not checked |
| [FLAME GPU 2](https://github.com/FLAMEGPU/FLAMEGPU2) | 2.0.0-rc.5, 2026-10-14 | AGPL-3.0 | Message-passing agent functions, CUDA C++/Python; NVIDIA GPU | Top end for scale; [peer-reviewed](https://eprints.whiterose.ac.uk/199416/) |
| [Agents.jl](https://github.com/JuliaDynamics/Agents.jl) | 7.1.3 | MIT | Objects in Julia; many spaces | Fastest CPU at small and mid sizes in AMBER's runs |
| [krABMaga](https://github.com/krABMaga/krABMaga) | 0.6.2 | MIT | Rust; CPU, distributed features | Requires Rust |
| [Ark](https://github.com/mlange-42/ark) / [Arche](https://github.com/mlange-42/arche) | Ark 0.8.4; Arche idle since 2025-04 | Apache-2.0 / MIT | Go ECS, not an ABM framework | Not a Python option |
| [AgentPy](https://github.com/jofmi/agentpy) | 0.1.5 (2021) | BSD-3 | Objects | Dormant |
| [ABMax](https://github.com/i-m-iron-man/abmax) | 0.0.8, 2026-10 | MIT | JAX; CPU/GPU | [Paper](https://arxiv.org/abs/2508.16508); 25 stars. [Foragax](https://github.com/i-m-iron-man/Foragax) is its older sibling |
| [AgentTorch](https://github.com/AgentTorch/AgentTorch) | 0.6.0 (2025-03) | AGPL-3.0 | Tensor "large population models", GPU, LLM hybrid | Aimed at differentiable and LLM-informed populations |
| [Repast4Py](https://github.com/Repast/repast4py) | 1.3.2, 2026-12-23 | BSD-3 | Objects over MPI; grid, continuous, network | HPC clusters |
| [SAGESim](https://github.com/ORNL/SAGESim) | 0.7.1 | MIT | Multi-GPU with MPI | HPC, small community |
| [Vahana.jl](https://github.com/s-fuerst/Vahana.jl) | 1.4.7 | MIT | Julia, graph, MPI | HPC, small community |
| [BPTK](https://github.com/transentis/bptk_py) | 3.6.0 | MIT | System dynamics plus ABM | Different audience |
| [OASIS](https://github.com/camel-ai/oasis), [Concordia](https://github.com/google-deepmind/concordia) | active | Apache-2.0 | LLM agents | Cost is model inference; a DataFrame engine does not help |
| Hand-written [Polars](https://github.com/pola-rs/polars) / NumPy / [Numba](https://github.com/numba/numba) / [JAX](https://github.com/jax-ml/jax) | - | - | Anything | The real default for experts: 20x faster than the README code in B1. [bam-engine](https://github.com/kganitis/bam-engine) does this |

**Independent-ish scale numbers for mesa-frames.** AMBER's [raw results](https://github.com/a11to1n3/AMBER/blob/main/benchmarks/results/framework_scaling_0_9_2.json) (competitor-run, mesa-frames **0.1.0a0**, 4 pinned cores, total seconds for construction plus 50 steps; copy in `scripts/ecosystem/amber_cells.txt`):

| Workload, 1M agents | Mesa 3.5.1 | mesa-frames 0.1.0a0 | AMBER CPU | AMBER GPU | Agents.jl | FLAME GPU 2 |
|---|---|---|---|---|---|---|
| wealth | 78.1 | 4.8 | 4.3 | 0.05 | 2.3 | 4.0 |
| random walk | 386 | 5.2 | 1.4 | 0.03 | 1.1 | 4.9 |
| SIR | over 600 s limit | 65.9 | 48.3 | 0.10 | 5.3 | 7.3 |
| Schelling | 461 | 8.5 | 4.6 | 0.18 | 4.3 | 5.2 |

mesa-frames on CPU is in the same class as AMBER's columns and far ahead of Mesa objects. It has no GPU path. [bam-engine's report](https://github.com/kganitis/bam-engine/blob/main/comparison/results/report.md) is the counter-example: in a macroeconomic model with sequential market matching, mesa-frames was no faster than Mesa up to 30,500 agents (0.0876 vs 0.0915 s per period) and 16x slower than hand-written NumPy.

## 3. Technical base

- **Polars 2.x.** Breaking changes are listed in the [upgrade guide](https://docs.pola.rs/releases/upgrade/2/): streaming default for lazy queries, stricter `is_in`, casts and `concat`. [2.1 and 2.2 add out-of-core group-by and joins](https://pola.rs/posts/polars-2-2/), which helps analytics output more than per-step updates.
- **Random-access updates are the structural limit. VERIFIED** (`scripts/ecosystem/pl_probe.py`). Writing one value in a column of 10^6: `Series.scatter` 0.50 ms (Polars 2.2.0) and 0.68 ms (1.36.1), `series[i] = v` 0.54 to 0.58 ms, NumPy under 1 microsecond. At 10^7 it is about 8 to 14 ms. The cost grows with column length, so any per-agent sequential logic on a DataFrame is hopeless. That is a property to document, not to fix.
- **Arrow** buffers are [immutable by design](https://arrow.apache.org/docs/format/Columnar.html); **[DuckDB](https://github.com/duckdb/duckdb)** (2.0.1) has SQL `UPDATE` but would replace the API (not benchmarked). No reason to switch from Polars.
- **Free-threaded Python.** [polars-runtime-32 2.2.0 on PyPI](https://pypi.org/project/polars-runtime-32/2.2.0/#files) has only `abi3` wheels, no free-threaded ones; an upstream change [disabled 3.15t wheels for now](https://github.com/pola-rs/polars/pull/31064). It would not narrow the gap much anyway: Polars is already multithreaded, and plain Mesa's loop over shared mutable agents does not parallelise by itself (INFERRED).
- **JIT.** [Python 3.15 reports 7 to 8% geometric mean on pyperformance](https://docs.python.org/3.15/whatsnew/3.15.html). That does not change a gap measured in multiples. I did not measure with the JIT enabled.
- **Mesa 4 columns** are the change that matters (below).

## 4. SWOT, users, counter-argument

**Strengths.** Memory and creation cost: 10^6 agents with one integer attribute raised peak working set by 127 MB, against 405 MB for Mesa 4 `AgentColumn` and 251 MB for plain Mesa 4 objects (VERIFIED, `mem.txt`); creation took 0.07 s against 2.9 s for Mesa 3.3.1 objects and 4.3 s for Mesa 4 columns. Relational operations are native. Data in and out is Polars/Parquet/Arrow. Under the Mesa organisation, with its name and docs links.

**Weaknesses.** Slower than plain Mesa below about 10^4 agents with the documented API (B1, S1). Only a grid space: no network or continuous space. No visualisation, batch runner or GPU. Does not share code or agents with Mesa, so existing models must be rewritten. Few maintainers, stale release.

**Opportunities.** A current release in sync with Mesa 4 (nobody can try the current API from PyPI). A large speed gain available in the indexing path without redesign. Data-heavy models initialised from population tables (health, economics, transport). A clear handover with Mesa: objects, then `AgentColumn`, then mesa-frames.

**Threats.** `AgentColumn` maturing (joins and group-bys stay absent, but most users never need them). AMBER shipping fast with the same pitch plus GPU and a Mesa adapter. Polars churn without a maintainer to follow it. Experts writing NumPy or Polars directly, now cheaper with coding assistants (INFERRED).

**Fits:** 10^5 to 10^7 agents; synchronous or set-based rules; state initialised from and analysed as tables; users who know or want Polars; memory-bound runs and sweeps of many mid-size models.

**Does not fit:** under about 10^4 agents (use Mesa); order-dependent interaction, sequential matching, rich per-agent decision logic (Mesa, or Agents.jl for speed); network or continuous-space models; 10^8 agents or GPU (FLAME GPU 2); clusters (Repast4Py); LLM agent societies (OASIS, Concordia).

### The strongest case for not continuing

Mesa 4 has just absorbed the main selling point. On Mesa main (4.0.0a4.dev), Python 3.13.7, a synchronous whole-column wealth update with `AgentColumn` (`scripts/ecosystem/bench_cols.py`, `bench_cols.txt`; VERIFIED):

| Agents | Mesa 4 `AgentColumn.update` | mesa-frames, direct write | mesa-frames, README code |
|---|---|---|---|
| 1,000 | 0.037 ms | 0.15 ms | 6.1 ms |
| 100,000 | 1.7 ms | 1.85 ms | 26 ms |
| 1,000,000 | 16.1 ms | 19.4 ms | 312 ms |

The user keeps ordinary Mesa agents, every space, visualisation and data collection, mixes per-agent and column code in one model, installs one package and learns no second API. NumPy also gives the cheap random-access writes Polars cannot. mesa-frames, by contrast, asks for a rewrite in another API, has about 70 downloads a month and no visible dependents after almost three years, has few maintainers, and would add a second compatibility surface (Polars majors) for maintainers who are busy shipping Mesa 4. The effort would be better spent on a few vectorised helpers and a conflict-resolution utility in Mesa core, with mesa-frames archived or explicitly labelled a research project.

**What can be said against it.** `AgentColumn` is experimental and two days old on main; it still creates one Python object per agent (creation time and memory above), covers only int, float, bool and string columns, and offers no joins or group-bys. `objects-on-columns` code is slower than plain attributes (3.1 s vs 2.2 s per step at 10^6, same interpreter), so it rewards only fully vectorised rules. A release is a small cost next to the existing code. These arguments justify one focused release and a trial period, not broad feature work.

**Suggested test (decision for maintainers):** release, then after 6 to 12 months continue only if there is a second active maintainer or reviewer and a handful of independent users or models; otherwise archive with a pointer to Mesa's columns.

## Not checked

- The unmerged performance branch, open PRs, test suite, docs correctness.
- Speed of the repo's own benchmark backends, Sugarscape, or `AgentColumn` against mesa-frames on anything beyond wealth transfer; no spatial comparison.
- Competitors were not installed or run; AMBER's and bam-engine's numbers are theirs, on the old alpha.
- Reddit, CoMSES and other forums; non-English sources; Google Scholar (OpenAlex only). The demand search was not systematic.
- Free-threaded or JIT-enabled interpreters; Linux; GPUs.
