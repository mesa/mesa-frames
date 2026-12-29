# Space module review (`space-review`)

## Conclusion

**Recommendation: ship main's space API, fix the six blockers below first, and mark the space module experimental in the docs. Do not land `performance-improvement-sugarscape` first, whole or in part.**

- Main's space gives silently wrong results in ordinary use: neighbourhoods on a torus, larger hexagonal neighbourhoods, multi-agent swaps, bounds checking and cell capacity. The existing 36 grid tests pass anyway, and one of them asserts a wrong hexagon.
- The fixes look small. I tried the torus and hexagon ones as monkeypatches: with PR #211 they make every tested case match the reference except several agents in one cell with per-agent radii.
- The branch still has all six blockers, two of them only partly: torus neighbourhoods are right when called with agents, and moving all agents with a NumPy array does check capacity (`blockers_min_branch.py`). It adds `move_to_best`, which is untested and moves agents to arbitrary places when Numba is absent. Numba is only a dev dependency on the branch, so that is what a normal install gets.
- The maintainers already settled on this order in issue #186 (January 2026): 0.2.0 as it is, performance in 0.3.0. "As it is" is what I would change.

Decide the semantics (what `radius` means, what `get_neighbors` returns) before the release. Those are the changes that would silently alter models later.

## How it was tested

- `scripts/space-review/reference_check.py`: 600 random small grids against a pure-Python neighbourhood reference, and about 2,300 random valid operations (place, move, remove, swap, move to empty/available, set capacity) against a dict of positions and per-cell capacities.
- Locked env (Polars 1.36.1): main unmodified. Newest env (Polars 2.2.0): main does not import there, because beartype, boto3 and psycopg2 are missing. I applied PR #210 for beartype and used empty stand-ins for boto3 and psycopg2 (`scripts/space-review/stubs`). Unless noted, both environments gave the same results.
- Mesa comparison: 3.3.1, 3.5.5 and 4.0.0a4.dev (Mesa main), same answers in all three.
- Clone in `src/space-review`, worktrees in `src/space-review-wt`.

| Suite | Polars 1.36 | Polars 2.2 |
|---|---|---|
| main, `tests/test_grid.py` | 36 passed | 36 errors with #210 only; 36 passed with #210 and #211 |
| branch | full suite: 147 passed, 1 skipped | with #210: 109 passed; `test_agentsetregistry`, `test_datacollector` and `test_benchmarks_cli` not run (beartype and typer missing) |

## BLOCKER (all VERIFIED on main)

Output of `scripts/space-review/blockers_min.py`, identical in both environments:

```
1 torus, two neighbouring centres: [(2, 4), (3, 8)] expected 8 and 8
2 swap 0<->3, 1<->2: [(2, 2), (3, 3), (1, 1), (0, 0)] expected [(3,3),(2,2),(1,1),(0,0)]
3 capacity 1, three agents on one cell: remaining -2 full? False
4 non-torus, placed at (-1, 2) without error
5 Grid(model,[5,5]).place_to_empty: TypeError Cannot cast array data from dtype('float64') to dtype('int64') according to the rule 'safe'
```

### B1. Neighbourhoods are wrong on a torus and for hexagons

- **Torus, more than one centre** (`abstract/space.py:1511`): duplicates are dropped on the neighbour's coordinates only, so a cell shared by two agents is kept for one of them. Every vectorised torus model with nearby agents is affected. Fix: include the centre columns in the subset.
- **Torus, large radius**: when the neighbourhood wraps onto itself the centre comes back even with `include_center=False`, and twice with `True` (3x3, radius 3). Mesa excludes it.
- **Hexagonal, radius 2 or more** (`:1729-1736`): the table of in-between directions is wrong. Radius 2 around (4,4) gives 18 rows but 15 distinct cells, with real neighbours missing. `tests/test_grid.py:523-605` asserts this output, for example (4,5) in both ring 1 and ring 2 of (5,4). Correct table, in the order of `directions`: `(0,-1), (-1,0), (-1,1), (0,1), (1,0), (1,-1)`.
- **Hexagonal with a radius list** (`:1411-1416`): `radius_df` is overwritten. On Polars 1.36 `radius=[1,1]` returns 0 rows instead of 12, and `[1,2]` gives 18 rows for the second centre and none for the first. On 2.2 it raises `ShapeError` (#207). PR #211 fixes this, so it is a wrong-results fix as well as a compatibility fix.

If the hexagon is not fixed, raise an error for radius above 1.

### B2. `swap_agents` swaps the wrong pairs

`abstract/space.py:245-252`: rows come back in table order but receive ids in argument order. One pair works. With several pairs, agents end up in each other's places whenever the argument order differs from table order. The random run hit this 31 times. Fix: reindex both frames to `ids0` / `ids1`.

### B3. Bounds checks miss most bad positions

`abstract/space.py:1582` marks a position out of bounds only if **all** coordinates are. `out_of_bounds([[0,10],[10,10]])` on 5x5 gives `False, True`. A negative coordinate is stored as is, and NumPy indexing charges the capacity to the opposite edge. A too-large one raises a bare `IndexError` halfway: moving two agents to `[3,3]` and `[2,7]` leaves both in place but frees their old cells (remaining capacity 25 instead of 23).

On a torus, placement does not wrap: `[-1,-1]` is stored as (-1,-1) and then missed by `get_neighbors`; `[5,5]` on 5x5 raises `IndexError`.

### B4. Cell capacity is not enforced

`abstract/space.py:1882-1891` compares only the grid total. Overfilling a cell drives its capacity negative, after which it is neither full nor available (`_full_cell_condition` tests `== 0`). Mesa raises (`CellFullException` in 4). Fix: compute the new capacity first, raise if any cell is negative, then commit.

### B5. Agents born or removed during a run break the space

`scripts/space-review/birth.py` and `remove_probe.py`.

- **Births**: `AgentSet.add` on a registered set does not refresh the registry's id cache (`concrete/agentsetregistry.py:614,719`). `place_agents`, `place_to_empty` and `move_to_empty` then raise `ValueError: Some agents are not in the model`. I found no public way to refresh it. Not fixed by #206, #212 or the branch. Under `python -O` it works, because the check disappears.
- **Deaths**: `AgentSet.remove` and `discard` leave the agent in the space, occupying its cell and showing up in `get_neighbors`. Only removing a whole set through the registry cleans up (`agentsetregistry.py:529`). Mesa's `agent.remove()` empties the cell. The shipped Sugarscape example has this bug: after 15 steps 332 ants live and the space holds 400. The advanced tutorial uses the same `discard` call (`3_advanced_tutorial.py:629-640`; INFERRED there, I did not run the tutorial).

### B6. The documented first example crashes

`docs/general/user-guide/1_classes.md:62-64` uses `Grid(self, (width, height))` and `place_to_empty`. With the default infinite capacity, `place_to_empty`, `place_to_available`, `move_to_empty`, `random_pos` and `sample_cells(n)` all raise the `TypeError` above (`concrete/space.py:130-137`, float repeat counts). `move_to_available` uses the same code (INFERRED). No test samples a grid with default capacity. Fix: cast the counts to int.

## SHOULD

All VERIFIED with `probe_main.py` or `more_main.py`, except where marked.

1. **Decide what `radius` means.** For Moore and von Neumann, main returns rays only. Radius 2 gives 16 and 8 cells; Mesa gives 24 and 12. The docstring does not say so. The Sugarscape tutorial relies on the rays (ants look along the axes), while the hexagon code tries to return a full disc. I suggest Mesa's meaning for `radius` and an explicit option for rays. At minimum, document it.
2. **`get_neighbors` does not say whose neighbours they are.** It returns `agent_id, dim_0, dim_1` once per neighbour, with no centre columns, although the docstring promises `_center` columns. "Count neighbours per agent" needs a hand-written join. `get_neighborhood(agents=...)` also omits the agent id, so agents in one cell cannot be told apart, and with a radius list their rows multiply (48 instead of 24). The branch adds `agent_id` to neighbourhoods, which is worth copying.
3. **`place_to_empty` / `move_to_empty` can put several agents in one "empty" cell** when capacity is above 1: 6 agents, capacity 2, 50 seeds, distinct cells were 6 in only 20 runs. Sample without replacement for `"empty"`.
4. **`sample_cells("any")` and `random_pos` never return full cells** (`abstract/space.py:916` returns the capacity array as the mask).
5. **Per-cell capacity on a grid with default capacity cannot be set**: `set_cells(..., {"capacity": ...})` raises `ValueError: must specify either a fill value or strategy`.
6. **Distances ignore the torus**: (0,0) to (9,9) on a 10x10 torus is 12.73. On hexagonal grids the distance is Euclidean on axial coordinates, so a direct neighbour can be 1.41 away. Fix or document.
7. **Inputs that the type hints allow but that crash**: `set_cells(coords, DataFrame)`, `grid[DataFrame]`, `grid[ndarray]` (ambiguous truth value) and slices.
8. **`set_cells` accepts out-of-bounds and duplicate coordinates** and stores them.
9. **The same id twice in one call** creates two rows for one agent. The docstring promises a `ValueError`.
10. **`capacity=0` means infinite** (`if not capacity`).

## LATER

- `grid.cells` holds only cells that were given properties: on a 5x5 grid with 2 placed agents it has 0 rows. With several agents per cell it repeats the cell, so summing a property double-counts (INFERRED from the join at `:1554`; there is a TODO).
- `hasattr(grid, "x")` raises `ColumnNotFoundError`, and pickling a grid gives `RecursionError` (`__getattr__`, `:1127`).
- Validation disappears under `python -O`.
- Normalised direction between equal positions is NaN.
- PR #118: close. See below.

## Good as it is

Radius-1 neighbourhoods without a torus and with a single radius; place, move, remove and single swaps with valid input; capacity bookkeeping for those, including per-cell capacity on a finite grid; the empty/full/available tables; copies (shallow, deep, `inplace=False`); seeding. None of these failed in the random runs.

The API is usable and the vectorised verbs (`place_agents`, `move_to_empty`, `get_neighborhood`) are clear. It resembles Mesa's old grids more than its cell space: no cell objects, one `Grid` with a `neighborhood_type` string, columns `dim_0`/`dim_1`. That is reasonable for a dataframe library.

## The branch `performance-improvement-sugarscape`

### Public API changes

- **Gone from `Grid`**: `available_cells`, `empty_cells`, `full_cells`, `get_cells`, `set_cells`, `sample_cells`, `random_pos`, `is_available`, `is_empty`, `is_full`, `remaining_capacity`, `get_neighborhood`, `get_neighbors`, and `grid[...]`. No deprecation path.
- **New**: `grid.cells(...)` with `.update`, `.lookup`, `.sample`, `.empty` and so on, `grid.neighborhood(radius, target, include=...)`, `grid.move_all`, `grid.move_to_best`.
- **Changed meaning**: `grid.cells` was a DataFrame and becomes a callable object.
- **Outside space**: `AgentSet.set` becomes `update`, and `lookup` is added.

### Correctness (VERIFIED, `perf_probe.py`, `nonumba_teleport.py`, `df_path.py`)

- **`move_to_best` teleports agents without Numba, and always on hexagonal grids.** With radius 1, 356 of 400 agents moved further than 1 cell; with Numba on a von Neumann grid, 0 of 400. Cause: `concrete/space/grid.py:613` uses `inv_sort_move[pos_o]` where it needs `sort_move[pos_o]`, so agents get each other's candidates. With that one change, 300 random cases had no violations and both paths agreed.
- **`move_to_best` does nothing with the default capacity**: infinity is cast to int64, so no cell looks free. The agent stayed at (2,2) next to the best cell, with only a NumPy cast warning.
- **Per-cell capacity is lost** after a full move with a NumPy array (remaining 0, expected 2). With per-cell capacity, `move_to_best` can raise "Not enough capacity".
- `move_all` replaces the agent table without checking membership: moving #1 and #2 when #0 and #1 are placed drops #0.
- `cells.update(mask="empty")` matches no cells when capacity is infinite.
- On a torus, `move_agents` can overwrite the caller's coordinate array.
- `neighborhood(1, [id_a, id_b])` on a 2D grid reads two ids as one coordinate and raises a confusing error. A Series works.
- Fixed compared with main: hexagon with a radius list, and torus neighbourhoods when called with agents. Coordinate targets still have the torus bug.

### Tests and maintainability

- `move_to_best` has no tests: commit db9ea10 removed its suite. That is why the suite passes.
- `_grid_fastpath.py` is 2,372 lines; 658 of them, in 16 functions, are never reached from `Grid` (`reach.py`). Kernels have both Numba and Python versions, behind four environment variables. I would not call this maintainable for a two- or three-person project in its present form.
- Rough timing, one laptop, two runs each, Sugarscape with 20,000 agents on 400x400, one step: main 313-326 ms, branch 65-74 ms, branch without Numba 941 ms (one run). Main's figure includes dead agents. The gain is real, but only with Numba.

### Conflicts

- None with main. With #211: `abstract/space.py` and `test_grid.py` (deleted on the branch) and `concrete/agentset.py`. With #212: `concrete/agentset.py`. #206 and #210 conflict only in a deleted example script. #195 merges cleanly.

### What to keep for 0.3.0

`move_to_best` answers #108 and is worth having. It can be added to main's API without renaming anything: one method, the reachable kernels, tests against a reference, and either Numba as an optional extra or a correct plain path. The cells/neighborhood split is a separate choice and should be its own PR.

**PR #118** has the same goal but starts from April 2025 (pandas backend, old class names) and conflicts in more than 25 files. From reading: given a list of ids it moves every placed agent, and it falls back to radius 1 or to the first radius when lengths differ. Its useful idea is ranking on several attributes with min or max. **#82** (movement methods on `AgentSet`) is additive and can wait.

## Changes that would hurt users after the release

| Change | Effect later | Advice |
|---|---|---|
| `radius` from rays to disc | silent, different model results | decide now |
| `get_neighbors` with one row per pair, or centre columns | silent, counts change | decide now |
| `place_to_empty` one agent per cell | silent, seeded runs change | fix now |
| Wrapping, bounds and capacity errors | new exceptions in running models | fix now |
| `grid.cells` from DataFrame to object | `grid.cells.filter(...)` breaks, no clean deprecation | decide whether it will ever happen; if so, do it now or pick another name |
| Rename `get_neighborhood`, `set_cells`, `empty_cells`, `AgentSet.set` | loud, can be deprecated | later is fine |
| Adding `move_to_best`, `AgentSet.move_to_*` | none | later |

## Not checked

- Performance beyond the timing above; memory use.
- Three or more dimensions beyond one radius-1 count (26, correct).
- The statistical distribution of sampled cells or of the lottery in `move_to_best`.
- The branch's `AgentSet` changes, except that its tests pass.
- PR #118 was read, not run. Type checking with beartype was only exercised through the test suites.
- The proposed fixes for B2 to B6 were not implemented; only the torus and hexagon fixes were tried (`fix_check.py`).
