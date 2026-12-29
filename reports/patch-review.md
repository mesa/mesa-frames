# Independent review of the draft patches

Reviewed 2026-12-29: `patches/1-selection.patch` to `7-release.patch`, by comparing `src/verify-merged` (before) with `src/fixes-final` (after). Scripts and output are in `scripts/patch-review/`. Everything is VERIFIED by a run unless marked INFERRED. Line numbers refer to `src/fixes-final`.

## Conclusion

The patches fix what they claim. 220 random runs of 25 steps, checked against a plain-Python model after every step, gave no differences on the patched tree (140 with Polars 1.36.1, 80 with 2.2.0). On the tree before the patches, all 50 runs failed.

Not ready to merge as is. **One new silent error needs a decision first:** while a masked `do` runs, the other agents of that set disappear for the whole model (finding 1). Five smaller points need a change, all a line or a sentence: `swap_agents` with a repeated id, `select(filter_func=...)` that returns an expression, the wheel check in the release workflow, outdated numbers in the advanced tutorial, and a claim about deaths that isn't true for `self.df = ...`.

Both suites pass on the patched tree: 214 passed, 1 skipped (locked); 209 passed, 1 skipped, 3 deselected (new).

## Findings

### 1. HIGH, silent: a masked `do` hides the other agents from the rest of the model

Patch 1, `mesa_frames/concrete/agentset.py:263-302` (`do`, `_set_aside_others`).

The method now runs on the live set with the other agents taken out of it. `model.sets["A"]`, `model.sets.ids` and every reporter or helper that reads the set see only the masked agents until the method returns. Before, the method ran on a copy and the model still showed everybody. Four agents with wealth 1 to 4 in a 3x3 grid; the mask is `w > 2`:

```python
def share(self):  # with do("share", mask=a["w"] > 2)
    self["share"] = self["w"] / self.model.sets["A"]["w"].sum()

def seen(self):   # wealth of the agents in neighbouring cells
    near = self.model.space.get_neighbors(1, agents=self)
    self.model.result = near.join(self.model.sets["A"].df, left_on="agent_id", right_on="unique_id")["w"].sort().to_list()

def eat(self):    # prey is agent 1, outside the mask
    self.model.sets["A"].remove(self.model.prey)
```

| | before | after |
|---|---|---|
| `share` | 0.3, 0.4 | 0.429, 0.571 |
| `seen` | [1, 2] | [] |
| `eat` | agent removed (its cell stays taken) | `KeyError: Some 'unique_id' of mask are not present in DataFrame` |

Writing to or moving agents outside the mask raises as well. This is a new silent error for methods that only read, the case where the old code was right. The random test can't see it, because it only checks the state after each step.

The trade-off: births need the live set (to be placed at once), reads need the full set. Options:

- **Drop `mask` from `do`** (an open decision). No doc or example uses it, and `set`/`get` with a mask cover the simple cases. This also removes `_set_aside_others` and `_merge_others`. I would do this.
- Keep it, and say in the docstring of `do` (`abstract/agentset.py:193`) and the release notes: "While the method runs, the set contains only these agents, also when it is read through the model."
- Go back to a copy. Then reads are right, but newborns can't be placed in the same method and deaths have to be found by comparing ids afterwards.

### 2. MEDIUM, silent: `swap_agents` with a repeated id duplicates an agent

Patch 4, `mesa_frames/abstract/space.py:242-247`. Before, this raised, though with an unclear message.

```python
m.space.swap_agents(i[[0, 0]], i[[1, 2]])   # agents 0 to 3, capacity 1
```

```text
before  ShapeError: unable to add a column of length 2 to a DataFrame of height 1
after   [(3, 1, 0), (1, 0, 0), (2, 0, 0), (0, 0, 1), (0, 0, 2)]    agent 0 is in two cells, 1 and 2 share one
```

Fix, tried in a copy (raises; `test_agentset.py` and `test_grid.py` pass), next to the other checks:

```python
if ids0.is_duplicated().any() or ids1.is_duplicated().any():
    raise ValueError("Some agents are present multiple times")
```

### 3. MEDIUM, loud: `select(filter_func=...)` that returns an expression breaks later calls

Patches 1 and 2, `mesa_frames/concrete/agentset.py:433`. `_mask` is now assumed to be a Series, but this path can still store an expression. The annotation says the function returns a Series; an expression worked in most calls.

```python
a.select(filter_func=lambda s: pl.col("w") > 2)   # accepted
a.sort("w")
```

```text
before  active = [3, 4]
after   TypeError: Series constructor called with unsupported type 'Expr' for the `values` parameter
```

`shuffle` and `a["active", "w"] = 0` fail too. Fix, tried in the same copy; it also replaces the `fill_null`:

```python
mask = mask & obj._get_bool_mask(filter_func(obj))
```

### 4. MEDIUM: the release workflow tests the checkout, not the wheel

Patch 7, `.github/workflows/release.yml:22`. `python -c` puts the current folder first on the import path, and that is the repository. A wheel without some of the package files would pass. The dependencies are tested, because they come from the wheel. In the patched tree:

```text
python -c "import mesa_frames; print(mesa_frames.__file__)"      ...\src\fixes-final\mesa_frames\__init__.py
python -P -c "import mesa_frames; print(mesa_frames.__file__)"   the installed package
```

Fix: `python -P -c` (Python 3.11 and later).

### 5. MEDIUM: the advanced tutorial quotes numbers that these patches change

Patch 3 frees the cells of dead agents, so the results of `docs/general/tutorials/3_advanced_tutorial.py` change. Section 5 (after line 1632) says for seed 42 that "the final-step Gini differs by ≈0.045" and mentions "a few more retirements" under the parallel rule. Neither holds any more:

| seed 42, 60 steps | Gini sequential / parallel | difference | alive sequential / parallel |
|---|---|---|---|
| before | 0.3041 / 0.2590 | 0.045 | 60 / 57 |
| after | 0.2775 / 0.2934 | 0.016 | 60 / 63 |

Fix: update or remove both statements in patch 6. The Numba variant still equals the sequential one, before and after.

### 6. MEDIUM, silent: deaths through `self.df = ...` still leave agents on the grid

Patches 3 and 6. The user guide now says "Agents that are removed from their set are also removed from the grid" (`docs/general/user-guide/1_classes.md:52`), but the `df` setter (`agentset.py:627`) doesn't do that:

```text
a.df = a.df.filter(pl.col("w") > 2)      agents: 2, on the grid: 4
```

This is old behaviour, but filtering `df` is the natural Polars way to remove agents, and the getting-started guide assigns to `self.df`. Smallest fix: "Agents removed with `remove` or `discard` are also removed from the grid; assigning to `df` doesn't do that." Freeing the cells in the setter would be better for users, but adds a comparison of ids to every assignment.

### 7. LOW

- **Patch 7 removes the Hatch environments, but `docs/general/development/index.md:18-24` recommends `hatch shell dev`,** and `CONTRIBUTING.md:112` mentions it too. Replace it with `uv sync` plus the environment variable. INFERRED: it didn't work before either, because of the same `include-group` entry that breaks the test environment.
- **`discard` with a NumPy array raises** `ValueError: The truth value of an array...` (`agentset.py:321`). Before, it silently removed nothing. `Collection[int]` in the annotation doesn't cover arrays, so either is defensible.
- **Reporter errors** (patch 5, `concrete/datacollector.py:241`). Any error in a reporter for the registry now leads to a second call per set. If that happens to work, the first error is lost. If not, the user first sees the second error: a wrong set name gives `ColumnNotFoundError: "Wolf"`, with the real `KeyError: Agent set 'Wolf' not found` above it as the cause. Acceptable, since registry and set can't be told apart otherwise.
- **`set(..., mask="active")` on a set without agents** now raises "Some agents are in the mask more than once", which is not the reason. It used to create agents.

## The release workflow, further

- The five pinned commits belong to the versions in the comments (checked with the GitHub API).
- **PyPI must know the new file name.** Trusted publishing matches on the workflow name, so add `release.yml` as publisher before the first tag. It is in the runbook in `data-packaging.md`; the pull request should say it too.
- **Nothing runs the test suite for a tag.** `build.yml` runs for pushes to `main` and `release**`, not for tags, and `publish` only needs `build`. A tag on an untested commit is published. Either require in the runbook that CI is green on that commit, or let the reviewer of the `release` environment check it.
- The tag check is strict in a good way: `v0.2.0` with version `0.2.0.dev0` stops before the upload. A tag like `v0.2.0-rc1` also stops, because the file is called `0.2.0rc1`.
- What goes away without a replacement: the changelog entry, the GitHub release with files, and the bump to the next development version. Put these in the pull request text.
- The patch does two things. Deleting the auto-merge, preview and CodeRabbit workflows isn't needed for the release, and is easier to approve as its own pull request.

## Behaviour changes to mention in the release notes

| Change | Effect on existing models |
|---|---|
| Dead agents leave the grid | Same seed gives other results. Sugarscape example, seed 1, 60 steps: 258 alive becomes 261, mean sugar 63.8 becomes 64.5. The result equals the old one with the cells freed by hand. Boltzmann is unchanged |
| Capacity is enforced per cell | `place_agents` and `move_agents` refuse the whole batch if one cell overflows, and don't say which. Models that moved agents at random with a limited capacity used to run, and will now stop |
| `set` keeps the selection | Code that relied on the reset (a second write to `"active"` reaching everybody) changes silently |
| Repeated ids in a mask raise | `a[sampled, "w"] += 1` with duplicates used to add agents |
| Positions wrap on a torus when placing | They used to raise, or to be stored as they were (a negative index). `is_empty` and `get_neighborhood(pos=...)` still don't wrap: `is_empty([[-1, 0]])` gives `False` for an empty cell, as before |
| A DataFrame as value is matched by column name | `a[["w"]] = df.select("v")` used to work and now raises `ColumnNotFoundError` |
| `do("shuffle", mask=...)` and `do("sort", mask=...)` | With a mask that covers all agents, this used to reorder the set. Now the original order is always restored, so the call does nothing |
| `flush` writes before it returns, and raises for memory storage | Large flushes now block. `max_worker` is gone: passing it raises `TypeError` |
| Collected columns that change type are merged | Also numbers with text: values 1 and "a" come back as "1" and "a", where it used to raise |
| `select(n=...)` uses the model's generator | Other random numbers after it, for the same seed |

## Speed

200,000 agents on a 700x700 grid, best of 3 to 5, two rounds, while other programs were running, so only large differences count (`speed_out.txt`):

| | before | after |
|---|---|---|
| Neighbourhood, torus | 108 to 123 ms | 47 to 52 ms |
| Neighbourhood, list of radii | 332 to 436 ms | 137 to 144 ms |
| Write to all or to active agents | 6.8 to 8.4 ms | 3.7 to 6.2 ms |
| `shuffle` | 1.0 to 1.3 ms | 3.1 to 4.8 ms |
| `sort`, already sorted | 0.01 to 0.02 ms | 2.0 to 2.6 ms |

Moving, placing, adding, removing and a masked `do` show no clear difference. The shipped examples aren't slower.

## What can be cut

- `_set_aside_others`, `_merge_others` and `TestMaskedDo`, if `mask` goes from `do`.
- The body of `AbstractAgentSet.discard`: the new `AgentSet.discard` replaces it, so the base method can be abstract, like `remove`.
- In `tests/test_grid.py`, the hand-written hexagon cells for radius 2 and 3 (patch 4 rewrites them): `test_neighborhood_matches_reference` covers the same cells and more, and is easier to check.
- In `TestBirthsAndDeathsOnGrid`: the cases `discard` and `-=`, which take the same path as `discard_unknown` and `remove`.

The rest is tight. The library code gets smaller: +182 and -285 lines over patches 1 to 6.

## Still open after the patches, not caused by them

- `set_cells(..., {"capacity": 1})` raises on a grid without a default capacity: `ValueError: must specify either a fill value or strategy`. Per-cell capacity only works if the grid has one.
- After `copy.deepcopy(model)`, deaths in the copy don't free cells in the copy (4 on the grid, 2 alive), because its sets still point to the original model. The original isn't touched.

## Not checked

- The workflow in a real run, and `uv build`.
- S3 and PostgreSQL.
- Rendered docs. The introductory and collector tutorials ran without errors on the patched tree; the advanced tutorial ran up to its comparison section, with Numba caching off. I didn't run the user guide's code blocks.
- Whether each new test fails on the old code.
- Python 3.11 and 3.12, and the lowest allowed Polars version (1.30).
- The random test uses at most two sets, seven starting agents each and 5x5 cells, and doesn't cover `inplace=False` on every method.
