# Core review: Model, AgentSet, AgentSetRegistry, mixins, types

Reviewed at main 8abb26f. Reproducers are in `scripts/core-review/`.

## Conclusion

Not ready for a stable label yet, but close. The table operations are sound: 400 random sequences of add, remove, set, sort, shuffle and masked `do` matched a plain list-of-dicts model exactly, in both environments. What is broken is everything around the table: the active selection, masked `do` when agents are born or die, dead agents on the grid, a few natural `set` calls, and seeding. These give wrong results without an error, and most need only a mask, a removal or a random draw, so ordinary models will hit them.

The fix is small. A sketch on top of PRs #206, #210, #211 and #212 repairs the selection, masked `do`, ghost agents, null masks, stale ids and `select(n)` with +41/-77 lines (`fix_sketch.diff`, no new tests, not reviewed by anyone). The existing suite passes with it (148 passed, 1 skipped, locked env), and the random sequences that failed in 313 of 400 cases with the selection checked now fail in 0 of 400, in both environments.

The main decision is about the API: the unmerged performance branch removes `AgentSet.set` and adds `update` and `lookup`. Releasing `set` as stable and dropping it one version later is the thing to avoid.

## Environments

| Label | Python / Polars / NumPy | Tree |
|---|---|---|
| locked | 3.13.7 / 1.36.1 / 2.3.5 | main |
| newest | 3.15.3 / 2.2.0 / 2.5.5 | main + #210 (main cannot be imported there, #209), and "combo" = main + #206 + #210 + #211 + #212 |

The newest env has no boto3 or psycopg2, which `concrete/datacollector.py:58-66` imports unconditionally, so I put empty stand-ins on the path. The four PRs apply together without conflicts.

All findings below are VERIFIED unless marked otherwise, on main in the locked env; `probes.py` gives the same outcome in the newest env except where noted. Outputs: `out_*.txt`.

## BLOCKER

### B1. The active selection drifts away from the agents

`shuffle` (`concrete/agentset.py:404`), `sort` (`:413`) and the `df` setter (`:653`) reorder rows but leave the boolean `_mask` as it was. Every `set` call resets the selection to all agents, because `:380` passes the whole index as "active".

```python
a.select(a["w"] >= 3); a.sort("w", ascending=False); a.active_agents["w"]   # w = 1,2,3,4
# [2, 1]                 expected [4, 3]

a.select(a["w"] >= 3); a["active", "w"] += 10; a["active", "w"] += 10
# [11, 12, 23, 24]       expected [1, 2, 23, 24]; active agents go from 2 to 4
```

- The second one is the pattern from the README and tutorial with one more line. The README itself is safe only because it writes to "active" once per `select`.
- History: `shuffle` has this problem by design of the mask; the reset in `set` came in with #110 (e757571).
- Selections built with an expression, and also a bare `select()`, are stored as a lazy expression (`:502`, `:515`), so an expression selection changes whenever the data does. A bare `select()` followed by `add` raises `ShapeError`. Followed by `remove` down to one row, Polars 1.36.1 returns that agent twice from `active_agents`; Polars 2.2.0 raises.
- PR #212 fixes only the first `add` on an empty set, not any of the above.

Fix: always store an eager boolean Series, carry it through `shuffle` and `sort`, and leave it alone in `set`.

### B2. Masked `do` loses births and brings back the dead

`do(..., mask=...)` runs the method on a deep copy and merges the result back (`:273-291`, `_concatenate_agentsets` `:428`). The merge joins on the original index, so new agents vanish, and removed agents are re-added from the original before the "was it removed" check runs.

```
w = [1,2,3,4], mask = w > 2                       got              expected
self["w"] -= 1; self.add(one child per agent)     [1, 2, 2, 3]     [1, 2, 2, 3, 100, 100]
self["w"] -= 3; self.remove(self["w"] <= 0)       [1, 2, 3, 1]     [1, 2, 1]
```

In the second case the dead agent returns with its old state. If the method adds or removes before setting anything, main raises `ShapeError` instead, and **#212 turns the `add` case from an error into silent loss** (`birth_first` in `probes3.py`).

The deep copy also replaces every other attribute of the set. A set that keeps `self.grid = model.space` ends up moving agents in a private copy of the grid: afterwards `a.grid is model.space` is `False` and `model.space` is unchanged. A list held outside the set received 1 of 3 appends.

Fix: merge properly (in the sketch). The attribute copying needs a design choice; the simplest is to run the method on the set itself with a temporarily narrowed frame, or to drop `mask` from `do`.

### B3. Dead agents stay on the grid

`AgentSet.remove` and `discard` (`:310`) never tell the space. The cells stay occupied for the rest of the run. Before #172 the container's `remove` accepted agent ids and called `space.remove_agents`; that path was dropped.

```
alive 1 | on grid 2 | empty cells 0
place_to_empty(new agent) -> AssertionError: Requested sample size exceeds the total available capacity.
```

The repository's own Sugarscape example is affected (`ghosts.py`, `ghosts2.py`; 400 agents, 40x40, capacity 1). After 30 steps 284 agents are alive and 116 dead ones are still on the grid. Ghost cells count as full, so they never regrow sugar. After 60 steps, shipped against the same example with cells freed (alive, total sugar):

| Seed | Shipped | Cells freed |
|---|---|---|
| 1 | 258, 16466 | 261, 16843 |
| 2 | 255, 16679 | 259, 17281 |
| 3 | 243, 15605 | 256, 15925 |
| 4 | 244, 15169 | 244, 16218 |
| 5 | 254, 16443 | 248, 17181 |

Total sugar is lower as shipped for all five seeds. The advanced tutorial uses the same `discard(starved)` code (`3_advanced_tutorial.py:638`).

### B4. `set` silently destroys or misplaces data

- **Null in a mask wipes the row.** `a[a["e"] > 3, "w"] = 100` with `e = [5, None, 1]` gives rows `(100, 5), (None, None), (3, 1)`: the middle agent loses all its attributes. A null is neither selected nor unselected (`:375-379`).
- **A column named `active` or `all`.** `a["active"] = False` sets every column of every active agent: `{'w': [0, 0, 0], 'active': [False, False, False]}` (`abstract/agentset.py:626-629`). Reading `a["active"]` does the opposite and looks for a column. Reserve these names or, better, only accept mask words in the tuple form.
- **Several columns from a DataFrame.** `a[["x", "y"]] = df[["x", "y"]]` puts the first column in both, unless the frame happens to have as many rows as columns (`:344-360`).
- **Duplicate ids in a mask duplicate the agent.** `a[pl.Series([i, i]), "w"] = 9` on 3 agents leaves 4 rows with 3 unique ids.

The performance branch already handles nulls and duplicates and raises for a multi-column DataFrame, but still has the `active` column bug (`perf_active.py`).

### B5. A seed does not make a run reproducible

`select(n=...)` samples without a seed (`:397`), although `shuffle` draws one from the model. Every documented money model also uses `self.df.sample(...)` unseeded (README.md:122, getting-started, tutorials 2 and 4).

```
seed=42                unique_id   shuffle     select(n=10)   README model
locked, process 1      68f59a15    a979ec5b    1db660bc       dce8d6d0
locked, process 2      68f59a15    a979ec5b    e2a9ad84       26c6a940
newest, process 1      68f59a15    a979ec5b    dcb7597b       47e94f29
```

Ids, `shuffle` and `model.random` are identical across processes and across both environments, so fixing the two causes should be enough. In the docs use `sample(..., seed=int(self.random.integers(2**31 - 1)))`, or offer a small `AgentSet.sample`.

### Already known, needed too

#204, #207 and #209 are real. #206, #210, #211 and #212 fix what they claim and work together: the core tests pass in the locked env (101 passed) and, without the registry file, in the newest (107 passed, including the grid tests). Merge #212 together with the B2 fix.

## SHOULD

Wrong without an error:

- **`discard` drops nothing if one id is unknown.** `a.discard([known, 12345])` leaves all 3 agents (`abstract/agentset.py:128`). The same goes for `-=` and `-`.
- **Stale `model.sets.ids`.** After `agents.add(...)` outside `sets.do`, placing the new agent raises "Some agents are not present in the model", and `sets.remove(agents)` raises too. `sets.do(..., return_results=True)` leaves it stale as well. Compute `ids` on access.
- **A set that removes itself during `sets.do`** is written back by position (`concrete/agentsetregistry.py:479`). `do("step", sets="C")` gives `['C']` where `['B']` is expected; `model.step()` raises `IndexError`.
- **`sets.contains([...])` follows registry order**, not input order as documented (`:609`). `contains([new, s0])` returns `[True, False]`.
- **`model.sets.shuffle()` does nothing by default.** It is the only method with `inplace=False`. Both `shuffle` and `sort` claim to order the sets but order the rows inside them.
- **"Not in place" registry calls change the original.** `sets + other` renames `other` (`A` to `A_1`); `sets.remove("A", inplace=False)` empties the live grid. `sets - a` returns an unchanged copy, and `test__sub__` pins that.
- **`agents.wealth += 1` does nothing to the agents.** It creates an instance attribute that then hides the column: `a.w` is `[2, 3, 4]`, `a.df["w"]` is `[1, 2, 3]`. Mesa users will write this. Raise in `__setattr__` when the name is a column.
- **`get(pl.col("w") * 10)` returns `w` unchanged** (`:303`), although the hint accepts expressions.
- **`copy.deepcopy(model)` shares the original.** `copy.sets.model is original` is `True`, and shuffling the copy advances the original's RNG. Pickling works correctly.
- **`reset_randomizer(None)` picks a new seed**; its docstring says it reuses the current one (`model.py:108`).
- **`a["m"] = 0` creates an Int32 column**, which then wraps: two additions of 2,000,000,000 give `-294967296`.
- **Mixed types become strings.** Adding `{"w": ["oops"]}` to an integer column turns all values into strings.
- **Getting-started snippet (`0_getting-started.md:88-98`)**: `pl.ones(n)` fails; with `eager=True` it raises on main, and with #212 it creates money (total 100, 100, 132, 160, 179, 197) because it never calls `select`.

Broken or misleading, with an error:

- `agents[mask]` and `agents.get()` always raise `TypeError`: the concrete `get` has no default for `attr_names` (`:293`), the abstract one does.
- `agents["state"] = "S"` raises `ShapeError`, because a string is treated as a collection (`:346`). Expressions as values are accepted by the code but raise `TypeError`. `None` gives an unrelated message.
- NumPy arrays and lists of booleans do not work as masks.
- `hasattr(agents, "x")` raises `ColumnNotFoundError`. `reversed(agents)` always raises. `agents.pos` without a space raises `ValueError`, not the documented `AttributeError`, since `Model.space` raises where its users expect `None`.
- `model.sets.typo` returns `{}` on an empty registry, and `model.sets.step` returns a dict of methods. The `agentset.py` module docstring recommends `self.sets.step()`, which cannot work.
- Under `python -O`, unpickling an AgentSet hits `RecursionError`, and a missing `super().__init__()` makes `model.sets` return `None`.
- `add` on an AgentSet advises `agents.agents.drop(...)`, which does not exist. The `name` docstring promises a snake_case conversion that does not happen.

## Runtime type checking on and off

- Results are the same. Of all probes only `Model(seed=np.int64(4))` differs: accepted without checking, rejected with it.
- Checking is less complete than it looks. On import, beartype emits 13 warnings that it could not decorate a function or property, so those run unchecked. They include `AgentSet.__init__` and `AgentSetRegistry.do` and `remove`. The cause is annotations such as `mesa_frames.concrete.model.Model` that do not exist yet at import time.
- The suite only passes with checking on. With it off, `test_contains`, `test_keys` and the data collector's `test__init__` fail because they expect beartype's error. `test_agentsetregistry.py` cannot be collected without beartype. Users run with it off, so CI should run both.

## Public API verdicts

22 public names on `AgentSet`, 18 on `AgentSetRegistry`, 7 on `Model`.

| Symbol | Verdict | Why |
|---|---|---|
| `mesa_frames.{Model, AgentSet, AgentSetRegistry, Grid, DataCollector}` | keep | Right size |
| `Model.step`, `steps`, `sets`, `running` | keep | Remove the duplicate `steps` definition |
| `Model(seed=)`, `seed`, `random` | change | Mesa 4 rejects `seed`, uses `rng=`, and has `model.rng` as the NumPy generator and `model.random` as the standard-library one. Add `rng`; decide on `random` |
| `Model.run_model` | change | Mesa 4 uses `run_for` and `run_until`; see decisions |
| `Model.reset_randomizer` | change | Fix `None` |
| `Model.space` | change | Return `None` when unset, as its users expect |
| `Model.current_id` | remove | Never used |
| `AgentSet.df`, `index`, `model`, `random`, `space`, `pos`, `name`, `step` | keep | The `df` setter must keep the selection in step |
| `AgentSet.add`, `+=` | keep | Drop adding a bare list of values: positional and easy to get wrong |
| `AgentSet.remove`, `discard`, `-=` | change | Free cells; partial discard |
| `AgentSet.set`, `[]=` | change | B4; settle `set` or `update` first |
| `AgentSet.get`, `[]` | change | Defaults, expressions; `a[["w"]]` returns a Series though typed as a DataFrame |
| `AgentSet.select`, `active_agents`, `inactive_agents` | change | B1. Defaults to in place, unlike Mesa's `select` |
| `AgentSet.do` | change | B2 |
| `AgentSet.shuffle`, `sort` | change | B1 |
| `AgentSet.contains`, `in`, `len`, iteration | keep | |
| `AgentSet.rename`, `name` setter | change | Two ways to do one thing; keep one |
| `AgentSet.copy` | change | Hide `memo` and `skip` |
| `AgentSet` `+`, `-`, `reversed` | remove | Copies keep the same ids, so they cannot join the registry; `reversed` never worked |
| `agents.column` reading | keep | Raise `AttributeError` for unknown names; block writing |
| `AgentSetRegistry.add`, `+=`, `remove`, `[]`, `get`, `in`, `len`, iteration, `do` | keep | After the fixes above. `do(sets="Typo")` should raise |
| `AgentSetRegistry.ids` | change | Compute on access |
| `AgentSetRegistry.keys`, `items`, `values` | keep | Drop `key_by`, or keep it only on `do` |
| `AgentSetRegistry.contains` | change | Alignment; `in` covers the common case |
| `AgentSetRegistry.discard` | remove | `remove` already ignores missing sets |
| `AgentSetRegistry.replace`, `[]=` | private | `replace({0: x, 1: y})` allows duplicate names; only `[]=` uses it |
| `AgentSetRegistry.rename` | change | Drop batch, `mode` and `on_conflict` |
| `AgentSetRegistry.shuffle`, `sort` | remove | They do not do what they say; `do("shuffle")` works |
| `AgentSetRegistry` `+`, `-`, `-=`, `inplace=False` | remove | Broken as shown |
| `model.sets.column` (`__getattr__`) | remove | Hides typos |
| `mesa_frames.abstract.*`, `PolarsMixin`, `types_` | private | Say so in the docs; no need to move files now |

The common cut is `inplace=False`. It deep-copies whole sets, causes several of the bugs above, and a frame library does not need it: users already have `agents.df`.

## Structure (#122)

LATER, and not a release condition. The abstract classes and mixins are 2,464 lines for one backend. `AgentSet` uses 3 of the 34 mixin helpers, so it can drop the mixin in a few lines; the rest belongs to `space.py`, which the performance branch rewrites. Of the 34, 3 have no caller (`_df_column_names`, `_df_iterator`, `_df_set_index`). Also unused: `_check_ids_presence`, `_generate_name`. The split also causes real bugs: the `get` default above differs between the two layers.

## Tests

- Coverage is 91% for `agentset.py`, 85% for the registry and 86% for `model.py` (locked env, type checking off, PostgreSQL test skipped). None of the blockers is caught, because the tests rarely chain two operations.
- All 34 tests in `test_mixin.py` test private helpers. They will go with #122; do not extend them.
- Some tests pin bugs or nothing: `test__sub__` asserts that subtraction does not subtract; the registry's `test_shuffle` checks only the length; `test__reversed__` reverses a list, not the set; `test_contains` checks only order-symmetric cases.
- Missing: selection after shuffle, sort, set and add; births and deaths in masked `do`; removal with a space; nulls in masks; same seed, same result; deep copies.
- **#19:** #212 does what is needed. **#20:** close or narrow it. `model_based.py` (about 45 lines, no new dependency) found the selection bugs at once and could become one test; `deal` is not worth it. **#62:** a few tests for `seed`, `reset_randomizer`, `space` and `run_model`; the open offer in the issue covers this.

## Good as it is

Row order and alignment: a masked `set` on 1 million shuffled rows kept order and values in both environments, and values assigned by id land on the right agent. Id generation is unique, seeded and stable across versions. `step` wrapping counts once, also with `super().step()`. Named sets and lookup by name or type work well.

## Decisions for the maintainers

1. **`set` or `update`?** Either take the `update` part of the performance branch now, or keep `set` and commit to it. That branch also fixes most of B4, plus the reset in B1, but not `shuffle`, `sort`, masked `do` or `select(n)`.
2. **Keep the active selection at all?** It is state that every method must maintain. Fixing it is cheap; passing masks explicitly would remove the whole class of bugs, but breaks the README pattern.
3. **How far to follow Mesa 4** on `rng`, `random`, and running a model. In Mesa 4 main, calling `model.step()` yourself raises an error. mesa-frames could stay on `step()` for 0.x if the docs say so.
4. **Drop `inplace=False` and the copying operators?** I would, before the API is called stable.

## Not checked

- `space.py` and the data collector, except where the core touches them.
- Speed, including the cost of the deep copy in masked `do`.
- GPU or lazy frames, threads, Python 3.11 and 3.12, Linux and macOS.
- Whether 0.1.0-alpha had B1 and B2; I only read the history for the parts named above.
- The fix sketch is a size estimate, not a reviewed patch. It leaves duplicate ids, the `active` column, multi-column frames and attribute copying open.

