# Verification of the claimed release blockers

Tested 2026-12-28 on a clean clone of main (8abb26f) and on main + #211, #210, #206, #212 merged in that order (no conflicts), locked env (Python 3.13, Polars 1.36.1). The core, space and collector checks on the merged tree were repeated with Polars 2.2.0 and gave the same outcomes apart from error wording. My own reproducers and their output are in `scripts/verify/` (`core.py`, `space.py`, `dc.py`, `seed.py`, `sugar.py`, `patches.py`, `docs_claims.py`, `extra.py`). VERIFIED unless marked.

## Conclusion

No claim is wrong as a whole, but several are overstated. The four PRs solve none of claims 1 to 11; they fix #204, #207, #209, a second `add`/`remove` on a fresh set, and hexagon neighbourhoods with a radius list. #212 also uncovers silent errors: on main many of these calls stop with a `ShapeError` on a set that was never written to, and after #212 they return a wrong answer.

`fix_sketch.diff` is the better base, but it is not ready to merge. It adds a new silent error and it can change the live grid from a copy.

## Verdicts

| # | Claim | Verdict | Silent or loud | Likelihood | Solved by | My grade |
|---|---|---|---|---|---|---|
| 1 | Selection wrong after `sort`, `shuffle` | CONFIRMED (shuffle: 170 of 200 seeds wrong) | silent | medium | both patches | BLOCKER |
| 1 | `set` resets the selection | CONFIRMED, not intended as far as I can find | silent | medium-high: two writes to `"active"` | both patches | BLOCKER |
| 1 | `df` setter leaves the mask | CONFIRMED | silent if the length stays equal, else `ShapeError` | low-medium; `self.df = ...` is in the getting-started guide | nothing | SHOULD |
| 2 | Masked `do` loses births, revives dead | CONFIRMED | silent after #212, or on main once the set was written to; some orders raise | low: no doc shows `do(mask=)` | sketch | BLOCKER, or drop `mask` |
| 2 | Masked `do` deep-copies other attributes | CONFIRMED | silent | low | nothing | SHOULD |
| 3 | Removed agents stay on the grid | CONFIRMED for `remove`, `discard`, `-=`, `sets.do("remove")` | silent | high: every grid model with deaths | sketch | BLOCKER |
| 3 | Same through the registry | OVERSTATED: `sets.remove(set)` does free the cells, `sets.remove(ids)` raises `TypeError` | - | - | - | - |
| 4 | Null in a mask wipes the row | CONFIRMED | silent | medium: columns with missing values | sketch | BLOCKER |
| 4 | Multi-column assignment copies the first column | CONFIRMED, and worse: `a[["x","y"]] += 1` puts x+1 in y | silent | medium | nothing | BLOCKER |
| 4 | Duplicate ids duplicate agents | CONFIRMED | silent | medium: `a[sampled_receivers, "w"] += 1` | nothing | BLOCKER (raise) |
| 4 | `a["active"] = False` overwrites all columns | CONFIRMED, also without such a column | silent (raises on a fresh set on main) | low-medium | nothing | SHOULD |
| 5 | Seed doesn't make a model reproducible | OVERSTATED: only `select(n=)` and unseeded `df.sample` | silent | high for people who copy the README | sketch for `select(n=)` | SHOULD, cheap |
| 6 | Newborns can't be placed in the same method | CONFIRMED | loud, misleading message | high for models with births | both patches, not inside masked `do` | SHOULD, high |
| 7 | Torus neighbourhoods dropped | CONFIRMED for `get_neighborhood`; `get_neighbors` returned the same three agents with and without torus | silent | high on a torus | nothing | BLOCKER |
| 7 | Hexagon radius 2 or more | CONFIRMED: 15 of 18 cells, 29 of 36 | silent | low | nothing | SHOULD: fix, or raise above radius 1 |
| 7 | Rays only for Moore and von Neumann | Behaviour CONFIRMED; deliberate in code, undocumented in the API | silent for Mesa users | medium-high | nothing | SHOULD: decide and document |
| 7 | `swap_agents` with several pairs | CONFIRMED, depends on argument order | silent | low | nothing | SHOULD |
| 7 | Partial bounds check | CONFIRMED | silent for `[-1, 2]`, also on a torus; `IndexError` above the edge | medium-high: random walk without own modulo | nothing | BLOCKER |
| 7 | Capacity not enforced | CONFIRMED; only the grid total is checked | silent | medium | nothing | BLOCKER |
| 7 | `place_to_empty` at default capacity | CONFIRMED | loud | very high: user guide and API page | nothing | BLOCKER |
| 8 | `flush` loses data, missing folder | CONFIRMED with the user guide's own settings | silent, unrecoverable | high | nothing | BLOCKER |
| 8 | `flush` with memory storage | OVERSTATED: clearing the buffer is the documented default, but nothing is saved | silent | medium | nothing | SHOULD: raise |
| 8 | Reporters fail for sets of different sizes | CONFIRMED | loud | high with two sets | nothing | SHOULD |
| 8 | `dc.data` raises after a dtype change | OVERSTATED: read fails, frames are still in memory; float to None works | loud, but after the run | medium | nothing | SHOULD, one line |
| 8 | Two runs overwrite files | CONFIRMED | silent | high for sweeps | nothing | SHOULD |
| 9 | `agents.w += 1` makes a shadow attribute | CONFIRMED | silent | medium-high for Mesa users | nothing | SHOULD |
| 9 | `agents[mask]` raises | CONFIRMED; `agents.get(None, mask=...)` works | loud | medium | nothing | SHOULD, one default |
| 9 | `deepcopy(model)` shares the RNG | CONFIRMED: `copy.sets.model` is the original, `copy.random` itself is separate | silent | low | nothing | LATER |
| 10 | `publish.yml` can't publish | CONFIRMED from source and a local git test, no real run | loud | certain | nothing | BLOCKER for publishing |
| 11 | Maintainers agreed: 0.2.0 as is, performance in 0.3.0 | CONFIRMED for Ewout and Adam; Ben had suggested the opposite | - | - | - | - |

## Notes per claim

**1.** `select(w > 2)` on `[1,2,3,4]`:

```text
sort descending            active = [1, 2]              want [3, 4]
active w -= 1, active h += 1   w = [1,2,2,3]  h = [1,1,1,1]   want h = [0,0,1,1]
```

The README is safe only because it writes to `"active"` once per `select`. I found no doc, test or comment that describes a reset. It came with #110 (e757571), which made ids automatic; its description and comments don't mention a reset. A selection made with an expression survives `sort`.

**2.** With `w > 2`: birth gives `[1,2,2,3]` (two children lost), death gives `[1,2,3,1]` (agent 3 is back). On main, adding before setting raises; #212 makes that silent.

**3.** Not by design. Commit 4618179 (August 2024) is titled "AgentContainer.discard and AgentContainer.remove also remove the agent from the space". The registry's `remove` still accepted ids and called `space.remove_agents` until #172 (3037456).

Shipped Sugarscape example, 40x40 grid, 60 steps, 20 seeds, same seeds with cells freed (`sugar.py`):

| | 400 agents: shipped / freed | 800 agents: shipped / freed |
|---|---|---|
| Dead agents on the grid | 148 / 0 | 519 / 0 |
| Alive | 251.9 / 257.0 (-2.0%) | 281.1 / 368.9 (-23.8%) |
| Total sugar | 15,992 / 16,577 (-3.5%) | 13,839 / 19,243 (-28.1%) |
| Mean sugar | 63.5 / 64.5 (-1.6%) | 49.3 / 52.2 (-5.6%) |
| Gini | 0.315 / 0.312 (no clear difference) | 0.294 / 0.311 (-5.4%) |

400 is the example's default. Total sugar is lower as shipped for all 20 seeds in both cases. The Mesa version of the example does free the cell (`backend_mesa/model.py:161`), so the two benchmark backends run different models.

**5.** Identical across three processes with seed 42: ids, `shuffle`, `place_to_empty`, and the README model once its `sample` is seeded. Different: `select(n=10)` and the README model as written. The shipped Boltzmann example passes a seed, and Sugarscape gave the same result in three processes.

**6.** `sets.do("add", ...)` followed by placement works, so the workaround is to split birth and placement.

**7.**
- Torus, three agents in a row, neighbours per agent from `get_neighborhood`: 0, 2, 1, want 1, 2, 1. A full 5x5 torus returns 25 rows, want 200.
- Rays: the code multiplies the offsets by the radius and says so in a comment. For hexagons the same function adds in-between cells, and the test counts full rings of 6, 12 and 18. The advanced tutorial describes sight "along the four cardinal directions" and relies on it. The docstring only says "The radius(es) of the neighborhood". The 2024 pull requests (#32, #44) don't discuss it.
- Capacity 1 with three agents in one cell: accepted, and that cell is neither full nor available afterwards.
- The user guide's `GridWorld` fails even earlier: `AgentSet(100, self)` raises because `AgentSet` is abstract. With a working set it hits the capacity `TypeError`; with `capacity=1` it runs.

**8, extra.** The docs promise agent reporters that "operate on an AgentSet". `lambda s: s["wealth"]` and `lambda s: s.df["wealth"]` both raise `KeyError`: the collector tries the registry first and only falls back on `TypeError`. SHOULD.

**Getting-started snippet.** With `eager=True` added, its `MoneyAgents` creates money on the merged tree: total 100, 141, 171, 186, 209, 234. It raises on main. The snippet never calls `select`. SHOULD, docs only.

**10.**
- Hatch (current source, `env/plugin/interface.py`) raises `TypeError: Dependency #1 of field tool.hatch.envs.test.dependencies must be a string` for `{ include-group = "test" }`. That settles what the packaging report marked as inferred, except for an actual run.
- Behind it are two more failures: no `typer` in the `test` group (INFERRED from the imports in `tests/test_benchmarks_cli.py`) and no PostgreSQL (`test_postgress` fails without a server).
- Tag deletion, run on a scratch remote with the workflow's own commands: `[deleted] v0.2.0`, then `src refspec v0.2.0 matches more than one`, exit 1.
- GitHub lists 0 runs of this workflow today, so there is no past log to check. PyPI has only 0.1.0a0.

**11.** From #186:

> EwoutH, 2 January 2026: "I think I'm leaning towards releasing 0.2.0 as-is, and then working on performance for 0.3.0."

> adamamer20, 12 January 2026: "Releasing mesa-frames 0.2.0 sounds good to me. [...] let's ship now and target the performance improvements for 0.3.0 with enough time to do them properly."

Ben-geo had written on 23 December: "I'd suggest we first merge that branch, then do a 0.2.0 release along with it." He didn't reply later. The agreement predates #204, #207, #209 and this review, so it settles the performance order, not whether the defects may ship.

## The two patches

Both apply cleanly on the merged tree. Suite: 148 passed, 1 skipped with type checking on. With it off, the same 3 tests fail as without the patch.

| | `fix_sketch.diff` (+41/-77) | `proto-ids-and-mask.diff` (+17/-2) |
|---|---|---|
| Selection after `sort`, `shuffle`, `set` | fixed | fixed |
| Placing newborns | fixed | fixed |
| Masked `do`, births and deaths | fixed | births still lost silently; deaths now raise |
| Dead agents on the grid | fixed; Sugarscape has 0 left | no |
| Null masks, `select(n=)` seed, `a["s"] = "S"` | fixed | no |

New problems:

- **Sketch, silent.** With a selection, `do("bump", mask=ids)` updates the wrong agent when the ids are in another order than the table: `[11,2,3,4]`, want `[1,2,3,14]`. Before it raised. The 400 random runs in the core review missed it. This line in `do` fixes it (tried): `obj._mask = masked_ids.is_in(self._df["unique_id"].filter(self._mask).implode())`.
- **Sketch, silent.** Removing agents from a copy frees them on the live grid: `sets.do("die", inplace=False)` leaves 4 live agents and 3 on the grid; `a.copy(deep=True).remove(...)` does the same.
- **Sketch, loud.** `select(pl.col("w") > 0)` on an empty set raises `ColumnNotFoundError`. It worked before.
- **Both, loud.** `self.remove(ids)` followed by `space.remove_agents(ids)`, today's natural workaround for claim 3, now raises "Some agents are not in the model". With the prototype this matters more, because it doesn't free cells itself.
- **Prototype, loud.** `do(mask=...)` with a method that sorts or shuffles now raises `ShapeError`. It worked before.

Speed is not a concern: with 1M agents reading `sets.ids` takes 8 µs, `move_agents` is unchanged (about 0.6 s) and a masked `set` drops from 91 to 24 ms.

**Use the sketch as the base.** Still missing: the four problems above, the `df` setter, duplicate ids, multi-column values, the `active` key, placing newborns inside a masked `do`, shared attributes in a masked `do`, and all tests. Dropping `mask` from `do` and `inplace=False` would remove most of that list; that is a decision for the maintainers.

## Where the reviewers contradict each other

- **Dead agents on the grid**: core and space say blocker; triage says "may be by design". The 2024 commit shows it isn't.
- **Rays**: mesa4-alignment says blocker, space-review says should. I side with space-review.
- **Newborns**: space says blocker, core and triage say should. It is loud and has a workaround, so should.
- **User guide `GridWorld`**: space-review blames only the capacity bug; the abstract `AgentSet` fails first.
- **Publish test step**: packaging names Hatch and PostgreSQL, triage names typer. All three apply, Hatch first.
- **Core-review's "0 of 400 failures" for the sketch** does not mean the sketch is correct, see above.

## Not checked

- `publish.yml` in a real run, and GitHub's handling of draft releases.
- PostgreSQL and S3 storage.
- Whether the advanced tutorial's published numbers change; its removal code is the same as in the example.
- Whether #210 to #212 pass real CI together.
