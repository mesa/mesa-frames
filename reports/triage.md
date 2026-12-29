# Triage of issues and pull requests

State of github.com/mesa/mesa-frames on 2026-12-28, `main` at 8abb26f: 41 open issues, 12 open PRs, 12 discussions. I read all open items with their threads (very long comments only in part), and the 2025 closed items that carry design decisions.

## Conclusion

- Land #211, #210, #206 and #212, in that order. They merge without conflicts in that order, each fixes a real defect at a sensible place, and together the full suite passes in the locked environment. In the newest one only 3 tests fail, which need beartype and that Python does not have it. I would not hold any of them for changes.
- They are not enough. No issue or PR covers these two defects. **The `active` selection goes wrong after `set`, `sort` or `shuffle`, without an error**: a blocker. **An agent born in a method cannot be placed on the grid in that same method**: loud and with a workaround, but the normal way to write a model with births. A prototype of 17 added and 2 removed lines fixes both, with the suite still green.
- One output format needs a decision before a stable release: agent data collection fails when two sets have different sizes, and #177/#195 would build on the same layout.
- Of the eight older PRs, #208 can be merged after a pre-commit cleanup, #195 should be replaced, and the other six closed.
- The 0.2 blockers are #207, #209, the mask bug that #212 fixes and the selection defect. #204 and the births defect come right after. Most of the other open issues are 2024 roadmap notes.

## The four candidate PRs

### Test results

Full suite with `SKIP_PG_TESTS=true`. "Locked" is Polars 1.36.1 with runtime type checking on. "Newest" is Polars 2.2.0 on Python 3.15.

| Tree | Locked | Newest |
|---|---|---|
| main | 144 passed | 8 failed, 96 errors, 39 passed |
| #206 | 146 passed | 8 failed, 96 errors, 41 passed |
| #210 | 145 passed | 8 failed, 96 errors, 40 passed |
| #211 | 145 passed | 3 failed, 141 passed |
| #212 | 144 passed | 8 failed, 95 errors, 40 passed |
| #211 + #210 + #206 + #212 | **148 passed** | 3 failed, 144 passed |

One test (PostgreSQL) is skipped everywhere.

How to read the newest column: that Python lacks beartype, boto3, psycopg2 and typer. I put small stand-in modules for the first three on `PYTHONPATH` (`scripts/triage/stub`) and left out `tests/test_benchmarks_cli.py`, which needs typer. The 3 remaining failures (`test_contains`, `test_keys`, `test__init__` of the data collector) assert beartype errors; the same 3 fail in the locked environment when type checking is off. So they come from the environment, not the PRs. #211's own CI, with real beartype and Polars 2.x, is green on all six jobs. The combination has not run in real CI.

Each PR's new tests were also run against main's code (locked environment): every PR has at least one test that fails there and passes with the fix.

### Diff sizes

All four also carry the same pre-commit.ci commit in two example files (+4/-4). It is identical, so it does not conflict.

| PR | Code | Comments and docs | Tests |
|---|---|---|---|
| #206 | +4/-2 | +2/-0 | +32/-0 |
| #210 | +10/-3 | +2/-0 | +23/-0 |
| #211 | +19/-8 | 0 | +34/-0 |
| #212 | +2/-6 | +5/-6 | +21/-15 |

### #211 Polars 2.x (N-koder), fixes #207. Land first. BLOCKER fix

VERIFIED. Both causes are right. Polars 2 no longer lets a column of length n enter a frame with no columns, and the hexagonal branch of `get_neighborhood` overwrote the caller's `radius_df`.

The second fix matters more than the PR says. On Polars 1.36.1 main does not fail but returns **wrong neighbourhoods**. For `radius=[1, 4]` on a hexagonal grid:

```
main  / 1.36.1: got 18 and 36 cells
main  / 2.2.0:  ShapeError
#211  / both:   got 6 and 60 cells   (same as asking radius=1 and radius=4 separately)
```

So a cap `polars<2` alone would not be a fix. No side effects found: setting a series, a scalar, a DataFrame or a dict on an empty set behaves the same with #211 on both Polars versions as main does on 1.36.1. Setting a scalar first and then a series still raises, as before.

To ask: nothing blocking. A few added blank lines could go.

### #210 Import without beartype or pandas (ridantG), fixes #209. BLOCKER fix

VERIFIED on the Python without beartype, with pandas blocked: main raises `ModuleNotFoundError: No module named 'beartype'`, #210 imports. The guard follows the pattern already used for pandas and pyarrow in `types_.py`. `Infinity` becomes a plain `float` without beartype, which only affects an annotation. The test runs in a subprocess and blocks the modules, so it works in CI where they are installed.

To ask: nothing.

### #206 Register an empty AgentSet (Jay-Naik2526), fixes #204. SHOULD, needs a follow-up

VERIFIED. It fixes the reported error, and `index` on an empty set works. It does not fix what the reporter wants, which is to declare a set and fill it later:

```
m.sets += S(m); m.sets[0].add({"w": [1, 2]})
len(m.sets.ids)                 -> 0
m.space.place_agents(ids, ...)  -> ValueError: Some agents are not present in the model
```

The ids are refreshed only by a later registry call such as `sets.do(...)`. This is the stale id cache described below. It also exists on main for sets that are not empty, so it is not this PR's fault. `contains()` on an empty set still raises `ColumnNotFoundError`; that is minor.

The alternative the author offers, giving an empty set a `unique_id` schema, is what the code did before #110. It is not a reason to hold the PR.

To ask: nothing blocking. Do the id cache in a separate PR.

### #212 Selection after the first add (CyberKun), "Fixes #19". BLOCKER fix with a modest title

VERIFIED. On main a set filled with one `add` is broken for everything that uses the mask, on both Polars versions:

```
a = S(model); a.add({"w": [1,2,3,4]})
a.add({"w": [5,6]})   -> ShapeError: filter's length: 0 differs from that of the series: 4
a.active_agents       -> ShapeError
a.remove(first_id)    -> ShapeError
```

So the documented `self += DataFrame` followed by any birth or death fails unless `select` or a column assignment came in between. This came in with #110 (June 2025): `add` skips the mask when the set was empty. The version just before #110 does two adds correctly. The PR replaces the lookup by id with one append, which is simpler and correct because `add` only appends.

Tests: `test__init__` catches the bug. `test_add_preserves_selection` passes on main's code too, so it is not a regression test for this bug. Two adds in a row on a new set, the most common case, is not tested.

"Fixes #19" is fair for `AgentSet` and the registry, which have no private calls left in their tests. 96 remain in `test_mixin.py` and belong to #122.

To ask (not blocking): one test with two adds on a new set, and a title that names the bug.

### Order and overlap

#211, #210, #206, #212. #211 first because it turns the test jobs green, so the others get a meaningful CI result after a rebase. #206, #211 and #212 all touch `concrete/agentset.py`, in different methods. After each of the first three merges the suite was green in the newest environment apart from the 3 beartype tests.

`pre-commit.ci` will stay red. On main it reports pydoclint DOC105 on many docstrings (40 on main and 37 after #212, by CyberKun's count) and pyupgrade edits in four docs files. That needs its own small PR, or the pydoclint hook should go.

## Findings that no issue or PR covers

### SHOULD: agents added after registration are unknown to the space until the next registry call

VERIFIED on main and on the four PRs combined. `AgentSetRegistry.ids` returns a cache that only registry operations rebuild: `sets.do`, `replace`, `remove` (`concrete/agentsetregistry.py:719`). `AgentSet.add` and `remove` do not touch it. The space checks against it (`abstract/space.py:987, 1613, 1795, 1875`).

```
m.sets += Sheep(m, 2); m.space = Grid(m, [5, 5]); m.space.place_agents(s, [[0,0],[1,1]])
s.add({"energy": [1]})
agents: 3 registry ids: 2
m.space.place_agents(s["unique_id"][-1:], [[2,2]])  -> ValueError: Some agents are not present in the model
```

Passing the whole set instead of ids fails the same way, and so does the natural form, a `step` method that adds an agent and places it:

```
birth + place inside one step          -> ValueError: Some agents are not present in the model
sets.do birth, then sets.do place      -> agents 3, ids 3, on grid 3
```

The second line is the workaround: split birth and placement over two `sets.do` calls. It is not documented, and the message points the wrong way. It is loud and avoidable, so I grade it SHOULD, but I would not release without the fix. Recomputing the ids in the property (one line) fixes it. The cost of that at large scale is not measured.

Related and VERIFIED: an agent removed from its set stays on the grid, and in `sets.ids` until the next registry call. This may be by design, but it is not documented as far as I saw. SHOULD, at least in the docs.

Reproducers: `scripts/triage/births.py` and `births2.py`.

### BLOCKER: the active selection goes wrong without an error

VERIFIED on main (Polars 1.36.1) and on the four PRs combined (both versions). The start is `w = [1,2,3,4]` and `select(a["w"] > 2)`:

```
sort descending, then active_agents              -> [2, 1]        expected [4, 3]
sort descending, then a["active","w"] = 0        -> [4, 3, 0, 0]  expected [0, 0, 2, 1]
a["active","w"] -= 1 twice                       -> [0, 1, 1, 2]  expected [1, 2, 1, 2]
```

There are two causes. `sort` and `shuffle` reorder the rows but not the boolean mask. `set` marks every agent active again (`concrete/agentset.py`, last lines of `set`). The second is a regression from #110; the commit before it gives `[1, 2, 1, 2]`. The first is older. Selecting with an expression (`pl.col("w") > 2`) is not affected by `sort`. I found no text or test that describes the reset as intended, but Adam should confirm.

A smaller one: `a.select()` followed by `add` raises `ShapeError`.

`scripts/triage/proto-ids-and-mask.diff` (+17/-2 in two files, on top of the four PRs) fixes the id cache and all of these. The suite gives 148 passed in the locked environment, and only the 3 beartype failures in the newest. It is a prototype without tests. Reproducer: `scripts/triage/mask.py`.

### SHOULD, and a decision: collecting agent data from sets of different sizes fails

VERIFIED on both versions, main and combined. The collector puts the sets side by side as columns of one frame:

```
agent_reporters={"w": "w"}, sets of 4 and 2 agents
-> ShapeError: height of column 'w_T' (2) does not match height of column 'w_S' (4)
```

The user guide's own example has a prey set and a predator set. It fails loudly, so I do not call it a blocker. The design agreed in discussion #151 (2025-05-28) was one row per agent with step, agent type name and unique id; the implementation went another way.

### LATER

- `Model.reset_randomizer(None)` is documented as "reset using the current seed" but draws a new one (VERIFIED).
- The release workflow runs the tests with only the `test` dependency group and no PostgreSQL. `tests/test_benchmarks_cli.py` imports typer, which is not in that group, so I expect a release to stop at the test step (INFERRED; a dry run would confirm it). This is a blocker for publishing.

## Older PRs

| PR | Size | Proposal | Reason |
|---|---|---|---|
| #107 JOSS statement of need (Adam, 2024) | paper +56/-100, against the `paper` branch | Close, keep #90 | The text says the package is built on Ibis, which was dropped in March 2025, and rht's point on Agents.jl is open. The paper needs a released version to describe first. |
| #118 `move_to_optimal` (suryanshgargbpgc) | +4497/-377, 48 files, most of it stale pandas code | Close, keep #108 | 176 commits behind and conflicting. The performance branch has `move_to_best`. The author worked through three review rounds and announced a break for exams; the design discussion stays useful and he should be credited if `move_to_best` lands. |
| #130 Benchmarks in CI (suryanshgargbpgc) | workflow 250, docs 77 | Close, keep #129 | Never got a reply. The examples it runs were rewritten in #188, which also added a benchmark CLI to build on. |
| #138 Numba docs (suryanshgargbpgc) | docs 335, example 302, tests 88, config +5/-1 | Close, keep #133 | Written against class names that no longer exist. The review request to fold it into one notebook was not followed up. |
| #139 Type alias docs (reyan-singh) | docs 102 | Close | Correct when written. We asked him to wait for #143, which then removed most of what it documents (pandas aliases). That is our delay, and the reply should say so. |
| #144 LazyFrame (Adam, draft) | +783/-482, 4 files | Close, keep #52 | Conflicting, no results posted, and the performance branch goes to NumPy/Numba instead. Adam's call. |
| #195 unique_id in the collector (AgrimGupta04) | code +24/-6, tests +72/-22 | Replace after the format decision | See below. |
| #208 pre-commit update | config +2/-2, examples +4/-4 | Merge after the pre-commit cleanup | Harmless. |

On #195, VERIFIED with #211 merged in: it adds a `unique_id_<set>` column per set. Its suite passes, but a reporter that returns one value for the whole registry, which works on main, now raises `ShapeError` (1 row against 4). Sets of different sizes still fail. It requires new columns in existing PostgreSQL tables, and mixes in unrelated PostgreSQL changes. The author did what Ben asked in #182 (a fresh PR), asked for help with CI the same day, and has waited since 1 February.

## Issues

User means it came from somebody outside the maintainers.

| Issue | Proposal | Reason |
|---|---|---|
| #209 import without beartype (user) | 0.2 blocker | Reproduced; #210 fixes it. |
| #207 Polars 2.x (user) | 0.2 blocker | Reproduced; #211 fixes it. |
| #204 empty set (user) | 0.2, with the id cache fix | Reproduced; #206 fixes the error, the cache fix makes it usable. |
| #186 0.2.0 tracking | 0.2 | Use it as the checklist. |
| #177 unique_id in collector | Needs maintainer decision | Still applies; workaround `agent_reporters={"id": "unique_id"}` works today. |
| #174 `is_in` deprecation | 0.2 nice to have | Still applies. #178 fixed it, then 47a5034 inside #172 removed the fix. Still only a warning on Polars 2.2.0. |
| #162 key selection by name | Close as done | `model.sets.w` returns a dict keyed by set name. |
| #159 seed accessor | Close as done | `Model.seed` is public now, and sets and spaces reach it through `.model`. #191 (closed by its author after two weeks without a reply) can be reopened if you want more. |
| #149 type-hint metaclass (volunteer waiting) | Close as won't do | Much machinery at import time; a test could do it. |
| #133 Numba docs (user) | Later | Partly covered in the advanced tutorial. |
| #129, #59 benchmarks in CI | Later; close #59 as duplicate | The CLI from #188 is the base. |
| #128 Sugarscape on Mesa 3 | Close as done, after deleting `ss_mesa` | `backend_mesa` replaced it. It imports `mesa.space`, so check it against Mesa 4. I did not run it. |
| #124 `agentsets_by_type` | Close as done | The property is gone. Two sets of one type get names `S` and `S_1`, and `sets[S]` returns a list. |
| #122 remove `DataFrameMixin` | Later | Internal; do it with or after the space rewrite. |
| #115 hatch to uv | Later | No user effect. |
| #108 optimal movement | Later (0.3) | On the performance branch. |
| #106 qualitative tests against Mesa | Later | Valuable for trust in results, and a good next step after 0.2. |
| #92, #7 examples | Merge into one, later | Same goal. |
| #90 JOSS paper | Later | After the release. |
| #89 Ibis or Narwhals | Close as won't do | Adam decided in March 2025 to stay on Polars. |
| #84 type alias docs | Close as won't do | Internal names; the API docs show the types. |
| #82 movement methods on AgentSet (volunteer waiting) | Later | New API; not before the spaces settle. |
| #62 tests for Model (volunteer waiting) | 0.2 nice to have | `test_model.py` has two tests. The scope proposed on 22 December is right and includes the `reset_randomizer` bug above. |
| #61 copy for Model | Close as won't do | No user request. |
| #57 polars-upgrade hook | Close as won't do | Tests against new Polars catch more. |
| #52 LazyFrames | Needs maintainer decision | Conflicts with the Numba direction. |
| #48 rolling activation | Close as won't do | An idea from 2024 without follow-up. |
| #47 network, #38 geo, #37 multi, #36 continuous space | Later; one roadmap issue (#6) | Network first: the docs already use a contagion example. #38 and #36 wait on GeoPolars. |
| #33 indexable properties | Close as done | `grid[[0, 1]]` and `sets["name"]` work; check with Adam. |
| #20 hypothesis and deal | Close as won't do | No activity since 2024. |
| #19 tests on public API | Close with #212 | Rest belongs to #122. |
| #10 GPU | Later | Not to be promised in 0.2 docs. |
| #9 event scheduler | Later | Discussion #193 is the newer version. |
| #6 spaces roadmap | Later | Keep as the roadmap. |
| #3 visualisation | Needs maintainer decision | Say in the docs that there is none. |
| #2 decorator for Mesa models | Close as won't do | Empty since January 2024. |

### What users tripped over

Six reports came from outside: #204, #207 and #209, and discussion #169 (the Boltzmann example failed on Mesa 3, fixed the next day in #170), #180 (does it work with Multilevel Mesa, unanswered by us) and #140 (parameter sweeps). They concern installing, starting and the examples, not missing spaces or speed. Nobody outside has reported the births, selection or two-set collection defects, which suggests few people run full models on main. The PyPI version is still 0.1.0a0 from August 2024.

## Decisions already made in 2025

- Polars only; pandas removed (#119, #125).
- `unique_id` is generated, never supplied (#105, #110). The reset selection and the empty-set bugs all come from that PR.
- Names: `Model`, `AgentSet`, `AgentSetRegistry`, `model.sets` (#171, #175); sets are found by name, index or type (#146, #172).
- Runtime type checking is optional through an environment variable (#143).
- Data collector: the design is in discussion #151; the layout differs from it.
- Performance work moved to 0.3.0 (Adam, #186, 2026-01-12).

## Not checked

- PostgreSQL and S3 paths, and any test with real beartype on Polars 2.x (relied on #211's CI).
- Real CI for the four PRs combined.
- `pre-commit` itself; read from the pre-commit.ci log only.
- The example models and tutorials end to end, and Mesa 4.
- Speed of the prototype fix on large models.
- The performance branch beyond noting that it keeps both the id cache and the mask logic.
