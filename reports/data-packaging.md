# Data collector, packaging, CI and release (`data-packaging`)

Reviewed at `main` 8abb26f on 2026-12-28. "Merged tree" means main plus PRs #210, #211 and #212, which merge without conflicts. Reproducers and their output are in `scripts/data-packaging/`.

## Conclusion

Creating a `v0.2.0` release today would not publish anything: the test step in `publish.yml` fails before the upload. If that were fixed, the same workflow would delete the `v0.2.0` tag after uploading. Replace it with a tag-triggered workflow like Mesa's.

`main` is red for one reason, Polars 2 (#207), plus macOS runners that GitHub doesn't deliver. With #210, #211 and #212 merged, the test suite passes locally on Polars 1.36.1 (146 passed, 1 skipped).

The data collector works for one agent set of fixed columns in memory. Beyond that it loses data without an error in several ordinary situations. My advice is to ship memory, CSV and Parquet with synchronous writes, drop S3 and PostgreSQL, and change the agent data to one row per agent with `unique_id` before calling the format stable.

## BLOCKER

### B1. `flush()` can lose data without any error. VERIFIED

`abstract/datacollector.py:229-234` clears the frames, submits the write to a thread pool and drops the returned future. Any exception in the write disappears, and the data is already gone.

Output of `dc_repro.py`:

```text
--- memory_flush                      (default storage="memory")
rows before flush 1
rows after flush  0

--- missing_dir                       (storage="csv", folder does not exist)
dir exists False | rows left in memory 0 | no exception raised
```

- Default settings: `flush()` with memory storage has no writer, so it raises a hidden `KeyError` and empties the collector.
- A missing folder is the most likely mistake. The user guide example (`docs/general/user-guide/1_classes.md`, `storage_uri="./data"`) never creates the folder, so following it stores nothing.
- PostgreSQL: the table in tutorial 4 has no `batch` column, but the insert writes one (`concrete/datacollector.py:411-420`), and validation doesn't require it (`:614`). With SQLite standing in for PostgreSQL (`backends_repro.py`): `rows stored (0,)`, hidden error `table model_data has no column named batch`.

A normal interpreter exit does wait for submitted writes (20 of 20 files written). A killed process loses them, and `os.listdir()` right after `flush()` as in tutorial 4 showed 0 of 20 files.

Fix: write synchronously, create the folder, clear the frames only after the write succeeded, and make `flush()` on memory storage raise or do nothing. Threads buy little: 1M rows by 4 columns took 0.019 s to Parquet and 0.079 s to CSV on this laptop (`write_cost.py`, median of 5). Removing them also removes up to 4 idle threads per collector (81 threads alive with 20 collectors) and the lock that makes `copy.deepcopy(model)` fail with `cannot pickle '_thread.lock' object`.

### B2. The publish workflow can't publish 0.2.0, and would damage the release if it could

`publish.yml`, in the order the steps run:

1. The trigger is `release: types: [created]`. Pushing a tag does nothing. GitHub [doesn't fire `created` for draft releases](https://docs.github.com/en/actions/reference/workflows-and-actions/events-that-trigger-workflows), so drafting and then publishing probably does nothing either. INFERRED from the docs.
2. "Run tests" comes before the upload and should fail in two ways. `pyproject.toml` gives Hatch `dependencies = [{ include-group = "test" }]`, and Hatch's source raises a `TypeError` for an entry that isn't a string (INFERRED, Hatch isn't installed here). The job has no PostgreSQL and doesn't set `SKIP_PG_TESTS`; without a server the suite gives `1 failed, 144 passed` (VERIFIED locally).
4. "Verify PyPI Release" installs into the runner's system Python without `setup-python`, right after the upload. That is likely to fail and would skip everything after it. INFERRED.
5. "Create version branch" makes a branch with the same name as the tag. The alpha escaped this because the tag was `v0.1.0-alpha` and the branch `v0.1.0a0`. For 0.2.0 both are `v0.2.0`. VERIFIED with the workflow's git commands on a scratch remote:

```text
tags before: a824f51... refs/tags/v0.2.0
+ push --delete
 - [deleted]         v0.2.0
tags after: []
+ push -u
error: src refspec v0.2.0 matches more than one
```

So the tag disappears, the job fails, and the version on `main` is never bumped. The tag also holds the old `__version__`, because the version is changed only inside the job. The workflow depends on `VERSION_PUSH_TOKEN`, last updated in August 2024.

Fix: replace the file, see the runbook.

### B3. The package can't be imported after a plain install (#209), and Polars 2 breaks basic use (#207). VERIFIED

`mesa_frames/types_.py:12` imports beartype, which isn't a dependency, and `:53` uses `pd.DataFrame` even when pandas is missing:

```text
3.13.7 without ['beartype'] -> ModuleNotFoundError No module named 'beartype'
3.13.7 without ['pandas']   -> NameError name 'pd' is not defined
3.13.7 without ['pyarrow']  OK
3.15.3 without []           -> ModuleNotFoundError No module named 'beartype'
```

A fresh install of main resolves to Polars 2.2.0 on Python 3.11 to 3.15. #210 and #211 fix these. #212 fixes a third one I ran into: removing an agent right after adding agents raises `ShapeError: filter's length: 0 differs from that of the series: 3`, on Polars 1.36.1 too.

CI missed the import bug because every job installs the dev group. Add one job that installs only the wheel and runs the README example.

### B4. The licence metadata is wrong. VERIFIED

`LICENSE` and the README say Apache 2.0 (since #99). `pyproject.toml` says MIT in `license` and in the classifier, as does the docstring in `mesa_frames/__init__.py`. The wheel I built says `License: MIT`. A PyPI upload can't be corrected afterwards, only yanked. Set `license = "Apache-2.0"`, add `license-files = ["LICENSE"]`, drop the licence classifier and fix the docstring.

## SHOULD

### S1. Agent data has no `unique_id` and only fits sets of equal size (#177, #195). VERIFIED

`concrete/datacollector.py:205-290` puts every set side by side in one wide frame, one column per reporter per set.

```text
two sets, 3 and 2 agents: ShapeError: height of column 'w_B' (2) does not match height of column 'w_A' (3)
column only in one set:   ColumnNotFoundError: "age" not found
```

With sets of equal size it runs, but one row then mixes unrelated agents. Nothing says which agent a value belongs to, so agents can't be followed once some are added, removed or shuffled.

PR #195 adds a `unique_id_<Set>` column per set. It keeps the wide layout, so different sizes still fail. Its tests write their own small integer IDs, while real ones are `UInt64` and often exceed PostgreSQL's `BIGINT`. I would not merge it.

Proposal: one row per agent, with `step`, `seed`, `agent_set`, `unique_id` and the reporter columns. This changes the output format, so it belongs in 0.2.0. If it doesn't make it, mark `DataCollector` as experimental in the docs and release notes.

### S2. `data` fails after a run when a column changes type. VERIFIED

`concrete/datacollector.py:309-310` uses a strict `pl.concat`. The error comes only when the data is read, after the whole run:

```text
reporter returns 0, later 0.5:   SchemaError: type Float64 is incompatible with expected type Int64
reporter returns None, then 1.0: SchemaError: type Float64 is incompatible with expected type Null
agent set added during the run:  ShapeError: unable to append to a DataFrame of width 4 with a DataFrame of width 5
```

`how="diagonal_relaxed"` in both calls fixes all three (tried on the merged tree, 8 collector tests pass).

### S3. Runs overwrite each other, and `reset_memory=False` duplicates. VERIFIED

- Files are named `{kind}_step{n}_batch{k}`. Two runs with seeds 1 and 2 into one folder leave one file, from seed 2. Fail when files exist, as Mesa 4's file recorders do by default (`if_exists="fail"`).
- With `reset_memory=False` every flush rewrites the full history: 1, 2, 3, 4 frames over four flushes. In a database that gives 10 rows for 4 collected ones.

### S4. Drop S3 and PostgreSQL

- `boto3` and `psycopg2-binary` are required for everyone. Importing `boto3` was 456 ms of a 2.8 s import (one measurement, with `-X importtime`; pandas was 898 ms and beartype 549 ms).
- PostgreSQL: users have to create the tables themselves. Schema, table and column names go into the SQL unquoted (`:418`, `:575`, `:646`), so a reporter name with a space fails. The risk of injection is low, because the caller controls those names. The URI parser passes `p%40ss` on without decoding it and drops options such as `?sslmode=require`. A failed write leaves the connection open.
- S3: a bucket without a prefix gives keys that start with `/`. `NamedTemporaryFile` worked on Windows in my test with a fake client. There are no S3 tests.
- Users can write `dc.data["agent"].write_parquet("s3://...")` or `write_database(...)` with Polars itself.

If you keep them, make them extras (`mesa-frames[s3]`, `[postgres]`), import them when used and label them experimental.

`pyarrow` isn't needed either: it is only used for a type alias, and the suite passes with it blocked (146 passed). That leaves NumPy and Polars as dependencies, plus `typing-extensions` as long as Python 3.11 is supported.

### S5. Collector docs that are wrong. VERIFIED unless noted

- Tutorial 4 sets `m.dc.trigger = ...`. The attribute is `_trigger`, so this does nothing.
- `docs/api/reference/datacollector.rst` calls `DataCollector` without `model`, a `TypeError`, and mentions `collector.collect(model)`, which takes no argument (the latter from reading).
- `conditional_collect()` without a trigger never collects, silently. Raise an error or always collect.
- `storage="sqlite"` is accepted, and would only fail inside a hidden flush.
- A `TypeError` inside a registry-level reporter is caught, and the reporter is called again per set (`:268`), which hides the real error: a reporter with a `TypeError` in it reported `ColumnNotFoundError: unable to find column "A"` instead (`typeerror.py`).

### S7. CI

- **Why main is red**: every Ubuntu and Windows job stops on the same error, `ShapeError: can't broadcast Series 'wealth' of length 4 to length 0`, from Polars 2.2.0. Fixed by #211, whose CI run passed on all six jobs, macOS included.
- **macOS**: the job was cancelled after 15 minutes with "The job was not acquired by Runner of type hosted" and a note about capacity. Mesa now runs macOS only weekly and by hand; do the same.
- **Auto-merge `startup_failure`**: GitHub [blocks `pull_request_target` by default in public repositories since 2 December 2026](https://blog.github.com/changelog/2026-11-02-pull_request_target-blocked-by-default-december-2/). The first failed runs date from 7 December, the last good ones from November. Delete the workflow. It also put a red mark on every PR, and it merged pre-commit updates unreviewed.
- **Matrix**: 3.11, 3.12 and 3.13 are tested; 3.14 and 3.15 aren't. Test 3.12 to 3.15, a `--pre` job, and one job with the lowest allowed dependencies (`uv pip install --resolution lowest-direct`). Nothing tests the claimed `polars>=1.30` or `numpy>=2.0.2`.
- **Speed**: fine. Jobs take one to two minutes. The slowest test is the Parquet flush at 2 s, because it waits for four files where two are written.
- **Codecov**: uploads from every Ubuntu job with `fail_ci_if_error: true`, so a Codecov outage turns CI red. One upload is enough.
- **`sync_coderabbit.yml`** runs daily to copy one settings file. Remove it.
- **Docs deploy** only runs when `docs/**` or `mkdocs.yml` changes, so the API reference goes stale after code changes. The site was last deployed on 3 August 2026.
- **pre-commit** is fine.

### S8. Python and dependency versions

| | mesa-frames | Mesa 4 main | SPEC 0, 2026 Q4 |
| --- | --- | --- | --- |
| Python | >=3.11 | >=3.12 | [drops 3.12](https://scientific-python.org/specs/spec-0000/) |
| NumPy | >=2.0.2 | no bound | drops 2.2 |

Use `requires-python = ">=3.12"`, like Mesa 4. NumPy 2.6 already needs 3.12. Add classifiers for 3.12 to 3.15; the README's Python badge has nothing to show without them. Set the lower bound for Polars to a version CI tests. Dependencies have wheels for 3.11 to 3.15 (checked with `uv pip compile --only-binary :all:`); free-threaded 3.14 has no Polars wheels.

### S9. Other package metadata

- README images and the tutorial link are relative (`docs/general/plots/...`, `/mesa-frames/tutorials/...`) and will be broken on PyPI. Use absolute URLs.
- The wheel has no `py.typed`, so type checkers ignore the annotations.
- The contents are otherwise good: the wheel is 67 kB with only `mesa_frames` and the licence. The sdist is 575 kB, mostly `uv.lock`, tests and docs.
- The `gis` keyword promises something that isn't there. There are no links to the issue tracker or changelog.

## What `pip install mesa-frames` gives today. VERIFIED

`0.1.0a0`, because pip falls back to a pre-release when there is nothing else. Its metadata asks for `numpy~=1.26`. On 3.11 and 3.12 that resolves with wheels. On 3.13, 3.14 and 3.15 NumPy 1.26 has no wheels, so pip tries to build it from source.

Once installed, the README's first line fails, since the alpha has the old names:

```text
ImportError cannot import name 'AgentSet' from 'mesa_frames'
```

That is a good argument for releasing soon. PyPI counted 69 downloads last month ([pypistats](https://pypistats.org/packages/mesa-frames)).

## LATER

- **Align with Mesa 4's recorders.** Mesa keeps `DataCollector` and adds experimental recorders for memory, JSON, Parquet and SQLite. They store one Arrow batch per snapshot with `time` first, record on a schedule just before time advances, and refuse to overwrite. They are still experimental, so don't copy the API yet. The row-per-agent layout in S1 keeps the door open.
- **Memory** grows with every collected step until a flush. That is expected; document it. For 1M agents one step took 7.6 MB for an `Int64` reporter plus 7.6 MB for `step` and `batch`.
- **TestPyPI**: there is no project there. A dry run is optional, since a build and wheel test in every PR covers most of it.

## DROP

PR #195, `sync_coderabbit.yml`, `automerge-precommit-autoupdate.yml`, `docs-preview-dispatch.yml`, the old branch `v0.1.0a0`, and the three `[tool.hatch.envs.*]` tables (the project uses uv).

## Release runbook

### Once, before the first release

2. PyPI, project settings, Publishing: add a GitHub publisher with owner `mesa`, repository `mesa-frames`, workflow `release.yml`, environment `release`. Remove the old one.
3. GitHub, environment `release`: add a required reviewer and restrict it to tags `v*`.
4. Replace `publish.yml` with `release.yml` (not tested; pin the actions by commit):

```yaml
name: Release
on:
  push:
    tags: ["v*"]
  pull_request:

permissions:
  contents: read

jobs:
  build:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
        with:
          persist-credentials: false
      - uses: astral-sh/setup-uv@v7
      - run: uv build
      - name: Test the wheel without dev dependencies
        run: uv run --isolated --no-project --with dist/*.whl python -c "import mesa_frames; print(mesa_frames.__version__)"
      - uses: actions/upload-artifact@v7
        with:
          name: dist
          path: dist/

  publish:
    if: github.event_name == 'push'
    needs: build
    runs-on: ubuntu-latest
    environment: release
    permissions:
      id-token: write
    steps:
      - uses: actions/download-artifact@v8
        with:
          name: dist
          path: dist/
      - uses: pypa/gh-action-pypi-publish@release/v1
```

5. Delete the secret `VERSION_PUSH_TOKEN`. Nothing needs it anymore.

### Every release

1. Check that CI on `main` is green, including the weekly run with macOS and `--pre`.
2. Release PR: set `__version__ = "0.2.0"` in `mesa_frames/__init__.py`, put the release notes at the top of `CHANGELOG.md` with the date, and run `uv lock`. Merge when green.
3. Tag the merge commit and push only the tag:

```bash
git switch main && git pull --ff-only
git tag -s v0.2.0 -m "mesa-frames 0.2.0"
git push origin v0.2.0
```

4. Approve the `release` environment in the Actions run and wait for the upload.
5. In a clean environment: `pip install mesa-frames==0.2.0`, then run the README example.
6. Create the GitHub release from the existing tag, with the text from the changelog.
7. Check that the docs site was deployed from this commit.
8. PR: set `__version__ = "0.3.0.dev0"`.
9. If it went wrong: yank the release on PyPI and publish 0.2.1. A version number can't be reused.

## Not checked

- A real PostgreSQL server or S3 bucket. I used SQLite and a fake client.
- The lower dependency bounds, and Python 3.11, 3.12 and 3.14: there is no environment for them here. On Python 3.15 with Polars 2.2 I ran only collector scenarios, with fake `boto3` and `psycopg2`, not the test suite.
- The full docs build.
