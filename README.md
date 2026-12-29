# Release review for 0.2.0

What I found while checking what mesa-frames needs for a first stable 0.x release, in December 2026. The overview and the open decisions are in [#186](https://github.com/mesa/mesa-frames/issues/186). This branch only holds the background and isn't meant to be merged.

Reviewed: `main` at 8abb26f, Mesa `main` at 028b5fb8 (4.0.0a4.dev), and pull requests #206, #210, #211 and #212.

| File | About |
|---|---|
| [reports/verify.md](reports/verify.md) | Every claimed bug, tested again. **Where it differs from another report, this one counts** |
| [reports/core-review.md](reports/core-review.md) | `Model`, `AgentSet` and the registry, with a verdict per public name |
| [reports/space-review.md](reports/space-review.md) | `Grid`, and the branch `performance-improvement-sugarscape` |
| [reports/data-packaging.md](reports/data-packaging.md) | `DataCollector`, packaging, CI and publishing |
| [reports/docs-ux.md](reports/docs-ux.md) | Documentation, and writing three models as a new user |
| [reports/mesa4-alignment.md](reports/mesa4-alignment.md) | Comparison with Mesa 4 |
| [reports/ecosystem.md](reports/ecosystem.md) | Users, alternatives, and the case for and against continuing |
| [reports/benchmarks.md](reports/benchmarks.md) | Speed against Mesa 3.5 and Mesa 4 |
| [reports/triage.md](reports/triage.md) | All open issues and pull requests, with a proposal for each |
| [reports/patch-review.md](reports/patch-review.md) | Review of the draft fixes. All six findings have been corrected since |
| [drafts/release-notes-0.2.0.md](drafts/release-notes-0.2.0.md) | Draft release notes |
| `prototypes/` | A faster `AgentSet` and `Grid`, and two ways to work with Mesa 4's `Model`. Not tested enough to merge |
| `scripts/` | Reproducers and benchmarks, with their output |

The scripts were written for one laptop. `<review>` and `<home>` stand for local folders, and some scripts need stand-ins for `boto3` and `psycopg2` that aren't included. Timings in the reports other than `benchmarks.md` are rough. "Verified" in a report means that somebody ran it, "inferred" that it follows from reading.
