CASES = [
    ("wealth", "none", "numpy"), ("wealth", "none", "polars"),
    ("wealth", "mesa355", "mesa"), ("wealth", "mesa4", "mesa"), ("wealth", "mesa4", "col_agents"), ("wealth", "mesa4", "col_table"),
    ("wealth", "main", "mf_readme"), ("wealth", "main", "mf_example"), ("wealth", "main", "mf_fast"),
    ("ageing", "none", "numpy"), ("ageing", "none", "polars"),
    ("ageing", "mesa355", "mesa"), ("ageing", "mesa4", "mesa"), ("ageing", "mesa4", "col_table"),
    ("ageing", "main", "mf_docs"), ("ageing", "main", "mf_fast"),
    ("sugarscape", "none", "numba"),
    ("sugarscape", "mesa355", "mesa"), ("sugarscape", "mesa4", "mesa"), ("sugarscape", "mesa4", "col_table"),
    ("sugarscape", "main", "mf_docs"), ("sugarscape", "main", "mf_docs_as_shipped"), ("sugarscape", "main", "mf_docs_numba"),
    ("sugarscape", "main", "mf_fast"), ("sugarscape", "branch", "mf_branch"),
    ("epidemic", "none", "numpy"), ("epidemic", "none", "polars"),
    ("epidemic", "mesa355", "mesa"), ("epidemic", "mesa4", "mesa"), ("epidemic", "mesa4", "col_table"),
    ("epidemic", "main", "mf_docs"), ("epidemic", "main", "mf_fast"),
]

STEPS = {100: 20, 1_000: 20, 3_000: 20, 10_000: 20, 30_000: 10, 100_000: 10, 300_000: 5, 1_000_000: 5, 10_000_000: 3}
TABLES = {"numpy", "polars", "mf_readme", "mf_example", "mf_docs", "mf_fast"}


def sizes(model, name):
    ns = [100, 1_000, 3_000, 10_000, 100_000, 1_000_000]
    if model != "sugarscape" and name in TABLES:
        ns.append(10_000_000)
    return ns


PATHS = ["self[col] += 1", "self['active', col] += 1", "self[ids, col] += 1", "self.df = with_columns", "grid.move_agents",
         "grid.move_to_empty", "grid.get_neighborhood", "grid.sample_cells", "grid.cells", "AgentSet.add 3%", "AgentSet.remove 3%"]
PROTO = [("wealth", "mf_readme"), ("ageing", "mf_docs"), ("sugarscape", "mf_docs"), ("sugarscape", "mf_docs_numba"), ("sugarscape", "mf_fast")]
NEW = [(m, {"main": "merged"}.get(s, s), i) for m, s, i in CASES if m != "sugarscape" and i != "col_agents"]

def steps(name, n):
    """Object models take long per step and vary little between steps, so fewer steps are enough at large sizes."""
    return min(STEPS[n], {100_000: 4, 1_000_000: 2}.get(n, 99)) if name in ("mesa", "col_agents") else STEPS[n]


RELEASE = [("wealth", "mf_draft"), ("wealth", "mf_example"), ("wealth", "mf_fast"), ("ageing", "mf_docs"), ("ageing", "mf_fast"), ("epidemic", "mf_docs"),
           ("epidemic", "mf_fast"), ("sugarscape", "mf_docs"), ("sugarscape", "mf_docs_numba"), ("sugarscape", "mf_fast")]
SETS = {
    # the patched tree (what a release would be) and the fast prototype, next to main
    "release": [(m, s, i, n, STEPS[n], "3.13") for m, i in RELEASE for s, ns in (("fixes", (1_000, 10_000, 100_000, 1_000_000)), ("proto", (100_000,))) for n in ns]
    + [("wealth", "main", "mf_draft", n, STEPS[n], "3.13") for n in (1_000, 10_000, 100_000, 1_000_000)],
    "million": [(m, s, i, 1_000_000, steps(i, 1_000_000), "3.13") for m, s, i in CASES if i != "mf_docs_as_shipped"],
    "paths": [("paths", s, i, n, 5, "3.13") for i in PATHS for s in ("main", "proto") for n in (1_000, 100_000, 1_000_000)],
    "proto": [(m, "proto", i, n, STEPS[n], "3.13") for m, i in PROTO for n in (1_000, 10_000, 100_000, 1_000_000)],
    "new": [(m, s, i, n, STEPS[n], "3.15") for m, s, i in NEW for n in (1_000, 100_000)],
    "probe": [(m, s, i, n, 3, "3.13") for m, s, i in CASES for n in (100_000,)],
    "small": [(m, s, i, n, steps(i, n), "3.13") for m, s, i in CASES for n in sizes(m, i) if n <= 100_000],
    "large": [(m, s, i, n, steps(i, n), "3.13") for m, s, i in CASES for n in sizes(m, i) if n > 100_000],
}
