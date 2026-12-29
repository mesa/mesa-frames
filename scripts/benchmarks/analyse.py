"""Summarise raw results: python analyse.py RAW.csv... Writes summary.csv and prints Markdown tables."""
import math, statistics as st, sys
import polars as pl

raw = pl.concat([pl.read_csv(f, schema_overrides={"python": pl.String}) for f in sys.argv[1:]])
g = (
    raw.group_by("python", "model", "source", "impl", "activation", "n", "steps")
    .agg(
        pl.len().alias("runs"),
        pl.col("step_ms_median").median().alias("step_ms"),
        pl.col("step_ms_median").min().alias("step_min"),
        pl.col("step_ms_median").max().alias("step_max"),
        pl.col("create_ms").median(),
        pl.col("mem_model_mb").median(),
        pl.col("mem_peak_mb").median(),
        pl.col("warmup_s").median(),
        pl.col("import_s").median(),
        pl.col("other_cores").max().alias("other_cores_max"),
    )
    .sort("python", "model", "source", "impl", "n")
)
g.with_columns(pl.selectors.float().round_sig_figs(4)).write_csv("summary.csv", line_terminator="\n")


def f(x):
    if x is None:
        return "-"
    return f"{x:,.0f}" if x >= 100 else f"{x:.3g}"


def crossover(a, b):
    """Size where b becomes faster than a, interpolated on log-log axes; '' if never, or the last crossing."""
    ns = sorted(set(a) & set(b))
    r = [math.log(b[n] / a[n]) for n in ns]
    for i in range(len(ns) - 1, 0, -1):
        if r[i] < 0 <= r[i - 1]:
            x = math.log(ns[i - 1]) + (math.log(ns[i]) - math.log(ns[i - 1])) * r[i - 1] / (r[i - 1] - r[i])
            return f"{math.exp(x):,.0f}"
    return f"always (from {ns[0]:,})" if r and max(r) < 0 else f"never (up to {ns[-1]:,})"


for (py, model), d in g.group_by("python", "model", maintain_order=True):
    ns = sorted(d["n"].unique())
    print(f"\n### {model}, Python {py}\n")
    for col, title in (("step_ms", "ms per step, median (min-max)"), ("create_ms", "creation, ms"), ("mem_model_mb", "memory after creation, MB"), ("mem_peak_mb", "peak memory, MB")):
        print(f"{title}\n\n| | " + " | ".join(f"{n:,}" for n in ns) + " |\n|---|" + "---|" * len(ns))
        for (s, i), e in d.group_by("source", "impl", maintain_order=True):
            v = {r["n"]: r for r in e.iter_rows(named=True)}
            cell = lambda n: "-" if n not in v else f(v[n][col]) + (f" ({f(v[n]['step_min'])}-{f(v[n]['step_max'])})" if col == "step_ms" else "")
            print(f"| {s} {i} | " + " | ".join(cell(n) for n in ns) + " |")
        print()
    curves = {(s, i): dict(zip(e["n"], e["step_ms"])) for (s, i), e in d.group_by("source", "impl")}
    for base in ("mesa355", "mesa4"):
        if (base, "mesa") not in curves:
            continue
        a = curves[base, "mesa"]
        for k, b in sorted(curves.items()):
            if k[1] != "mesa":
                print(f"  {' '.join(k):28} faster than {base} objects from {crossover(a, b):22} speed-up " + ", ".join(f"{n:,}: {a[n] / b[n]:.3g}" for n in ns if n in a and n in b))
noise = raw.filter(pl.col("other_cores") > 1.5)
print(f"\n{len(raw)} runs, {len(noise)} with more than 1.5 cores of other work; calibration loop {raw['calib_ms'].min():.1f}-{raw['calib_ms'].max():.1f} ms, median {raw['calib_ms'].median():.1f}")
