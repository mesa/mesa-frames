import polars as pl, tempfile, time, os, numpy as np
d = tempfile.mkdtemp(); n = 1_000_000; r = np.random.default_rng(0)
df = pl.DataFrame({"unique_id": r.integers(0, 2**63, n, dtype=np.uint64), "w": r.random(n), "step": np.ones(n, np.int32), "seed": ["1"] * n})
for k in ("parquet", "csv"):
    t = []
    for i in range(5): a = time.perf_counter(); getattr(df, "write_" + k)(f"{d}/{i}.{k}"); t.append(time.perf_counter() - a)
    print(k, "1M rows x 4 cols, median s:", round(sorted(t)[2], 3), "MB", round(os.path.getsize(f"{d}/0.{k}") / 1e6, 1))
