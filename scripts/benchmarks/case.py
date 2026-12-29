"""One measurement in a fresh process: python case.py MODEL IMPL N STEPS SEED. Prints one JSON line."""
import gc, importlib, json, os, sys, time

model, name, n, steps, seed = sys.argv[1], sys.argv[2], *map(int, sys.argv[3:6])
t0 = time.perf_counter()
import psutil

importlib.import_module(model)
from common import IMPLS

IMPL = IMPLS[name]
import_s = time.perf_counter() - t0

# warm-up on a small model: lazy imports, thread pools, Numba compilation
t = time.perf_counter()
m = IMPL(200, 99)
m.advance()
warmup_s = time.perf_counter() - t
for _ in range(2):
    m.advance()
del m
gc.collect()

me = psutil.Process()
base = me.memory_info()
own = lambda: sum(me.cpu_times()[:2])

t = time.perf_counter()
m = IMPL(n, seed)
create_s = time.perf_counter() - t
after = me.memory_info()
times = []
for _ in range(steps):
    t = time.perf_counter()
    m.advance()
    times.append(time.perf_counter() - t)
mem = me.memory_info()
stats = m.stats()
print(json.dumps(dict(
    model=model, impl=name, activation=IMPL.activation, n=n, seed=seed, import_s=import_s, warmup_s=warmup_s,
    create_s=create_s, step_ms=[1000 * x for x in times],
    mem_model_mb=(after.rss - base.rss) / 2**20, mem_peak_mb=(mem.peak_wset - base.rss) / 2**20,
    process_cpu_s=own(), stats=stats,
)))
