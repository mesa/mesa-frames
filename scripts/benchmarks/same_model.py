"""Do the versions of a model have the same outcome? Many seeds per version, compared with the reference version.

python same_model.py            runs everything and writes same_model.csv
Worker: python same_model.py MODEL IMPL N STEPS SEEDS
"""
import csv, json, subprocess, sys

import numpy as np

SETUP = {"wealth": (1000, 100, 60), "ageing": (1000, 40, 60), "sugarscape": (900, 40, 60), "epidemic": (3000, 40, 60)}
REFERENCE = {"wealth": "numpy", "ageing": "numpy", "sugarscape": "numba", "epidemic": "numpy"}

if len(sys.argv) > 1:
    import importlib

    model, name, n, steps, seeds = sys.argv[1], sys.argv[2], *map(int, sys.argv[3:6])
    importlib.import_module(model)
    from common import IMPLS

    out = []
    for seed in range(seeds):
        m = IMPLS[name](n, seed + 1000 * (name != REFERENCE[model]))  # other seeds than the reference
        for _ in range(steps):
            m.advance()
        out.append(m.stats())
    print(json.dumps({"activation": IMPLS[name].activation, "stats": out}))
else:
    from envs import LOCKED, environ
    from plan import CASES

    results = {}
    for model, source, name in CASES:
        r = subprocess.run([LOCKED, "same_model.py", model, name, *map(str, SETUP[model])], env=environ(source), capture_output=True, text=True)
        assert r.returncode == 0, (model, name, r.stderr[-800:])
        results[model, source, name] = json.loads(r.stdout)
        print("done", model, source, name, flush=True)
    with open("same_model.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow("model source impl activation statistic mean sd reference_mean difference z".split())
        for (model, source, name), d in results.items():
            ref = results[model, "none", REFERENCE[model]]["stats"]
            for key in ref[0]:
                a, b = (np.array([s[key] for s in x], float) for x in (d["stats"], ref))
                se = np.hypot(a.std(ddof=1), b.std(ddof=1)) / len(a) ** 0.5
                diff = a.mean() - b.mean()
                w.writerow([model, source, name, d["activation"], key, *(f"{v:.4g}" for v in (a.mean(), a.std(ddof=1), b.mean(), diff, diff / se if se else 0))])
