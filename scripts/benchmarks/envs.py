"""Interpreters and source trees."""
import os

R = "<review>"
LOCKED = "<home>/Documents/GitHub/mesa-frames/.venv/Scripts/python.exe"
NEW = "<home>/envs/py315vs/.venv/Scripts/python.exe"
MAIN, MERGED, BRANCH = (f"{R}/src/benchmarks{s}" for s in ("", "-merged", "-perf"))
STUBS = f"{R}/scripts/docs-ux/stubs"
# label: (BENCH_LIB, tree, BENCH_TREE)
SOURCES = {
    "none": ("none", MAIN, ""),
    "mesa355": ("mesa", f"{R}/src/benchmarks-mesa355", ""),
    "mesa4": ("mesa", f"{R}/src/mesa", ""),
    "main": ("frames", MAIN, "main"),
    "branch": ("frames", BRANCH, "branch"),
    "proto": ("frames", f"{R}/src/benchmarks-proto", "main"),
    "fixes": ("frames", f"{R}/src/fixes-final", "main"),
    "merged": ("frames", MERGED, "main"),
}


def environ(source, python=LOCKED):
    lib, tree, name = SOURCES[source]
    path = [tree] + ([STUBS] if python == NEW and lib == "frames" else [])
    env = {k: v for k, v in os.environ.items() if not k.startswith(("MESA_FRAMES", "POLARS", "NUMBA"))}
    return env | {
        "PYTHONPATH": os.pathsep.join(path), "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "", "PYTHONWARNINGS": "ignore",
        "BENCH_LIB": lib, "BENCH_TREE": name, "BENCH_MAIN": MAIN,
    }
