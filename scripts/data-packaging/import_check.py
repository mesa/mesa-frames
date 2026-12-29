import sys, importlib, time
class Block:
    def __init__(s, *n): s.n = n
    def find_spec(s, name, path=None, target=None):
        if name.split(".")[0] in s.n: raise ModuleNotFoundError(f"No module named {name!r}", name=name)
sys.meta_path.insert(0, Block(*sys.argv[1:]))
t = time.perf_counter()
try: import mesa_frames; print(sys.version.split()[0], "without", sys.argv[1:], "OK")
except BaseException as e: print(sys.version.split()[0], "without", sys.argv[1:], "->", type(e).__name__, e)
