"""Run every Python block of README, user guide and API pages of a tree with imports and a driver, 6 at a time. python docblocks_par.py TREE"""
import re, subprocess, sys, tempfile, pathlib
from concurrent.futures import ThreadPoolExecutor
here = pathlib.Path(__file__).parent
src = (here / "docs-ux/docblocks.py").read_text(encoding="utf-8").replace("time.sleep(1); ", "")
ns = {}
exec(src[: src.index("files=[")].replace("SRC=sys.argv[1]; ENVS=sys.argv[2:]", ""), ns)
root = pathlib.Path(sys.argv[1]).resolve()
files = [root / "README.md", *sorted((root / "docs/general/user-guide").glob("*.md")), *sorted((root / "docs/api").rglob("*.rst"))]
MONEY = "class MoneyAgents(AgentSet):\n    def __init__(self,n,model): super().__init__(model); self+=pl.DataFrame({'wealth':[1.0]*n})\n    def step(self): pass\n"
def run(job):
    f, line, code = job
    pre = ns["PRE"] + (ns["STUB"] if "Preys" in code else "") + (MONEY if "class ExampleModel" in code or "class GridWorld" in code else "")
    with tempfile.TemporaryDirectory() as d:
        r = subprocess.run([sys.executable, "-c", pre + code + "\n" + ns["driver"]("", 0, code)], cwd=d, capture_output=True, text=True, encoding="utf-8", timeout=60)
    out = (r.stdout.strip().splitlines() or [""])[-1] if r.returncode == 0 else "FAIL " + (r.stderr.strip().splitlines() or ["?"])[-1]
    return f"{f.name}:{line} [{code.strip().splitlines()[0][:45]}]: {out[:160]}"
jobs = [(f, *b) for f in files for b in ns["blocks"](str(f))]
with ThreadPoolExecutor(6) as ex:
    print(*ex.map(run, jobs), sep="\n")
