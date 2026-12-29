"""Run every implementation once at a small size."""
import json, subprocess, sys
from envs import *
from plan import CASES

n = sys.argv[1] if len(sys.argv) > 1 else "1000"
only = sys.argv[2:] 
for model, source, name in CASES:
    if only and model not in only and name not in only: continue
    r = subprocess.run([LOCKED, "case.py", model, name, n, "20", "1"], env=environ(source), capture_output=True, text=True)
    try:
        d = json.loads(r.stdout)
        s = sorted(d["step_ms"])[10]
        print(f"{model:10} {source:8} {name:18} create {d['create_s']*1e3:8.1f} ms  step {s:8.3f} ms  mem {d['mem_model_mb']:6.1f}/{d['mem_peak_mb']:6.1f}  warm {d['warmup_s']:.2f} imp {d['import_s']:.2f} other {d['other_cores']:.1f}  {d['stats']}")
    except Exception:
        print(model, source, name, "FAILED", r.stdout[-300:], r.stderr[-500:])
