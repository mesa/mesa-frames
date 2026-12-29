"""Extract every python block from README/docs/examples; run (A) exactly as printed, (B) with the obvious imports plus a driver that uses it."""
import re, glob, subprocess, sys, textwrap, os, json
SRC=sys.argv[1]; ENVS=sys.argv[2:]
PRE="import polars as pl, mesa, numpy as np\nfrom mesa_frames import *\n"
def blocks(f):
    t=open(f,encoding="utf8").read()
    if f.endswith(".rst"): pat=r"\.\. code-block:: python\n\n((?:[ ]{4}.*\n|\n)+)"
    else: pat=r"^[ ]*```python\n(.*?)^[ ]*```"
    for m in re.finditer(pat,t,re.S|re.M if not f.endswith("rst") else 0):
        yield t[:m.start()].count("\n")+1, textwrap.dedent(m.group(1))
STUB="""
class Preys(AgentSet):
    def __init__(self,n,model): super().__init__(model); self+=pl.DataFrame({'x':[1]*n})
    def move(self): pass
    def hunt(self): pass
    def reproduce(self): pass
    def step(self): pass
class Predators(Preys): pass
"""
def driver(rel,n,code):
    if "class MoneyModelDF" in code: return "m=MoneyModelDF(100)\nfor _ in range(5): m.step()\nprint('wealth',m.sets['MoneyAgents'].df['wealth'].sum(),'n',len(m.sets['MoneyAgents']))"
    if "class MoneyAgents(AgentSet)" in code and "def __init__" in code: return "class MM(Model):\n    def __init__(s,n):\n        super().__init__(); s.sets+=MoneyAgents(n,s)\nm=MM(100)\nfor _ in range(5): m.step()\nprint('wealth',m.sets['MoneyAgents'].df['wealth'].sum(),'n',len(m.sets['MoneyAgents']))"
    if "class EcosystemModel" in code: return "m=EcosystemModel(5,5); m.step(); print('ok')"
    if "class GridWorld" in code: return "m=GridWorld(20,20); print('placed',m.space.agents.height)"
    if "class ExampleModel" in code: return "m=ExampleModel(); [m.step() for _ in range(4)]; import time,os; time.sleep(1); print(sorted(os.listdir('data')))"
    if "class Nodes" in code: return "class M(Model): pass\nm=M()\nclass S: edges=pl.DataFrame({'src':[0,0,1],'dst':[1,2,2]})\nm._space=S()\ns=Nodes(m); s+=pl.DataFrame({'agent_id':[0,1,2],'active':[True,False,False],'theta':[1,1,2]}); m.sets+=s\nm.step(); print(m.sets['Nodes'].df.select('agent_id','active').rows())"
    return "print('ran')"
files=[SRC+"/README.md"]+sorted(glob.glob(SRC+"/docs/general/user-guide/*.md"))+sorted(glob.glob(SRC+"/docs/api/**/*.rst",recursive=True))+[SRC+"/examples/README.md"]+sorted(glob.glob(SRC+"/examples/*/README.md"))
os.makedirs("blk",exist_ok=True); k=0
for f in files:
    for line,code in blocks(f):
        rel=os.path.relpath(f,SRC).replace("\\","/"); k+=1
        for tag,src in (("A",code),("B",PRE+(STUB if "Preys" in code else "")+(("class MoneyAgents(AgentSet):\n    def __init__(self,n,model): super().__init__(model); self+=pl.DataFrame({'wealth':[1.0]*n})\n    def step(self): pass\n") if "class ExampleModel" in code else "")+code+"\n"+driver(rel,line,code))):
            p=f"blk/{k:02}{tag}.py"; open(p,"w",encoding="utf8",newline="\n").write(src)
            for e in ENVS:
                try: r=subprocess.run(["bash","../run.sh",e,p],capture_output=True,text=True,encoding="utf8",timeout=90); out=(r.stdout.strip().splitlines() or [""])[-1][:160] if r.returncode==0 else "FAIL "+(r.stderr.strip().splitlines() or ["rc %d"%r.returncode])[-1][:230]
                except subprocess.TimeoutExpired: out="TIMEOUT"
                print(f"{rel}:{line} [{code.strip().splitlines()[0][:40]}] {tag} env{e}: {out}",flush=True)
