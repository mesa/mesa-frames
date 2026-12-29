import warnings, copy, pickle; warnings.simplefilter("ignore")
from mesa_frames import AgentSet, Model
class T(AgentSet):
    def step(self): pass
a = T(Model(seed=1)); a.add({"w": [1]})
for n, f in (("deepcopy", copy.deepcopy), ("pickle", lambda x: pickle.loads(pickle.dumps(x)))):
    try: print(n, len(f(a)))
    except BaseException as e: print(n, "!!", type(e).__name__, str(e)[:80])
class M(Model):
    def __init__(self): pass
try: print("sets without super().__init__ ->", M().sets)
except Exception as e: print(type(e).__name__, str(e)[:70])
