import stubs, polars as pl, pyarrow as pa, mesa, mesa_frames as mf
from mesa.experimental.data_collection.state import BaseState
class A(mf.AgentSet):
    def __init__(s,m): super().__init__(m); s+=pl.DataFrame({"w":[1]*1000})
    def step(s): pass
m=mf.Model(1); m.sets+=A(m); ids=m.sets["A"].df["unique_id"]
print(ids.dtype, ids[:3].to_list(), "above int64 max:", int((ids>2**63-1).sum()),"of",len(ids))
class S(BaseState):
    reserved_names=BaseState.reserved_names|{"unique_id"}; _key_columns={"unique_id":pa.int64()}
    def _collect_columns(s): return {"unique_id":ids.to_arrow(),"w":m.sets["A"].df["w"].to_arrow()}
try: S("a",fields="w").take_snapshot(0.0)
except Exception as e: print("Mesa state with unique_id:",type(e).__name__,e)
# what a 3.x/4.x user would write
for expr in ("m.random.choice(range(5))","m.random.randint(0,5)","m.random.random()","m.random.sample([1,2,3],2)","m.random.choices([1,2],k=3)","m.random.uniform(0,1)","m.random.shuffle([1,2])","m.random.randrange(3)","m.random.gauss(0,1)","m.random.randint(1,1)"):
    out=[]
    for name,mod in (("mesa",mesa.Model(rng=1)),("mesa-frames",mf.Model(1))):
        try: r=eval(expr,{"m":mod}); out.append(f"{name}: {type(r).__name__} {r!r:.30}")
        except Exception as e: out.append(f"{name}: {type(e).__name__}: {str(e)[:60]}")
    print(f"{expr:34}"," | ".join(out))
for kw in ("rng=1","seed=1","scenario=None"):
    for name,c in (("mesa",mesa.Model),("mesa-frames",mf.Model)):
        try: eval(f"c({kw})"); print(name,kw,"ok")
        except Exception as e: print(name,kw,type(e).__name__,str(e)[:90])
