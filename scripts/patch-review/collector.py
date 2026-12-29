import warnings; warnings.simplefilter("ignore")
import tempfile, os, polars as pl, mesa_frames as mf
from mesa_frames import DataCollector
from probes import A,B,mk
print(mf.__file__)
def tr(n,f):
    try: r=f()
    except Exception as e: r=type(e).__name__+": "+str(e).splitlines()[0][:110]
    print(n+":",r)
for st in ("csv","parquet"):
    def f(reset=True):
        with tempfile.TemporaryDirectory() as d:
            m,a=mk(); b=B(m,[1,2,3,4]); m.sets.add(b); it=iter(range(9))
            m.dc=DataCollector(m,model_reporters={"n":lambda m:next(it)},agent_reporters={"w":"w","x":lambda s:s["w"]*2},storage=st,storage_uri=d+"/sub/dir",reset_memory=reset,trigger=lambda m:m.steps%2==0)
            for i in range(4): m._steps=i; m.dc.conditional_collect(); a["w"]+=1
            m.dc.collect(); m.dc.flush(); m.dc.collect(); m.dc.flush()
            fs=sorted(os.listdir(d+"/sub/dir")); rd=getattr(pl,"read_"+st); return fs, rd(d+"/sub/dir/"+fs[-1]).shape, rd(d+"/sub/dir/"+fs[0]).to_dict(as_series=False), m.dc.data["agent"].shape
    tr(st,f); tr(st+" keep",lambda:f(False))
def order():
    m,a=mk(); m.dc=DataCollector(m,agent_reporters={"w":"w"}); m.dc.collect(); a["w"]+=1; a["z"]=1.5; a["w"]=a["w"].cast(pl.Float64); m.dc.collect(); return m.dc.data["agent"]["w_A"].to_list()
tr("later changes",order)
def newset():
    m,a=mk(); m.dc=DataCollector(m,agent_reporters={"w":"w"}); m.dc.collect(); m.sets.add(B(m,[5,6,7,8])); m.dc.collect(); d=m.dc.data["agent"]; return d.shape, d.columns, d["w_B"].null_count() if "w_B" in d.columns else None
tr("set added later",newset)
def bad():
    m,a=mk(); m.dc=DataCollector(m,agent_reporters={"w":lambda s: 5}); m.dc.collect()
tr("bad return type",bad)
