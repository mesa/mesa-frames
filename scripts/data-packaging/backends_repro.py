"""S3 with a fake client; PostgreSQL with sqlite3 behind a psycopg2-shaped shim (real SQL execution, not a real server)."""
import sqlite3, tempfile, os, sys, io, types
import polars as pl
for n in ("boto3", "psycopg2"):  # stubs for the newest-versions env only
    try: __import__(n)
    except ImportError:
        s = sys.modules[n] = types.ModuleType(n)
        if n == "psycopg2": e = sys.modules["psycopg2.extensions"] = types.ModuleType("e"); e.connection = object; s.extensions = e
import mesa_frames.concrete.datacollector as mod
from mesa_frames import Model, DataCollector
def first(e): return f"{type(e).__name__}: {str(e).splitlines()[0]}"
def spy(dc):
    errs = []; w = dc._writers[dc._storage]
    def f(**k):
        try: w(**k)
        except Exception as e: errs.append(first(e)); raise
    dc._writers[dc._storage] = f; return errs
m = Model(seed=1); rep = {"n": lambda m: 3}
class S3:
    keys = []
    def upload_file(self, f, b, k): self.keys.append((b, k, os.path.getsize(f)))
mod.boto3.client = lambda *_: S3()
for uri in ("s3://bucket/run-1", "s3://bucket"):
    for st in ("S3-csv", "S3-parquet"):
        S3.keys = []; dc = DataCollector(m, model_reporters=rep, storage=st, storage_uri=uri); e = spy(dc); dc.collect(); dc.flush(); dc._executor.shutdown()
        print(st, uri, "keys", S3.keys, "hidden error", e)
db = tempfile.mkdtemp() + "/x.db"; raw = sqlite3.connect(db)
class Cur:
    def __init__(s, c): s.c = c.cursor()
    def executemany(s, q, v): print("   SQL:", q); s.c.executemany(q.replace("%s", "?").replace("public.", ""), v)
    def close(s): pass
class Conn:
    def __init__(s): s.c = sqlite3.connect(db)
    def cursor(s): return Cur(s.c)
    def commit(s): s.c.commit()
    def close(s): s.c.close()
mod.psycopg2.connect = lambda **k: Conn()
raw.execute("CREATE TABLE model_data (step INTEGER, seed VARCHAR, n INTEGER)"); raw.commit()  # columns as in the tutorial DDL
dc = DataCollector(m, model_reporters=rep); dc._storage, dc._storage_uri = "postgresql", "postgresql://u:p@h/db"
e = spy(dc); dc.collect(); dc.flush(); dc._executor.shutdown()
print("tutorial DDL: rows stored", raw.execute("select count(*) from model_data").fetchone(), "hidden error", e)
raw.execute("ALTER TABLE model_data ADD COLUMN batch INTEGER"); raw.commit()
dc = DataCollector(m, model_reporters=rep, reset_memory=False, ); dc._storage, dc._storage_uri = "postgresql", "x://u:p@h/db"
import concurrent.futures as cf
for _ in range(4):
    dc.collect(); dc.flush(); dc._executor.shutdown(); dc._executor = cf.ThreadPoolExecutor(1)
print("reset_memory=False, 4 collects: rows stored", raw.execute("select count(*) from model_data").fetchone())
from urllib.parse import urlparse
print("password with %40 is passed on as:", urlparse("postgresql://u:p%40ss@h/db").password, "| ?sslmode=require dropped:", urlparse("postgresql://u:p@h/db?sslmode=require").path)
# size of the metadata columns
from mesa_frames import AgentSet
class A(AgentSet):
    def step(self): pass
m = Model(); a = A(m); a += pl.DataFrame({"w": pl.ones(1_000_000, dtype=pl.Int64, eager=True)}); m.sets.add(a)
dc = DataCollector(m, agent_reporters={"w": "w"}); dc.collect(); d = dc.data["agent"]
print({c: (str(d[c].dtype), round(d[c].estimated_size("mb"), 1)) for c in d.columns}, "MB per 1M agents per step")
