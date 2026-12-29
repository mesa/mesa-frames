"""Import-only stubs so mesa_frames main imports where beartype/psycopg2/boto3 are missing (#209)."""
import importlib, sys, types
def _have(n):
    try: importlib.import_module(n); return True
    except ImportError: return False
if not _have("beartype"):
    b=types.ModuleType("beartype"); v=types.ModuleType("beartype.vale")
    class IsEqual:
        def __class_getitem__(cls,x): return x
    v.IsEqual=IsEqual; b.vale=v; sys.modules["beartype"]=b; sys.modules["beartype.vale"]=v
if not _have("psycopg2"):
    p=types.ModuleType("psycopg2"); e=types.ModuleType("psycopg2.extensions"); e.connection=object
    p.extensions=e; sys.modules["psycopg2"]=p; sys.modules["psycopg2.extensions"]=e
if not _have("boto3"): sys.modules["boto3"]=types.ModuleType("boto3")
