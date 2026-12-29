"""Run a script with fake boto3/psycopg2 modules (the newest-versions env lacks them): python stub_env.py script args"""
import sys, types, runpy
for n in ("boto3", "psycopg2"):
    try: __import__(n)
    except ImportError:
        s = sys.modules[n] = types.ModuleType(n)
        if n == "psycopg2": e = sys.modules["psycopg2.extensions"] = types.ModuleType("e"); e.connection = object; s.extensions = e
sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name="__main__")
