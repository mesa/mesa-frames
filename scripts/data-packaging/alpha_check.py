import sys, polars, numpy
try:
    import mesa_frames; print(sys.version.split()[0], "polars", polars.__version__, "alpha", mesa_frames.__version__, mesa_frames.__all__)
except Exception as e: print("import:", type(e).__name__, e)
try: from mesa_frames import AgentSet, Model
except Exception as e: print("README quick start on alpha:", type(e).__name__, e)
