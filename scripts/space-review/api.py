import sys; from mesa_frames import Grid, Model, AgentSet
print("\n".join(sorted(n for n in dir(Grid) if not n.startswith("_"))))
if hasattr(Grid,"neighborhood"):
    g=Grid(Model(),[3,3]); print("\n".join("cells."+n for n in dir(type(g.cells)) if not n.startswith("_")))
print("\n".join("AgentSet."+n for n in sorted(dir(AgentSet)) if not n.startswith("_")))
