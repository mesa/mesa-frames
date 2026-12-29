import polars as pl
from mesa_frames import AgentSet, Grid, Model
g=Grid(Model(1),[3,3]); g.cells.set(pl.DataFrame({"dim_0":[0],"dim_1":[1],"s":[5]})) if hasattr(g.cells,"set") else g.set_cells([0,1],{"s":5})
print(type(g.cells).__name__, g[[0,1]])
