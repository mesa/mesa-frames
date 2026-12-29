import polars as pl
from mesa_frames import AgentSet, Grid, Model
g=Grid(Model(1),(10,10),torus=True)
for pos in ([[5,5]],[[5,5],[5,6]],[[0,0]]):
    print("torus", pos, g.get_neighborhood(radius=1,pos=pos).height, "cells; expected", 8*len(pos))
g=Grid(Model(1),(10,10),torus=False)
print("no torus [[5,5],[5,6]]", g.get_neighborhood(radius=1,pos=[[5,5],[5,6]]).height, "expected 16")
