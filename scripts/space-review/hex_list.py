from mesa_frames import Model, Grid; import polars as pl
g=Grid(Model(seed=1),[9,9],neighborhood_type="hexagonal")
print(pl.__version__,"radius=[1,1]:",g.get_neighborhood([1,1],pos=[[2,2],[6,6]]).height,"rows, expected 12 | radius=[1,2]:",g.get_neighborhood([1,2],pos=[[2,2],[6,6]]).group_by("dim_0_center").len().sort("dim_0_center").rows(),"expected 6 and 18")
print("radius 2 around (4,4), rows:",(d:=g.get_neighborhood(2,pos=[4,4])).height,"distinct",d.select("dim_0","dim_1").n_unique(),"| missing:",sorted({(4+a,4+b) for a in range(-2,3) for b in range(-2,3) if 0<(abs(a)+abs(b)+abs(a+b))//2<=2}-set(d.select("dim_0","dim_1").rows())))
