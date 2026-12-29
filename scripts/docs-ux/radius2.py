from mesa_frames import Grid, Model
for nt,exp in (("moore",lambda r:(2*r+1)**2-1),("von_neumann",lambda r:2*r*(r+1)),("hexagonal",lambda r:3*r*(r+1))):
    g=Grid(Model(1),(20,20),neighborhood_type=nt)
    for r in (1,2,3):
        n=g.get_neighborhood(radius=r,pos=[[10,10]]); print(nt,"radius",r,"cells",n.height,"unique",n.select("dim_0","dim_1").n_unique(),"standard definition",exp(r))
n=Grid(Model(1),(20,20)).get_neighborhood(radius=2,pos=[[10,10]]); print(sorted(n.select("dim_0","dim_1").rows()))
