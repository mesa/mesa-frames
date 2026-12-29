"""Same neighbourhood question to Mesa 4 and mesa-frames."""
import stubs, random, mesa, mesa_frames as mf
from mesa.discrete_space import OrthogonalMooreGrid, OrthogonalVonNeumannGrid, HexGrid
print("mesa",mesa.__version__)
K={"moore":OrthogonalMooreGrid,"von_neumann":OrthogonalVonNeumannGrid,"hexagonal":HexGrid}
for typ,cls in K.items():
  for torus in (False,True):
    g=cls((10,10),torus=torus,random=random.Random(1)); m=mf.Model(1); f=mf.Grid(m,[10,10],torus=torus,neighborhood_type=typ,capacity=1)
    for pos in ((4,4),(5,5),(0,0)):
      for r in (1,2,3):
        a={c.coordinate for c in g[pos].get_neighborhood(radius=r)}
        try:
            d=f.get_neighborhood(radius=r,pos=pos); b=list(d.select("dim_0","dim_1").iter_rows())
        except Exception as e: print(typ,torus,pos,r,"mesa",len(a),"frames",type(e).__name__,str(e)[:80]); continue
        ok = a==set(b) and len(b)==len(set(b))
        print(f"{typ:12} torus={torus!s:5} pos={pos} r={r} mesa={len(a):2} frames={len(b):2} unique={len(set(b)):2} {'same' if ok else 'DIFFERENT'}")
