"""Neighbourhood sizes and capacity behaviour in Mesa."""
import mesa, random, warnings; warnings.simplefilter("ignore")
print("mesa",mesa.__version__,mesa.__file__)
from mesa.discrete_space import OrthogonalMooreGrid, OrthogonalVonNeumannGrid, HexGrid, CellAgent
for G in (OrthogonalMooreGrid,OrthogonalVonNeumannGrid,HexGrid):
    g=G((10,10),torus=True,random=random.Random(1)); c=g[(4,4)]
    print(G.__name__,"radius 1,2,3:",[len(c.get_neighborhood(radius=r)) for r in (1,2,3)],"include_center:",len(c.get_neighborhood(radius=1,include_center=True)))
g=OrthogonalMooreGrid((3,3),torus=True,random=random.Random(1)); print("3x3 torus radius 3, centre included?",g[(1,1)] in list(g[(1,1)].get_neighborhood(radius=3)))
m=mesa.Model(); g=OrthogonalMooreGrid((3,3),capacity=1,random=random.Random(1)); a,b=CellAgent(m),CellAgent(m); a.cell=g[(0,0)]
try: b.cell=g[(0,0)]; print("second agent accepted")
except Exception as e: print("second agent on capacity-1 cell ->",type(e).__name__,e)
a.remove(); print("after agent.remove(): cell empty?",g[(0,0)].is_empty)
try: g[(0,-1)]; print("negative index accepted")
except Exception as e: print("g[(0,-1)] ->",type(e).__name__,e)
