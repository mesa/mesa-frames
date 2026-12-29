"""Self-contained reproducers for the findings graded BLOCKER on main."""
import warnings; warnings.simplefilter("ignore")
import polars as pl, mesa_frames; from mesa_frames import Model, AgentSet, Grid
class A(AgentSet):
    def step(s): pass
def mk(n,**k):
    m=Model(seed=1); a=A(m); a.add(pl.DataFrame({"w":range(n)})); m.sets+=a; m.space=Grid(m,[5,5],**k); return m,m.space,a.df["unique_id"]
print("polars",pl.__version__)
m,g,i=mk(2,torus=True); print("1 torus, two neighbouring centres:",g.get_neighborhood(1,pos=[[2,2],[2,3]]).group_by("dim_1_center").len().sort("dim_1_center").rows(),"expected 8 and 8")
m,g,i=mk(4); g.place_agents(i,[[0,0],[1,1],[2,2],[3,3]]); g.swap_agents([i[0],i[1]],[i[3],i[2]]); w={r[0]:r[1:] for r in g.agents.rows()}; print("2 swap 0<->3, 1<->2:",[w[x] for x in i],"expected [(3,3),(2,2),(1,1),(0,0)]")
m,g,i=mk(3,capacity=1); g.place_agents(i,[[0,0]]*3); print("3 capacity 1, three agents on one cell: remaining",g._cells_capacity[0,0],"full?",g.is_full([0,0])["full"][0])
m,g,i=mk(1); g.place_agents(i,[[-1,2]]); print("4 non-torus, placed at",g.agents.rows()[0][1:],"without error")
m,g,i=mk(3)
try: g.place_to_empty(m.sets)
except TypeError as e: print("5 Grid(model,[5,5]).place_to_empty:",type(e).__name__,e)
