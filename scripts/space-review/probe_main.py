"""Minimal reproducers for the space API on main. Run with PYTHONPATH=<tree>."""
import sys, warnings, traceback
import numpy as np, polars as pl, mesa_frames
from mesa_frames import Model, AgentSet, Grid
print("tree", mesa_frames.__file__, "| polars", pl.__version__, "| py", sys.version.split()[0])
warnings.simplefilter("ignore")
class A(AgentSet):
    def __init__(s, m, n):
        super().__init__(m); s.add(pl.DataFrame({"w": np.arange(n)}))
    def step(s): pass
def mk(n=4, dims=(5,5), **k):
    m = Model(seed=1); a = A(m, n); m.sets += a; a = m.sets[0]
    m.space = Grid(m, list(dims), **k)
    return m, m.space, list(a.df["unique_id"])
def short(ids, g):  # print agents as #0.. in model order
    d = {u:i for i,u in enumerate(ids)}
    c = [x for x in g.agents.columns if x!="agent_id"]
    return sorted((d.get(r["agent_id"]), *[r[k] for k in c]) for r in g.agents.iter_rows(named=True))
P=[]
def probe(f): P.append(f); return f
def rows(df, cols): return sorted(df.select(cols).rows())
N=["dim_0","dim_1"]; C=["dim_0_center","dim_1_center"]

@probe
def capacity_overflow_place():
    m,g,i=mk(3,capacity=1); g.place_agents(i,[[0,0]]*3)
    print(short(i,g),"cap[0,0]=",g._cells_capacity[0,0]); p=[[0,0]]
    print("full",g.is_full(p)["full"][0],"available",g.is_available(p)["available"][0],"in full_cells:",len(g.full_cells))
@probe
def capacity_overflow_move():
    m,g,i=mk(2,capacity=1); g.place_agents(i,[[0,0],[1,1]]); g.move_agents(i[0],[1,1]); print(short(i,g),"cap",g._cells_capacity[1,1])
@probe
def any_excludes_full():
    m,g,i=mk(1,dims=(1,2),capacity=1); g.place_agents(i,[[0,0]])
    print("random_pos(1) x200 ->", {g.random_pos(1).row(0) for _ in range(200)})
    print("random_pos(5):"); g.random_pos(5)
@probe
def oob_one_dim():
    m,g,i=mk(2); print(g.out_of_bounds([[0,10],[10,10]]).rows())
    g.place_agents(i[0],[-1,2]); print("placed", short(i,g), "| empty cells", len(g.empty_cells), "neigh of agent", len(g.get_neighborhood(1,agents=i[0])))
    print("is_empty(4,2)", g.is_empty([4,2]).rows())
@probe
def oob_positive():
    m,g,i=mk(2); g.place_agents(i[0],[2,7]); print(short(i,g))
@probe
def oob_positive_state():
    m,g,i=mk(2); g.place_agents(i,[[0,0],[1,1]])
    try: g.move_agents(i,[[3,3],[2,7]])
    except Exception as e: print(type(e).__name__, e)
    print(short(i,g), "| capacity broken? sum of inf n/a"); 
    m,g,i=mk(2,capacity=1); g.place_agents(i,[[0,0],[1,1]])
    try: g.move_agents(i,[[3,3],[2,7]])
    except Exception as e: print(type(e).__name__, e)
    print("agents", short(i,g), "remaining", g.remaining_capacity, "expected 23; cap(0,0)", g._cells_capacity[0,0])
@probe
def torus_place_unwrapped():
    m,g,i=mk(2,torus=True); g.place_agents(i,[[-1,-1],[4,4]]); print(short(i,g),"neighbors of [0,0] (expect both)", len(g.get_neighbors(1,pos=[0,0])))
@probe
def torus_place_beyond():
    m,g,i=mk(1,torus=True); g.place_agents(i,[[5,5]]); print(short(i,g))
@probe
def torus_multi_center():
    for t in (False,True):
        m,g,i=mk(2,torus=t); d=g.get_neighborhood(1,pos=[[2,2],[2,3]])
        print("torus",t,d.group_by(C).len().sort(C).rows(),"expected 8 each")
@probe
def torus_small_center():
    m,g,i=mk(1,dims=(3,3),torus=True); d=g.get_neighborhood(3,pos=[1,1]); print("center returned with include_center=False:", (1,1) in d.select(N).rows(), "with True count", g.get_neighborhood(3,pos=[1,1],include_center=True).select(N).rows().count((1,1)))
@probe
def radius2():
    for nt,e in (("moore",24),("von_neumann",12),("hexagonal",18)):
        m,g,i=mk(1,dims=(9,9),neighborhood_type=nt); d=g.get_neighborhood(2,pos=[4,4]); print(nt,len(d),"unique",d.select(N).n_unique(),"standard:",e)
@probe
def radius_list_dup():
    m,g,i=mk(2); g.place_agents(i,[[2,2],[2,2]])
    d=g.get_neighborhood([1,2],agents=i); print(len(d), "rows; expected 8+16=24 (star semantics)")
@probe
def neighbors_columns():
    m,g,i=mk(3); g.place_agents(i,[[2,2],[2,3],[0,0]]); d=g.get_neighbors(1,agents=[i[0],i[1]]); print(d.columns,len(d))
@probe
def colocated():
    m,g,i=mk(2); g.place_agents(i,[[2,2],[2,2]]); print("incl False",len(g.get_neighbors(1,agents=[i[0]])),"True",len(g.get_neighbors(1,agents=[i[0]],include_center=True)))
@probe
def swap_order():
    m,g,i=mk(4); g.place_agents(i,[[0,0],[1,1],[2,2],[3,3]]); g.swap_agents([i[0],i[1]],[i[3],i[2]]); print(short(i,g)); print("expected 0<->3, 1<->2: [(0,3,3),(1,2,2),(2,1,1),(3,0,0)]")
@probe
def removed_from_model():
    m,g,i=mk(2,capacity=1); g.place_agents(i,[[0,0],[1,1]]); m.sets.remove(i[0]) if False else m.sets[0].remove(i[0])
    print("space still has", len(g.agents),"| (0,0) empty:",g.is_empty([0,0])["empty"][0],"| neighbours of (0,1):",len(g.get_neighbors(1,pos=[0,1])))
    g.remove_agents(i[0])
@probe
def move_dup_ids():
    m,g,i=mk(2,capacity=2); g.place_agents(i,[[0,0],[1,1]]); g.move_agents([i[0],i[0]],[[2,2],[3,3]]); print(short(i,g),"remaining",g.remaining_capacity,"expected 48")
@probe
def dist_torus():
    m,g,i=mk(1,dims=(10,10),torus=True); print(g.get_distances([0,0],[9,9]).rows(), g.get_directions([0,0],[9,9]).rows(),"norm same",g.get_directions([1,1],[1,1],normalize=True).rows())
@probe
def dist_hex():
    m,g,i=mk(1,dims=(10,10),neighborhood_type="hexagonal"); print("neighbour (4,4)->(5,3)",g.get_distances([4,4],[5,3]).rows())
@probe
def place_to_empty_collide():
    for cap in (None,2):
        m,g,i=mk(20,capacity=cap); g.place_to_empty(i); print("cap",cap,"20 agents in",g.agents.select(N).n_unique(),"cells")
@probe
def place_to_empty_too_many():
    m,g,i=mk(6,dims=(2,2)); g.place_to_empty(i); print("6 agents placed to 'empty' on 4 cells", short(i,g))
@probe
def capacity_zero():
    m,g,i=mk(2,capacity=0); g.place_agents(i,[[0,0],[0,0]]); print("remaining",g.remaining_capacity)
@probe
def set_cells_dfprops():
    m,g,i=mk(1); g.set_cells([[0,0],[1,1]],pl.DataFrame({"s":[1,2]})); print(g.cells)
@probe
def set_cells_dict():
    m,g,i=mk(1); g.set_cells([[0,0],[1,1]],{"s":[1,2]}); print(g._cells.rows(), g._cells.columns); print("get [[2,2]]", g.get_cells([[2,2]]).rows()); print("cells total",len(g.cells))
@probe
def set_cells_scalar():
    m,g,i=mk(1); g.set_cells([[0,0],[1,1]],{"s":5}); print(g._cells.rows())
@probe
def set_cells_dup():
    m,g,i=mk(1); g.set_cells([[0,0],[0,0]],{"s":[1,2]}); print(g._cells.rows())
@probe
def set_cells_oob():
    m,g,i=mk(1); g.set_cells(pl.DataFrame({"dim_0":[9],"dim_1":[9],"s":[1]})); print(g._cells.rows())
@probe
def set_cells_capacity():
    m,g,i=mk(2,capacity=2); g.place_agents(i,[[0,0],[0,0]])
    g.set_cells([[0,0]],{"capacity":[5]}); print("cap 5, 2 agents ->",g._cells_capacity[0,0],"expect 3")
    g.set_cells([[0,0]],{"s":[1]}); g.set_cells([[1,1]],{"s":[7]}); g.set_cells([[1,1]],{"capacity":[4]}); print(g._cells_capacity[1,1],"expect 4"); print(g._cells.rows())
@probe
def set_cells_capacity_inf():
    m,g,i=mk(2); g.place_agents(i,[[0,0],[0,0]]); g.set_cells([[0,0],[1,1]],{"capacity":[5,3]}); print(g._cells_capacity[0,0], g._cells_capacity[1,1],"expect 3, 3")
@probe
def set_cells_capacity_inf_enforced():
    m,g,i=mk(4,capacity=None); g.set_cells([[1,1]],{"capacity":[1]}); g.place_agents(i,[[1,1]]*4); print("4 agents in cell with capacity 1:",g._cells_capacity[1,1])
@probe
def getitem_df():
    m,g,i=mk(1); g.set_cells([[0,0],[1,1]],{"s":[1,2]}); print(g[pl.DataFrame({"dim_0":[0],"dim_1":[0]})].rows())
@probe
def getcells_numpy():
    m,g,i=mk(1); g.set_cells([[0,0],[1,1]],{"s":[1,2]}); print(g[np.array([[0,0]])].rows())
@probe
def pos_numpy_place():
    m,g,i=mk(2); g.place_agents(i,np.array([[0,0],[1,1]])); print(short(i,g))
@probe
def pos_tuple():
    m,g,i=mk(2); g.place_agents(i,[(0,0),(1,1)]); g.move_agents(i[0],(3,2)); print(short(i,g))
@probe
def pos_slice():
    m,g,i=mk(2); print(g.get_neighborhood(1,pos=[slice(0,2),slice(0,2)]))
@probe
def place_single_pos_many():
    m,g,i=mk(2); g.place_agents(i,[3,2]); print(short(i,g))
@probe
def float_pos():
    m,g,i=mk(1); g.place_agents(i,pl.DataFrame({"dim_0":[1.7],"dim_1":[0.2]})); print(short(i,g), g.agents.dtypes)
@probe
def swapped_columns_pos():
    m,g,i=mk(1); g.place_agents(i,pl.DataFrame({"dim_1":[4],"dim_0":[0]})); print(short(i,g))
@probe
def hasattr_probe():
    m,g,i=mk(1); print(hasattr(g,"nonexistent"))
@probe
def pickle_probe():
    import pickle; m,g,i=mk(1); g.place_agents(i,[[0,0]]); h=pickle.loads(pickle.dumps(g)); print(h.agents.shape)
@probe
def copy_independent():
    import copy as c
    for f in (c.copy,c.deepcopy):
        m,g,i=mk(2,capacity=1); g.place_agents(i,[[0,0],[1,1]]); h=f(g); h.move_agents(i[0],[4,4]); h.set_cells([[2,2]],{"s":[1]}); print(short(i,g),g._cells_capacity[0,0],g._cells_capacity[4,4],len(g._cells),short(i,h))
@probe
def inplace_false_model():
    m,g,i=mk(2,capacity=1); h=g.place_agents(i,[[0,0],[1,1]],inplace=False); print(len(g.agents),len(h.agents), h.model is m)
@probe
def sample_empty_infinite():
    m,g,i=mk(1,capacity=1,dims=(1,1)); g.place_agents(i,[[0,0]]); g.sample_cells(1,"available")
@probe
def no_agents_neighbors():
    m,g,i=mk(1); print(g.get_neighbors(1,pos=[0,0]).shape)
@probe
def agents_order_neighborhood():
    m,g,i=mk(3); g.place_agents(i,[[0,0],[2,2],[4,4]]); d=g.get_neighborhood(1,agents=[i[2],i[0]]); print(d.select(C).unique(maintain_order=True).rows())
@probe
def is_full_infinite():
    m,g,i=mk(1); print(len(g.full_cells),len(g.available_cells))
@probe
def dims3():
    m,g,i=mk(1,dims=(4,4,4)); print(len(g.get_neighborhood(1,pos=[1,1,1])),"expect 26")
@probe
def dims1():
    m,g,i=mk(2,dims=(6,)); g.place_agents(i[0],3); print(short(i,g), len(g.get_neighborhood(1,pos=3)))
@probe
def agentset_arg():
    m,g,i=mk(3); g.place_agents(m.sets[0],[[0,0],[1,1],[2,2]]); g.move_to_empty(m.sets); print(len(g.agents)); print(len(g.get_neighborhood(1,agents=m.sets[0])))
@probe
def move_unplaced():
    m,g,i=mk(2); g.move_agents(i,[[0,0],[1,1]]); print(short(i,g),"moved unplaced agents -> placed")
only=sys.argv[1:]
for f in P:
    if only and f.__name__ not in only: continue
    print("\n##",f.__name__)
    try: f()
    except BaseException as e: print("RAISED",type(e).__name__,str(e).splitlines()[0][:220] if str(e) else "")
