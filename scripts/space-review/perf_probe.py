"""Probes for the branch: move_to_best, move_all, cells, neighborhood target."""
import warnings, os, sys, collections, random, itertools
import numpy as np, polars as pl, mesa_frames
from mesa_frames import Model, AgentSet, Grid
print(mesa_frames.__file__, pl.__version__)
class A(AgentSet):
    def __init__(s,m,n): super().__init__(m); s.add(pl.DataFrame({"w":np.arange(n)}))
    def step(s): pass
def mk(n,dims=(5,5),seed=1,**k):
    m=Model(seed=seed); m.sets+=A(m,n); g=m.space=Grid(m,list(dims),**k); return m,g,m.sets[0].df["unique_id"]
def sugar(g,arr):
    d=np.indices(arr.shape).reshape(2,-1); g.cells.update(pl.DataFrame({"dim_0":d[0],"dim_1":d[1],"sugar":arr.ravel()}))
def where(g,i): d={r[0]:r[1:] for r in g.agents.rows()}; return [d.get(x) for x in i]
def P(name,f):
    print("##",name)
    try: f()
    except Exception as e: print("  RAISED",type(e).__name__,str(e).splitlines()[0][:200])
def default_cap():
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        for c in (None,5):
            m,g,i=mk(1,capacity=c); s=np.zeros((5,5)); s[2,3]=9; sugar(g,s); g.place_agents(i,[[2,2]]); g.move_to_best(i,1); print("  capacity",c,"-> agent at",where(g,i),"expected (2,3)")
        print("  warnings:",{str(x.message)[:60] for x in w if issubclass(x.category,RuntimeWarning)})
P("move_to_best with default (infinite) capacity",default_cap)
def percell():
    m,g,i=mk(2,capacity=1); g.cells.update(pl.DataFrame({"dim_0":[0],"dim_1":[0],"capacity":[3.0]})); g.place_agents(i,[[0,0],[0,0]])
    print("  before move, cap(0,0) remaining",g.cells.capacity[0,0]); g.move_agents(i,np.array([[0,0],[1,1]])); print("  ndarray move: remaining(0,0)",g.cells.capacity[0,0],"expected 2")
    m,g,i=mk(2,capacity=1); g.cells.update(pl.DataFrame({"dim_0":[0],"dim_1":[0],"capacity":[3.0]})); g.place_agents(i,[[0,0],[0,0]]); g.move_agents(i,[[0,0],[1,1]]); print("  list move:    remaining(0,0)",g.cells.capacity[0,0],"expected 2")
P("per-cell capacity after a full move",percell)
def percell_best():
    m,g,i=mk(2,capacity=1); s=np.zeros((5,5)); s[1,1]=9; sugar(g,s); g.cells.update(pl.DataFrame({"dim_0":[1],"dim_1":[1],"capacity":[2.0]}))
    g.place_agents(i,[[0,1],[2,1]]); g.move_to_best(i,1); print("  ",where(g,i),"expected both on (1,1), its capacity is 2")
P("move_to_best with per-cell capacity",percell_best)
def two_ids():
    m,g,i=mk(2); g.place_agents(i,[[1,1],[3,3]]); 
    for t in (list(i),i.to_numpy()):
        try: print("  ",type(t).__name__,g.neighborhood(1,t).height,"expected 16")
        except Exception as e: print("  ",type(t).__name__,type(e).__name__,e)
    m,g,i=mk(2,torus=True); g.place_agents(i,[[1,1],[3,3]]); 
    for t in (list(i),i.to_numpy(),i): 
        try: d=g.neighborhood(1,t); print("   torus",type(t).__name__,d.height,"columns",d.columns)
        except Exception as e: print("   torus",type(t).__name__,type(e).__name__,e)
P("neighborhood(radius, two agent ids)",two_ids)
def mutate():
    m,g,i=mk(2,torus=True); g.place_agents(i,[[1,1],[3,3]]); p=np.array([[-1,0],[5,5]]); g.move_agents(i,p); print("  caller's array after move:",p.tolist())
P("input array mutated on torus",mutate)
def foreign():
    m,g,i=mk(3); g.place_agents(i[:2],[[1,1],[3,3]]); g.move_all(i[1:],np.array([[0,0],[2,2]])); print("  placed #0,#1; move_all(#1,#2) ->",where(g,i))
P("move_all with an unplaced agent",foreign)
def emptymask():
    m,g,i=mk(1); g.place_agents(i,[[0,0]]); sugar(g,np.ones((5,5))); g.cells.update({"sugar":0.0},mask="empty"); print("  capacity=None, cells set to 0 with mask='empty':",int((g.cells()["sugar"]==0).sum()),"expected 24")
P("cells.update(mask='empty') with infinite capacity",emptymask)
def mask_after_cap():
    m,g,i=mk(1,capacity=2); g.place_agents(i,[[0,0]]); sugar(g,np.ones((5,5))); g.cells.update({"sugar":0.0},mask="empty"); print("  capacity=2:",int((g.cells()["sugar"]==0).sum()),"expected 24")
P("same, capacity 2",mask_after_cap)
def default_place():
    m,g,i=mk(3); g.place_to_empty(i)
P("place_to_empty, default capacity",default_place)
def cells_prop():
    m,g,i=mk(1); print("  hasattr empty_cells",hasattr(g,"empty_cells"),"get_neighbors",hasattr(g,"get_neighbors"),"sample_cells",hasattr(g,"sample_cells"),"set_cells",hasattr(g,"set_cells"),"get_cells",hasattr(g,"get_cells"),"remaining_capacity",hasattr(g,"remaining_capacity"),"random_pos",hasattr(g,"random_pos")); print("  g[0,0]",end=" "); print(g[[0,0]])
P("removed names",cells_prop)
def inv(n=300):
    """capacity respected, target within ray neighbourhood; greedy optimum when alone; numba vs df path"""
    rng=random.Random(3); bad=collections.Counter(); 
    for c in range(n):
        dims=(rng.randint(2,6),rng.randint(2,6)); K=rng.randint(1,2); nt=rng.choice(["moore","von_neumann","hexagonal"]); t=rng.random()<.5; N=rng.randint(1,min(10,dims[0]*dims[1])); r=rng.randint(1,3); ctr=rng.random()<.6
        res={}
        for path in ("fast","df"):
            if nt=="hexagonal" and path=="fast": continue
            os.environ["MESA_FRAMES_GRID_MOVE_TO_BEST_FORCE_PATH"]=path
            m,g,i=mk(N,dims,capacity=K,torus=t,neighborhood_type=nt,seed=c); q=np.random.default_rng(c)
            s=q.integers(0,5,dims).astype(float); sugar(g,s); cells=[x for x in itertools.product(range(dims[0]),range(dims[1])) for _ in range(K)]; p=random.Random(c).sample(cells,N); g.place_agents(i,[list(x) for x in p]); nb=g.neighborhood(r,i,include_center=True)
            try: g.move_to_best(i,r,include_center=ctr)
            except Exception as e: bad[(path,nt,type(e).__name__,str(e)[:60])]+=1; continue
            w=where(g,i); res[path]=w
            if max(collections.Counter(w).values())>K: bad[(path,"capacity exceeded")]+=1
            ok=collections.defaultdict(set); [ok[a].add((x,y)) for a,x,y in nb.select("agent_id","dim_0","dim_1").rows()]
            if any(x not in ok[a] for a,x in zip(i,w)): bad[(path,"outside radius")]+=1
            rem=np.full(dims,K); [rem.__setitem__(x,rem[x]-1) for x in w]
            if (rem!=g.cells.capacity).any(): bad[(path,"capacity table")]+=1
            if N==1:
                cand=ok[i[0]]|set() if ctr else ok[i[0]]-{p[0]}
                if cand and s[w[0]]!=max(s[x] for x in cand): bad[(path,"not best")]+=1
        if len(res)==2 and res["fast"]!=res["df"]: bad[("paths differ",nt,"torus" if t else "flat")]+=1
    os.environ.pop("MESA_FRAMES_GRID_MOVE_TO_BEST_FORCE_PATH",None)
    print("  cases",n,dict(bad) or "no violations")
P("move_to_best invariants",inv)
def det():
    out=[]
    for _ in range(2):
        m,g,i=mk(10,capacity=1,seed=5); sugar(g,np.arange(25.).reshape(5,5)); g.place_to_empty(i); g.move_to_best(i,2); out.append(where(g,i))
    print("  same seed same result:",out[0]==out[1])
P("determinism",det)
