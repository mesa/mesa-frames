import warnings, itertools, numpy as np, polars as pl, mesa
warnings.filterwarnings("ignore")
from mesa_frames import AgentSet, Model, Grid
def t(name,f):
    try: print(f"{name:55}",f())
    except Exception as e: print(f"{name:55}",type(e).__name__,str(e)[:140].replace("\n"," "))
class S(AgentSet):
    def __init__(s,m,n): super().__init__(m); s+=pl.DataFrame({"w":list(range(n))}); s["w"]=s["w"]
    def step(s): pass
def mk(n,**g):
    m=Model(seed=1); a=S(m,n); m.sets+=a; m.space=Grid(m,**g); return m,a,m.space
def ref(c,r,kind,dims,torus,rays=False):
    out=set()
    for d in itertools.product(range(-r,r+1),repeat=2):
        if kind=="moore": k=max(map(abs,d))
        elif kind=="von_neumann": k=sum(map(abs,d))
        else: k=max(abs(d[0]),abs(d[1]),abs(d[0]+d[1]))
        if not 0<k<=r: continue
        if rays and not (0 in d or abs(d[0])==abs(d[1]) and kind=="moore"): continue
        p=(c[0]+d[0],c[1]+d[1])
        if torus: p=(p[0]%dims[0],p[1]%dims[1])
        if 0<=p[0]<dims[0] and 0<=p[1]<dims[1] and p!=tuple(c): out.add(p)
    return out
def nb(kind,r,cs,torus,dims=(10,10)):
    m,a,g=mk(len(cs),dimensions=list(dims),torus=torus,neighborhood_type=kind); g.place_agents(a,cs)
    d=g.get_neighborhood(r,agents=a); out=[]
    for c in cs:
        x=d.filter((pl.col("dim_0_center")==c[0])&(pl.col("dim_1_center")==c[1]))
        got=x.select("dim_0","dim_1").rows(); w=ref(c,r,kind,dims,torus); ry=ref(c,r,kind,dims,torus,True)
        out.append(f"rows {len(got)} distinct {len(set(got))} disc {len(w)} {'=disc' if set(got)==w and len(got)==len(w) else ''}{'=rays' if set(got)==ry and kind!='hexagonal' else ''}")
    return out
for k in ("moore","von_neumann","hexagonal"):
    for tor in (False,True):
        for r in (1,2,3): t(f"{k} r={r} torus={tor} one centre",lambda:nb(k,r,[[5,5]],tor))
        t(f"{k} r=1 torus={tor} two adjacent centres",lambda:nb(k,1,[[5,5],[5,6]],tor))
def f(tor):
    m,a,g=mk(25,dimensions=[5,5],torus=tor); g.place_agents(a,[[i,j] for i in range(5) for j in range(5)])
    return "rows get_neighborhood",len(g.get_neighborhood(1,agents=a)),"get_neighbors",len(g.get_neighbors(1,agents=a))
t("full 5x5, all agents, torus (want 200)",lambda:f(True)); t("full 5x5, no torus (want 144)",lambda:f(False))
def f():
    m,a,g=mk(2,dimensions=[10,10],neighborhood_type="hexagonal"); g.place_agents(a,[[4,4],[6,6]]); d=g.get_neighborhood([1,4],agents=a); return len(d), "want 6+",len(ref((6,6),4,"hexagonal",(10,10),False))
t("hexagonal radius list [1,4]",f)
def f(o):
    m,a,g=mk(4,dimensions=[5,5]); i=a["unique_id"]; g.place_agents(a,[[k,k] for k in range(4)]); g.swap_agents(i[[0,1]],i[o]); p=dict((r[0],r[1]) for r in g.agents.rows()); return [p[x] for x in i]
t("swap 0<->2,1<->3 (want 2301)",lambda:f([2,3])); t("swap 0<->3,1<->2 (want 3210)",lambda:f([3,2]))
def f(p,tor=False,c=None):
    m,a,g=mk(len(p),dimensions=[5,5],torus=tor,capacity=c); g.place_agents(a,p); return g.agents.select("dim_0","dim_1").rows(),"rem",g.remaining_capacity, "neighbors of (0,0)",len(g.get_neighbors(1,pos=[0,0])) if tor else ""
t("place [-1,2]",lambda:f([[-1,2]])); t("place [2,7]",lambda:f([[2,7]])); t("place [-1,-1]",lambda:f([[-1,-1]])); t("place [7,7]",lambda:f([[7,7]]))
t("torus place [-1,-1]",lambda:f([[-1,-1]],True)); t("torus place [5,5]",lambda:f([[5,5]],True))
def f3():
    m,a,g=mk(1,dimensions=[5,5]); g.place_agents(a,[[0,0]]); g.move_agents(a,[[-1,0]]); return g.agents.rows()[0][1:]
t("move to [-1,0] (random-walk off edge)",f3)
def f3():
    m,a,g=mk(1,dimensions=[5,5],torus=True); g.place_agents(a,[[0,0]]); g.move_agents(a,[[-1,0]]); return g.agents.rows()[0][1:]
t("torus move to [-1,0]",f3)
t("capacity 1, three on one cell",lambda:f([[2,2]]*3,c=1))
def f3():
    m,a,g=mk(3,dimensions=[5,5],capacity=1); g.place_agents(a,[[2,2]]*3); return "full cells",len(g.full_cells),"available",len(g.available_cells),"empty",len(g.empty_cells),g.is_full([2,2])["full"].to_list()
t("   full/available",f3)
for meth in ("place_to_empty","place_to_available"):
    for kw in ({},{"capacity":2}): t(f"{meth} {kw}",lambda:(getattr((x:=mk(3,dimensions=[5,5],**kw))[2],meth)(x[1]),len(x[2].agents))[1])
def f3():
    m,a,g=mk(3,dimensions=[5,5]); g.place_agents(a,[[0,0]]*3); g.move_to_empty(a)
t("move_to_empty default",f3)
t("random_pos default",lambda:mk(3,dimensions=[5,5])[2].random_pos(2).shape)
