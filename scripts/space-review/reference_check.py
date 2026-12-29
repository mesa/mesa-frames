"""Randomised comparison of the space with a pure-Python reference. Works on main and on the perf branch.
usage: reference_check.py [n_cases]"""
import sys, warnings, itertools, collections, random
import numpy as np, polars as pl, mesa_frames
from mesa_frames import Model, AgentSet, Grid
warnings.simplefilter("ignore")
NEW = not hasattr(Grid, "get_neighborhood")
print("tree", mesa_frames.__file__, "| polars", pl.__version__, "| api", "new" if NEW else "main")
class A(AgentSet):
    def __init__(s, m, n):
        super().__init__(m); s.add(pl.DataFrame({"w": np.arange(n)}))
    def step(s): pass
def mk(n, dims, **k):
    m = Model(seed=1); m.sets += A(m, n); m.space = Grid(m, list(dims), **k)
    return m, m.space, m.sets[0].df["unique_id"].to_list()
def nbh(g, radius, pos=None, ids=None, center=False):
    if not NEW: return g.get_neighborhood(radius, pos=pos, agents=ids, include_center=center)
    return g.neighborhood(radius, pos if ids is None else pl.Series(ids, dtype=pl.UInt64), include_center=center)
def cellset(g, state):
    return sorted((getattr(g.cells, state) if NEW else getattr(g, state+"_cells")).rows())
def cap(g): return g.cells.capacity if NEW else g._cells_capacity
D = {"moore":[(a,b) for a in (-1,0,1) for b in (-1,0,1) if (a,b)!=(0,0)], "von_neumann":[(1,0),(-1,0),(0,1),(0,-1)]}
def ball(nt, r):
    R=range(-r,r+1)
    if nt=="moore": return [(a,b) for a in R for b in R]
    if nt=="von_neumann": return [(a,b) for a in R for b in R if abs(a)+abs(b)<=r]
    return [(a,b) for a in R for b in R if (abs(a)+abs(b)+abs(a+b))//2<=r]
def star(nt, r):
    if nt=="hexagonal": return ball(nt,r)
    return [(0,0)]+[(a*k,b*k) for a,b in D[nt] for k in range(1,r+1)]
def ref(shape, nt, torus, dims, c, r, center):
    out=set()
    for a,b in shape(nt,r):
        x,y=c[0]+a,c[1]+b
        if torus: x,y=x%dims[0],y%dims[1]
        elif not (0<=x<dims[0] and 0<=y<dims[1]): continue
        out.add((x,y))
    out.discard(tuple(c))
    if center: out.add(tuple(c))
    return sorted(out)
def neighborhoods(n):
    rng=random.Random(0); res=collections.defaultdict(collections.Counter); ex={}
    for _ in range(n):
        dims=(rng.randint(3,7),rng.randint(3,7)); nt=rng.choice(["moore","von_neumann","hexagonal"]); torus=rng.random()<.5
        mode=rng.choice(["one","many","agents","many_list"]); center=rng.random()<.5
        k=1 if mode=="one" else rng.randint(2,4)
        cells=list(itertools.product(range(dims[0]),range(dims[1])))
        cs=[rng.choice(cells) for _ in range(k)] if mode=="agents" else rng.sample(cells,k)
        rad=[rng.randint(1,3) for _ in cs] if mode in("many_list","agents") else [rng.randint(1,3)]*k
        m,g,ids=mk(k,dims,torus=torus,neighborhood_type=nt)
        key=(nt,"torus" if torus else "flat",mode,"r1" if max(rad)==1 else "r>1")
        try:
            if mode=="agents":
                g.place_agents(ids,[list(c) for c in cs]); d=nbh(g,rad,ids=ids,center=center)
            else: d=nbh(g,rad if mode=="many_list" else rad[0],pos=[list(c) for c in cs],center=center)
        except Exception as e:
            res[key][type(e).__name__]+=1; ex.setdefault((key,type(e).__name__),str(e)[:120]); continue
        got=collections.defaultdict(list)
        for r in d.iter_rows(named=True): got[(r["dim_0_center"],r["dim_1_center"])].append((r["dim_0"],r["dim_1"]))
        def cmp(shape):
            exp=collections.defaultdict(list)
            for c,r in zip(cs,rad): exp[c]+=ref(shape,nt,torus,dims,c,r,center)
            return all(sorted(got[c])==sorted(exp[c]) for c in cs) and set(got)<=set(exp), exp
        s,exp=cmp(star); b,_=cmp(ball)
        tag="ball" if b else "star_only" if s else "WRONG"
        res[key][tag]+=1
        if tag=="WRONG": ex.setdefault((key,tag),(dims,cs,rad,center))
    for k in sorted(res): print("  ",*k,dict(res[k]), ex.get((k,"WRONG"),"") if "WRONG" in res[k] else "", *[ex[x] for x in ex if x[0]==k and x[1]!="WRONG"])
def ops(n):
    """valid operation sequences; reference is a dict id->cell"""
    rng=random.Random(1); fail=collections.Counter(); first={}; done=0
    for case in range(n):
        dims=(rng.randint(2,5),rng.randint(2,5)); K=rng.randint(1,3); torus=rng.random()<.5
        N=rng.randint(1,min(8,dims[0]*dims[1])); m,g,ids=mk(N,dims,capacity=K,torus=torus); ref={}; log=[]
        capc={c:K for c in itertools.product(range(dims[0]),range(dims[1]))}
        for step in range(8):
            occ=collections.Counter(ref.values()); out=[i for i in ids if i not in ref]; inn=list(ref)
            op=rng.choice(["place","move","remove","swap","to_empty","to_avail","setcap"]) ; label=op
            try:
                if op=="place" and out:
                    s=rng.sample(out,rng.randint(1,len(out))); slots=[c for c in capc for _ in range(capc[c]-occ[c])]
                    if len(slots)<len(s): continue
                    p=rng.sample(slots,len(s)); g.place_agents(s,[list(c) for c in p]); ref.update(zip(s,p))
                elif op=="move" and inn:
                    s=rng.sample(inn,rng.randint(1,len(inn))); o2=occ-collections.Counter(ref[i] for i in s); slots=[c for c in capc for _ in range(capc[c]-o2[c])]
                    if len(slots)<len(s): continue
                    p=rng.sample(slots,len(s)); label="move_array" if rng.random()<.5 else "move_list"
                    g.move_agents(s,np.array(p) if label=="move_array" else [list(c) for c in p]); ref.update(zip(s,p))
                elif op=="remove" and inn:
                    s=rng.sample(inn,rng.randint(1,len(inn))); g.remove_agents(s); [ref.pop(i) for i in s]
                elif op=="swap" and len(inn)>1:
                    h=rng.randint(1,len(inn)//2); s=rng.sample(inn,2*h); g.swap_agents(s[:h],s[h:])
                    for a,b in zip(s[:h],s[h:]): ref[a],ref[b]=ref[b],ref[a]
                    label=f"swap_{'1' if h==1 else 'many'}"
                elif op in("to_empty","to_avail") and inn:
                    s=rng.sample(inn,1)
                    if op=="to_empty" and len(occ)==len(capc): continue
                    if op=="to_avail" and all(occ[c]>=capc[c] for c in capc): continue
                    getattr(g,"move_to_empty" if op=="to_empty" else "move_to_available")(s)
                    r=g.agents.filter(pl.col("agent_id")==s[0]); c=(r["dim_0"][0],r["dim_1"][0])
                    assert (occ[c]==0 if op=="to_empty" else occ[c]<capc[c]), "not empty/available"
                    ref[s[0]]=c
                elif op=="setcap":
                    c=rng.choice(list(capc)); v=rng.randint(max(1,occ[c]),4)
                    d=pl.DataFrame({"dim_0":[c[0]],"dim_1":[c[1]],"capacity":[float(v)]})
                    g.cells.update(d) if NEW else g.set_cells(d); capc[c]=v
                else: continue
                done+=1
                got={r["agent_id"]:(r["dim_0"],r["dim_1"]) for r in g.agents.iter_rows(named=True)}
                o=collections.Counter(ref.values())
                assert len(g.agents)==len(ref) and got==ref, "positions"
                rem={c:capc[c]-o[c] for c in capc}; C=cap(g)
                assert all(C[c]==rem[c] for c in rem), "remaining capacity"
                assert cellset(g,"empty")==sorted(c for c in capc if not o[c]),"empty cells"
                assert cellset(g,"full")==sorted(c for c in capc if rem[c]==0),"full cells"
                assert cellset(g,"available")==sorted(c for c in capc if rem[c]>0),"available cells"
            except Exception as e:
                k=(label,type(e).__name__,str(e).splitlines()[0][:90]); fail[k]+=1; first.setdefault(k,(case,step,dims,K)); break
    print("  ops checked",done); [print("   FAIL",k,v,"first (case,step,dims,cap)",first[k]) for k,v in fail.most_common()]
n=int(sys.argv[1]) if len(sys.argv)>1 else 600
print("NEIGHBOURHOODS (ball = Mesa-like disc, star_only = rays only)"); neighborhoods(n)
print("OPERATIONS"); ops(n)
