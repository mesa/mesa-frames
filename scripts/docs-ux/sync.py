"""Is the Boltzmann difference real? Same rule, pure NumPy, sequential vs synchronous, 1000 agents."""
import numpy as np
def run(sync,seed,T,n=1000):
    r=np.random.default_rng(seed); w=np.ones(n,int)
    for _ in range(T):
        if sync:
            g=np.flatnonzero(w>0); rec=r.integers(n,size=len(g)); w[g]-=1; np.add.at(w,rec,1)
        else:
            for i in r.permutation(n):
                if w[i]>0: w[i]-=1; w[r.integers(n)]+=1
    x=np.sort(w); gini=2*(np.arange(1,n+1)*x).sum()/(n*x.sum())-(n+1)/n
    return (w==0).mean(), gini
for T in (200,2000):
    for sync in (False,True):
        a=np.array([run(sync,s,T) for s in range(5)]); print("steps",T,"synchronous" if sync else "sequential ","share with zero wealth %.3f"%a[:,0].mean(),"gini %.3f"%a[:,1].mean(),flush=True)
