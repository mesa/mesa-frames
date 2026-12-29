"""Read the data points out of the published benchmark SVGs (gridlines give the scale)."""
import re
for n,ystep in (('boltzmann',2.5),('sugarscape',50)):
    t=open(f'../../src/docs-ux/docs/general/plots/benchmarks/{n}_runtime_light.svg',encoding='utf8').read()
    P=[[(float(a),float(b)) for a,b in re.findall(r'[ML] ([\d.]+) ([\d.]+)',d)] for d in re.findall(r'<path d="([^"]+)"',t)]
    gx=sorted({p[0][0] for p in P if len(p)==2 and p[0][0]==p[1][0] and abs(p[0][1]-p[1][1])>200})
    gy=sorted({p[0][1] for p in P if len(p)==2 and p[0][1]==p[1][1] and abs(p[0][0]-p[1][0])>400},reverse=True)
    gx=[g for g in gx if g>72.8 or n!='boltzmann'][-7:] ; L=[p for p in P if len(p)==7 and len({q[0] for q in p})==7]
    print(n,'x-grid',gx,'y-grid',gy)
    gy=[g for g in gy if g<363.6]
    fy=lambda y:(gy[0]-y)/(gy[0]-gy[1])*ystep; fx=lambda x:(x-gx[0])/(gx[1]-gx[0])*50000
    for l in L[:2]: print('  ',[(round(fx(x)),round(fy(y),2)) for x,y in l])
    if len(L)>1: print('   mesa/frames',[round(fy(a[1])/fy(b[1]),1) for a,b in zip(*L[:2])])
