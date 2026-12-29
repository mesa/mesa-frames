"""Which functions of _grid_fastpath.py are reachable from the names Grid uses?"""
import ast,sys
src=open(sys.argv[1],encoding="utf-8").read(); T=ast.parse(src); defs={}
for n in ast.walk(T):
    if isinstance(n,ast.FunctionDef): defs.setdefault(n.name,n)
grid=ast.parse(open(sys.argv[2],encoding="utf-8").read())
use=lambda t:{x.id for x in ast.walk(t) if isinstance(x,ast.Name)}|{x.attr for x in ast.walk(t) if isinstance(x,ast.Attribute)}
todo=[d for d in defs if d in use(grid) or d.startswith("__") or d in("_numba_enabled","_numba_cache_enabled","_prange")]; seen=set()
while todo:
    f=todo.pop()
    if f in seen: continue
    seen.add(f); todo+=[d for d in defs if d in use(defs[f])-{f}]
size=lambda n:n.end_lineno-n.lineno+1
dead=[d for d in defs if d not in seen]
print("total lines",src.count("\n"),"| unreachable functions",len(dead),"lines",sum(size(defs[d]) for d in dead)); [print("  ",d,size(defs[d])) for d in dead]
