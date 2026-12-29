"""Does the documented `self[ids, col] += values` add each value to the right agent?"""
import polars as pl, warnings
from mesa_frames import AgentSet, Model
class A(AgentSet):
    def step(self): pass
def fresh(n=6):
    m=Model(1); s=A(m); s+=pl.DataFrame({"wealth":[1,2,3,4,5,6]}); m.sets+=s; return m.sets["A"]
def test(label, op, order):
    s=fresh(); ids=s.df["unique_id"]
    inc=pl.DataFrame({"unique_id":[ids[i] for i in order],"len":[10*(i+1) for i in order]}, schema={"unique_id":pl.UInt64,"len":pl.Int64})
    try: op(s,inc)
    except Exception as e: print(label,order,"->",type(e).__name__,str(e)[:300]); return
    base=0 if label in("assign","set_") else 1
    exp=[(i+1)*base+10*(i+1) if i in order else i+1 for i in range(6)]
    got=s.df["wealth"].to_list(); print(f"{label:34} order={order} expected={exp} got={got}", "OK" if got==exp else "WRONG")
def df_mask(s,i): s[i,"wealth"] += i["len"]
def ser_mask(s,i): s[i["unique_id"],"wealth"] += i["len"]
def assign(s,i): s[i["unique_id"],"wealth"] = i["len"]
def set_(s,i): s.set("wealth", i["len"], mask=i)
def set_expr(s,i): s.set(attr_names="wealth", values=pl.col("wealth")+i["len"], mask=i)
for order in ([0,1,2],[3,0,4],[5,4,3,2,1,0]):
    for f in (df_mask,ser_mask,assign,set_,set_expr): test(f.__name__,f,order)
print("--- duplicates, reads, masks")
def t(label,f):
    s=fresh(); 
    try: r=f(s,s.df["unique_id"]); print(label,"->",r, s.df["wealth"].to_list())
    except Exception as e: print(label,"->",type(e).__name__,str(e)[:250])
t("read s[ids[3,0],'wealth'] (expect 4,1)", lambda s,i: s[i.gather([3,0]),"wealth"].to_list())
t("read dup ids [0,0] (expect 1,1)", lambda s,i: s[i.gather([0,0]),"wealth"].to_list())
def dup(s,i): s[i.gather([0,0]),"wealth"]+=1
t("dup ids += 1 (numpy: +1; naive user: +2)",dup)
def boolm(s,i): s[s.wealth>4,"wealth"]=pl.Series([50,60])
t("bool mask = Series (expect 50,60 at end)",boolm)
def expr(s,i): s[pl.col("wealth")>4,"wealth"]=0
t("expr mask = 0",expr)
def exprv(s,i): s["wealth"]=pl.col("wealth")*2
t("s['wealth']=expr",exprv)
def exprm(s,i): s[pl.col("wealth")>4,"wealth"]=pl.col("wealth")*2
t("masked = expr",exprm)
def typ(s,i): s["wealht"]=1
t("typo column",typ)
def unk(s,i): s[12345,"wealth"]=9
t("unknown id",unk)
def npv(s,i): s["wealth"]=__import__("numpy").arange(6)
t("numpy value",npv)
def new(s,i): s[i.gather([1]),"flag"]=True; return s.df["flag"].to_list()
t("new col on a subset",new)
def wl(s,i): s[i.gather([1,2]),"wealth"]=[7,8]
t("list value",wl)
def wl(s,i): s[i.gather([1,2]),"wealth"]=[7,8,9]
t("list value wrong length",wl)
def short(s,i): s["wealth"]=pl.Series([1,2])
t("series wrong length",short)
t("s.wealht", lambda s,i: s.wealht)
t("len/active", lambda s,i: (s.select(s.wealth>100), len(s.active_agents))[1])
def none(s,i): s.select(s.wealth>100); s["active","wealth"]-=1
t("no active, -=1 (expect unchanged)",none)
