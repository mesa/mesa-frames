"""Can the Mesa core examples be expressed? Conway, Schelling, Virus on Network (own edge table)."""
import polars as pl, warnings; warnings.simplefilter("ignore")
from mesa_frames import AgentSet, Grid, Model
XY=["dim_0","dim_1"]
class Cells(AgentSet):
    def step(self):
        nb=self.space.get_neighborhood(radius=1,agents=self.df["unique_id"])
        alive=self.space.agents.join(self.df,left_on="agent_id",right_on="unique_id").filter(pl.col("alive")==1).select(XY)
        k=nb.join(alive,on=XY).group_by("dim_0_center","dim_1_center").len()
        pos=self.pos.join(k,left_on=XY,right_on=["dim_0_center","dim_1_center"],how="left")
        d=self.df.join(pos,on="unique_id",maintain_order="left").with_columns(pl.col("len").fill_null(0))
        self["alive"]=d.select((((pl.col("len")==3)|((pl.col("alive")==1)&(pl.col("len")==2)))).cast(pl.Int64).alias("alive"))["alive"]
def conway(torus,n=8):
    m=Model(1); m.space=Grid(m,(n,n),torus=torus,capacity=1); c=[(x,y) for x in range(n) for y in range(n)]
    s=Cells(m); s+=pl.DataFrame({"alive":[int(p in {(3,2),(3,3),(3,4)}) for p in c]}); m.sets+=s; m.space.place_agents(s,c); s.step()
    p=s.pos.join(s.df,on="unique_id").filter(pl.col("alive")==1); return sorted(p.select(XY).rows())
print("Conway blinker, expected [(2, 3), (3, 3), (4, 3)]"); print("  torus=False",conway(False)); print("  torus=True ",conway(True))

class People(AgentSet):
    def step(self):
        nb=self.space.get_neighborhood(radius=1,agents=self.df["unique_id"])
        occ=self.space.agents.join(self.df,left_on="agent_id",right_on="unique_id")
        k=nb.join(occ.select(*XY,other="kind"),on=XY)
        me=self.pos.join(self.df,on="unique_id")
        h=me.join(k,left_on=XY,right_on=["dim_0_center","dim_1_center"]).group_by("unique_id").agg(share=(pl.col("other")==pl.col("kind")).mean())
        un=h.filter(pl.col("share")<0.4)["unique_id"]; self.unhappy=len(un)
        n=min(len(un),self.space.empty_cells.height)  # move_to_empty asserts if there are more movers than empty cells
        if n: self.space.move_to_empty(un.sample(n,seed=int(self.random.integers(2**31))))
m=Model(1); m.space=Grid(m,(20,20),capacity=1); s=People(m); s+=pl.DataFrame({"kind":[i%2 for i in range(320)]}); m.sets+=s; m.space.place_to_empty(m.sets); u=[]
for _ in range(25): m.sets.do("step"); u.append(m.sets["People"].unhappy)
print("Schelling unhappy per step",u[::3]," max per cell",m.space.agents.group_by(XY).len()["len"].max())

class Nodes(AgentSet):
    def step(self):
        E=self.model.edges; inf=self.df.filter(pl.col("state")=="I")["unique_id"]
        k=E.filter(pl.col("src").is_in(inf.implode())).group_by("dst").len()
        d=self.df.join(k,left_on="unique_id",right_on="dst",how="left",maintain_order="left").with_columns(pl.col("len").fill_null(0),u=pl.Series(self.random.random(len(self))))
        self["state"]=d.select(pl.when((pl.col("state")=="S")&(pl.col("u")<1-0.6**pl.col("len"))).then(pl.lit("I")).otherwise(pl.col("state")).alias("state"))["state"]
m=Model(1); s=Nodes(m); s+=pl.DataFrame({"state":["I"]+["S"]*99}); m.sets+=s; s=m.sets["Nodes"]; i=s.df["unique_id"]
m.edges=pl.DataFrame({"src":i,"dst":i.shift(-1).fill_null(i[0])}); m.edges=pl.concat([m.edges,m.edges.select(src="dst",dst="src")]); c=[]
for _ in range(20): m.sets.do("step"); c.append((s.df["state"]=="I").sum())
print("Virus on ring network, infected:",c)
