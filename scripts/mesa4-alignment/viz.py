import stubs, sys, solara, mesa, mesa_frames as mf, polars as pl, ipyvuetify as v
from mesa.visualization import SolaraViz
from mesa.visualization import solara_viz as sv
class A(mf.AgentSet):
    def __init__(s,m): super().__init__(m); s+=pl.DataFrame({"w":[1]*10})
    def step(s): pass
class MM(mf.Model):
    def __init__(s, seed=None): super().__init__(seed); s.sets+=A(s)
def texts(rc):
    out=[]
    for w in rc.find(v.Btn).widgets: out.append(str(w.children))
    for w in rc.find(v.Alert).widgets: out.append("ALERT "+str(w.children)[:200])
    return out
for cls in (mesa.Model, MM):
    m=cls()
    try:
        box,rc=solara.render(SolaraViz(m,components=[]),handle_error=False); print(cls.__name__,"SolaraViz:",len(box.children),texts(rc)); rc.close()
    except Exception as e: print(cls.__name__,"SolaraViz",type(e).__name__,e)
    for name,el in (("ShowSteps",lambda: sv.ShowSteps(m)),("ModelController",lambda: sv.ModelController(solara.reactive(m)))):
        try:
            box,rc=solara.render(el(),handle_error=False); print("  ",cls.__name__,name,"rendered",texts(rc)); rc.close()
        except Exception as e: print("  ",cls.__name__,name,type(e).__name__,e)
