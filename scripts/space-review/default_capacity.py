import numpy as np, polars as pl, warnings; warnings.simplefilter("ignore")
from mesa_frames import Model, AgentSet, Grid
class A(AgentSet):
    def __init__(s,m,n): super().__init__(m); s.add(pl.DataFrame({"w":np.arange(n)}))
    def step(s): pass
for cap in (None, 1):
    for name in ("place_to_empty","place_to_available","move_to_empty"):
        m=Model(seed=1); m.sets+=A(m,3); m.space=Grid(m,[5,5],capacity=cap)
        try: getattr(m.space,name)(m.sets); print(cap,name,"ok")
        except Exception as e: print(cap,name,type(e).__name__,e)
    for a in (dict(cell_type="any"),dict(cell_type="any",with_replacement=False),dict(cell_type="empty",respect_capacity=False)):
        try: m.space.sample_cells(3,**a); print(cap,"sample_cells",a,"ok")
        except Exception as e: print(cap,"sample_cells",a,type(e).__name__,e)
    try: m.space.random_pos(3); print(cap,"random_pos ok")
    except Exception as e: print(cap,"random_pos",type(e).__name__,e)
