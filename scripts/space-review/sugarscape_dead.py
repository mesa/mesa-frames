import sys, warnings; warnings.simplefilter("ignore")
import mesa_frames, polars as pl; print(mesa_frames.__file__, pl.__version__)
import examples.sugarscape_ig.backend_frames.model as mm, inspect; print(mm.__file__); print(inspect.signature(mm.Sugarscape.__init__)); 
import examples.sugarscape_ig.backend_frames.agents as ag
m=mm.Sugarscape(ag.AntsParallel,n_agents=400,width=40,height=40,seed=42) if "agent_type" in inspect.signature(mm.Sugarscape.__init__).parameters else mm.Sugarscape(400,width=40,height=40,seed=42)
for s in range(1,16):
    m.step()
    if s in (1,2,3,5,10,15): print("step",s,"living",len(m.sets[0]),"in space",len(m.space.agents))
