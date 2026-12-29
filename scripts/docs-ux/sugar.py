import sys; sys.path.insert(0,"<review>/src/docs-ux")
from examples.sugarscape_ig.backend_frames import model as f
from examples.sugarscape_ig.backend_mesa import model as m
import statistics as st
F=[];M=[]
for s in range(12):
    F.append(float(f.simulate(agents=400,steps=60,width=40,height=40,seed=s).datacollector.data["model"]["agents_alive"][-1]))
    d=m.simulate(agents=400,steps=60,width=40,height=40,seed=s).datacollector.get_model_vars_dataframe(); M.append(float(d["agents_alive"].iloc[-1]))
print("alive after 60 steps, 400 agents, 12 seeds: frames %.1f (sd %.1f) mesa %.1f (sd %.1f)"%(st.mean(F),st.stdev(F),st.mean(M),st.stdev(M)))
