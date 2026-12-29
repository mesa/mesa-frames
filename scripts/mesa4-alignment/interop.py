"""What happens when a plain mesa-frames Model is used in Mesa's tools?"""
import stubs, sys, traceback
import polars as pl, mesa, mesa_frames as mf
print("python",sys.version.split()[0],"| mesa",mesa.__version__,mesa.__file__,"| mesa_frames",mf.__file__,"| polars",pl.__version__)
M4 = mesa.__version__.startswith("4")

class Money(mf.AgentSet):
    def __init__(self, model, n=10):
        super().__init__(model); self += pl.DataFrame({"wealth":[1]*n})
    def step(self): self["wealth"] = self["wealth"] + 1
class MM(mf.Model):
    def __init__(self, n=10, seed=None):
        super().__init__(seed); self.sets += Money(self,n); self.total = n
        self.space = mf.Grid(self,[10,10],capacity=1); self.space.place_to_empty(self.sets)
    def step(self): self.sets.do("step"); self.total = int(self.sets["Money"].df["wealth"].sum())

def attempt(label, fn):
    try: print(f"OK    {label}: {fn()!r}")
    except Exception as e: print(f"FAIL  {label}: {type(e).__name__}: {str(e).splitlines()[0][:170]}")

print("isinstance mesa.Model:", isinstance(MM(), mesa.Model))
for a in "agents rng time steps run_for run_until schedule_event stop stopped running run_model scenario states agent_tables observe".split():
    print(f"  has {a:15}", "mesa-frames", hasattr(MM(),a), "| Mesa", hasattr(mesa.Model(),a))

def dc_model():
    m=MM(); dc=mesa.DataCollector(model_reporters={"total":"total"}); dc.collect(m); m.step(); dc.collect(m)
    return dc.get_model_vars_dataframe().to_dict("list")
def dc_agents():
    m=MM(); dc=mesa.DataCollector(agent_reporters={"wealth":"wealth"}); dc.collect(m); return dc.get_agent_vars_dataframe()
attempt("mesa.DataCollector, model reporter", dc_model)
attempt("mesa.DataCollector, agent reporter", dc_agents)

from mesa.discrete_space import OrthogonalMooreGrid
def grid():
    m=MM(); g=OrthogonalMooreGrid((5,5),capacity=1,random=m.random); return g.select_random_empty_cell()
attempt("Mesa grid(random=mf_model.random).select_random_empty_cell", grid)
def agent():
    m=MM(); return mesa.Agent(m)
attempt("mesa.Agent(mf_model)", agent)
if not M4:
    def br():
        class B(MM):
            def __init__(self,n=10,seed=None):
                super().__init__(n,seed); self.datacollector=mesa.DataCollector(model_reporters={"total":"total"})
            def step(self): super().step(); self.datacollector.collect(self)
        kw = {"rng":[1]} if "rng" in __import__("inspect").signature(mesa.batch_run).parameters else {"iterations":1}
        return mesa.batch_run(B,{"n":[5]},max_steps=2,number_processes=1,display_progress=False,**kw)[-1]
    attempt("mesa.batch_run (with a mesa.DataCollector on the model)", br)
else:
    from mesa.experimental.scenarios import RunConfiguration, Scenario, run_scenarios
    attempt("RunConfiguration(mf Model)", lambda: RunConfiguration(MM,until=3))
    attempt("mf Model(scenario=...)", lambda: MM(scenario=Scenario(rng=1)))
    from mesa.experimental.data_collection import Recorder
    attempt("Recorder(mf_model)", lambda: Recorder(MM()))
    from mesa.time import EventGenerator, Schedule
    def ev():
        m=MM(); g=EventGenerator(m,m.step,Schedule(interval=1)); g._start(); return g
    attempt("EventGenerator(mf_model)", ev)
    attempt("mf_model.schedule_event", lambda: MM().schedule_event(print,after=1))
try:
    import solara
except ImportError: print("solara missing: visualization skipped")
else:
    from mesa.visualization import SolaraViz, SpaceRenderer, make_plot_component
    attempt("SpaceRenderer(mf_model)", lambda: SpaceRenderer(MM(),backend="matplotlib"))
    def viz(comps):
        m=MM(); box,rc=solara.render(SolaraViz(m,components=comps),handle_error=False); rc.close(); return "rendered"
    attempt("SolaraViz(mf_model) without components", lambda: viz([]))
    attempt("SolaraViz(mf_model) + line plot", lambda: viz([make_plot_component("total")]))
