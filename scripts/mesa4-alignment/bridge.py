"""Prototype: mesa-frames AgentSets hosted by a real Mesa 4 Model. Needs only model.rng in mesa-frames (4-line patch)."""
import stubs, sys, warnings
import mesa, polars as pl, pyarrow as pa, mesa_frames as mf
from mesa.experimental.data_collection import Recorder, ParquetRecorder
from mesa.experimental.data_collection.state import BaseState
from mesa.experimental.scenarios import RunConfiguration, Scenario, run_scenarios

class FrameState(BaseState):
    """A Mesa state that hands a recorder the columns of a Polars-backed AgentSet."""
    reserved_names = BaseState.reserved_names | {"unique_id"}
    def __init__(self, name, agentset, fields):
        super().__init__(name, fields=["uid", *fields], schema=None); self.agentset, self.fields_ = agentset, fields
    def _collect_columns(self):
        df = self.agentset.df
        return {"uid": df["unique_id"].cast(pl.String).to_arrow(), **{f: df[f].to_arrow() for f in self.fields_}}

class FrameModel(mesa.Model):
    def __init__(self, *, rng=None, scenario=Scenario):
        super().__init__(rng=rng, scenario=scenario)
        self._sets = mf.AgentSetRegistry(self); self._space = None
    sets = property(lambda s: s._sets, lambda s, v: setattr(s, "_sets", v))
    space = property(lambda s: s._space, lambda s, v: setattr(s, "_space", v))

class Money(mf.AgentSet):
    def __init__(self, model, n):
        super().__init__(model); self += pl.DataFrame({"wealth": pl.Series([1]*n, dtype=pl.Int64)})
    def step(self):
        givers = self.df.filter(pl.col("wealth") > 0)["unique_id"]
        who = self.random.integers(0, len(self), len(givers))
        got = pl.DataFrame({"unique_id": self.index[who]}).group_by("unique_id").len()
        self.df = (self.df.join(got, on="unique_id", how="left", maintain_order="left")
            .with_columns(wealth=pl.col("wealth") - (pl.col("wealth") > 0).cast(pl.Int64) + pl.col("len").fill_null(0).cast(pl.Int64)).drop("len"))

class City(Scenario):
    n: int = 100

class MoneyModel(FrameModel):
    def __init__(self, *, rng=None, scenario=City):
        super().__init__(rng=rng, scenario=scenario)
        self.sets += Money(self, self.scenario.n)
        self.space = mf.Grid(self, [20, 20], capacity=1); self.space.place_to_empty(self.sets)
        self.data_recorder = Recorder(self)
        self.data_recorder.record(self.states.track_model("model", ["total", "poor"]))
        st = FrameState("agents", self.sets["Money"], ["wealth"]); self.states.add_state(st)
        self.data_recorder.record(st, interval=5)
        self.schedule_event(self.tax, at=2.5)
    total = property(lambda s: int(s.sets["Money"].df["wealth"].sum()))
    poor = property(lambda s: int((s.sets["Money"].df["wealth"] == 0).sum()))
    def tax(self): self.taxed_at = self.time
    def step(self): self.sets.do("step")

print("mesa", mesa.__version__, "| python", sys.version.split()[0], "| polars", pl.__version__)
m = MoneyModel(rng=42); m.run_for(10); m.stop()
print("time", m.time, "event ran at", m.taxed_at, "total", m.total, "placed", len(m.space.agents))
print(m.data_recorder.datasets["model"].to_pandas().tail(2))
t = m.data_recorder.datasets["agents"].to_arrow(); print(t.schema, t.num_rows)
m2 = MoneyModel(rng=42); m2.run_for(10); print("same seed, same result:", m2.sets["Money"].df.equals(m.sets["Money"].df))
sc = [City(rng=1, n=50), City(rng=2, n=200)]
store = run_scenarios(sc, RunConfiguration(MoneyModel, until=5, outcomes="model"))
print("sweep:", len(store.succeeded()), "succeeded,", len(store.failed()), "failed")
for r in store.succeeded(): print(store.retrieve_output(r)["model"].tail(1).to_dict("records"))
try:
    import solara; from mesa.visualization import solara_viz as sv
    m3 = MoneyModel(rng=1); box, rc = solara.render(sv.ModelController(solara.reactive(m3), play_interval=solara.reactive(100), render_interval=solara.reactive(1)), handle_error=False)
    import ipyvuetify as v
    step = [b for b in rc.find(v.Btn).widgets if "Step" in str(b.children)][0]; step.click(); print("SolaraViz Step button -> time", m3.time, "total", m3.total); rc.close()
except ImportError: print("solara missing")
