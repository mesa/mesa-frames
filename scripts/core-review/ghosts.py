"""Dead agents left on the grid in the repo's own Sugarscape example."""
import warnings; warnings.simplefilter("ignore")
from examples.sugarscape_ig.backend_frames.model import Sugarscape, AntsParallel
for run in range(2):
    m = Sugarscape(agent_type=AntsParallel, n_agents=400, width=40, height=40, max_sugar=4, seed=1); m.run(30)
    a = m.sets[0]; on = m.space.agents["agent_id"]
    print("alive", len(a), "| on grid", len(on), "| dead on grid", (~on.is_in(a.index.implode())).sum(), "| total sugar", a.df["sugar"].sum())
