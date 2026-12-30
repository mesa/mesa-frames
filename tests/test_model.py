import polars as pl
import pytest

from mesa_frames import AgentSet, AgentSetRegistry, Grid, Model


class CustomModel(Model):
    def __init__(self):
        super().__init__()
        self.custom_step_count = 0

    def step(self):
        self.custom_step_count += 2


class ExampleAgentSet(AgentSet):
    def __init__(self, model: Model):
        super().__init__(model)
        self["wealth"] = pl.Series("wealth", [1, 2, 3])

    def step(self) -> None:
        self["wealth"] += 1


class Test_Model:
    def test_steps(self):
        model = Model()

        assert model.steps == 0

        model.step()
        assert model.steps == 1

        model.step()
        assert model.steps == 2

    def test_user_defined_step(self):
        model = CustomModel()

        assert model.steps == 0
        assert model.custom_step_count == 0

        model.step()
        assert model.steps == 1
        assert model.custom_step_count == 2

        model.step()
        assert model.steps == 2
        assert model.custom_step_count == 4

    def test_default_step_calls_agent_sets(self):
        model = Model()
        agents = ExampleAgentSet(model)
        model.sets.add(agents)

        model.step()

        assert agents["wealth"].to_list() == [2, 3, 4]

        model.step()

        assert agents["wealth"].to_list() == [3, 4, 5]

    def test_space_not_set(self):
        model = Model()

        with pytest.raises(ValueError, match="You haven't set the space"):
            model.space

    def test_space_set_and_get(self):
        model = Model()
        space = Grid(model, dimensions=[3, 3])

        model.space = space

        assert model.space is space

    def test_sets_default(self):
        model = Model()

        assert isinstance(model.sets, AgentSetRegistry)
        assert len(model.sets) == 0
        assert model.sets.model is model

    def test_sets_set_and_get(self):
        model = Model()
        registry = AgentSetRegistry(model)

        model.sets = registry

        assert model.sets is registry

    def test_sets_wrong_type(self):
        model = Model()

        with pytest.raises(TypeError, match="sets must be an instance"):
            model.sets = "not a registry"
