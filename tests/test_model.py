from copy import copy, deepcopy

import numpy as np
import pytest

from mesa_frames import AgentSet, Grid, Model


class People(AgentSet):
    def step(self) -> None:
        self["age"] += 1


class CountingModel(Model):
    def __init__(self, stop_at: float | None = None):
        super().__init__()
        self.times = []
        self.stop_at = stop_at

    def step(self) -> None:
        self.times.append(self.time)
        if self.time == self.stop_at:
            self.stop()


class TestRunning:
    def test_run_for_and_run_until(self):
        model = CountingModel()
        assert model.time == 0.0
        model.run_for(2)
        model.run_until(3)
        assert model.times == [1.0, 2.0, 3.0]
        assert model.time == 3.0

    def test_steps_are_at_whole_numbers(self):
        model = CountingModel()
        for _ in range(5):
            model.run_for(0.5)
        assert model.times == [1.0, 2.0]
        assert model.time == 2.5

    def test_stop(self):
        model = CountingModel(stop_at=2)
        model.run_for(10)
        assert model.stopped
        assert model.time == 2.0
        with pytest.raises(RuntimeError, match="stopped"):
            model.run_for(1)

    def test_calling_step_raises(self):
        with pytest.raises(RuntimeError, match=r"run_for\(1\)"):
            CountingModel().step()

    @pytest.mark.parametrize("end_time", [1, float("inf"), float("nan")])
    def test_impossible_end_time(self, end_time: float):
        model = CountingModel()
        model.run_for(2)
        with pytest.raises(ValueError):
            model.run_until(end_time)

    def test_model_cant_run_itself(self):
        class Nested(Model):
            def step(self) -> None:
                self.run_for(1)

        model = Nested()
        with pytest.raises(RuntimeError, match="already running"):
            model.run_for(1)

    def test_default_step_runs_all_sets(self):
        model = Model()
        people = People(model)
        people.add({"age": [1, 2]})
        model.sets += people
        model.run_for(3)
        assert people["age"].to_list() == [4, 5]


def test_copy_during_a_step():
    class Branching(Model):
        def step(self) -> None:
            self.branch = deepcopy(self)

    model = Branching()
    model.run_for(1)
    model.branch.run_for(1)
    assert (model.time, model.branch.time) == (1, 2)
    with pytest.raises(TypeError, match="deepcopy"):
        copy(model)


def test_rng():
    def draw(rng) -> float:
        return Model(rng=rng).rng.random()

    assert draw(1) == draw(np.int64(1)) == np.random.default_rng(1).random()
    assert draw(1) != draw(2)
    assert draw(None) != draw(None)
    generator = np.random.default_rng(1)
    assert draw(generator) == draw(generator) == draw(1)


def test_deepcopy_is_independent():
    model = Model(rng=1)
    people = People(model)
    people.add({"age": [1, 2]})
    model.sets += people
    model.space = Grid(model, [2, 2])
    model.space.place_agents(people, [[0, 0], [1, 1]])
    other = deepcopy(model)
    other.run_for(1)
    other.sets["People"].remove([1])
    assert other.sets["People"].model is other.space.model is other
    assert len(other.space.agents) == 1
    assert people["age"].to_list() == [1, 2]
    assert len(model.space.agents) == 2
    assert model.time == 0
