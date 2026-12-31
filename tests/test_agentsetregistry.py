from copy import deepcopy

from copy import deepcopy

import polars as pl
import pytest

from mesa_frames import AgentSet, AgentSetRegistry, Grid, Model


class ExampleAgentSetA(AgentSet):
    def __init__(self, model: Model):
        super().__init__(model)
        self["wealth"] = pl.Series("wealth", [1, 2, 3, 4])
        self["age"] = pl.Series("age", [10, 20, 30, 40])

    def add_wealth(self, amount: int) -> None:
        self["wealth"] += amount

    def step(self) -> None:
        self.add_wealth(1)

    def count(self) -> int:
        return len(self)


class ExampleAgentSetB(AgentSet):
    def __init__(self, model: Model):
        super().__init__(model)
        self["wealth"] = pl.Series("wealth", [10, 20, 30, 40])
        self["age"] = pl.Series("age", [11, 22, 33, 44])

    def add_wealth(self, amount: int) -> None:
        self["wealth"] += amount

    def step(self) -> None:
        self.add_wealth(2)

    def count(self) -> int:
        return len(self)


@pytest.fixture
def fix_model() -> Model:
    return Model()


@pytest.fixture
def fix_set_a(fix_model: Model) -> ExampleAgentSetA:
    return ExampleAgentSetA(fix_model)


@pytest.fixture
def fix_set_b(fix_model: Model) -> ExampleAgentSetB:
    return ExampleAgentSetB(fix_model)


@pytest.fixture
def fix_registry_with_two(
    fix_model: Model, fix_set_a: ExampleAgentSetA, fix_set_b: ExampleAgentSetB
) -> AgentSetRegistry:
    reg = AgentSetRegistry(fix_model)
    reg.add([fix_set_a, fix_set_b])
    return reg


class TestAgentSetRegistry:
    # Dunder: __init__
    def test__init__(self):
        model = Model()
        reg = AgentSetRegistry(model)
        assert reg.model is model
        assert len(reg) == 0
        assert reg.ids.len() == 0

    # Public: add
    def test_add(self, fix_model: Model) -> None:
        reg = AgentSetRegistry(fix_model)
        a1 = ExampleAgentSetA(fix_model)
        a2 = ExampleAgentSetA(fix_model)
        # Add single
        reg.add(a1)
        assert len(reg) == 1
        assert a1 in reg
        # Add list; second should be auto-renamed with suffix
        reg.add([a2])
        assert len(reg) == 2
        names = [s.name for s in reg]
        assert names[0] == "ExampleAgentSetA"
        assert names[1] in ("ExampleAgentSetA_1", "ExampleAgentSetA_2")
        # ids concatenated
        assert reg.ids.len() == len(a1) + len(a2)
        # Duplicate instance rejected
        with pytest.raises(ValueError, match="already present in the AgentSetRegistry"):
            reg.add([a1])
        with pytest.raises(ValueError, match="already present"):
            reg.add([ExampleAgentSetB(fix_model), a2])
        assert len(reg) == 2  # Nothing is added if one of them can't be
        with pytest.raises(ValueError, match="as in a copy"):
            reg.add(deepcopy(a1))
        with pytest.raises(ValueError, match="another model"):
            reg.add(ExampleAgentSetB(Model()))

    def test_add_empty_agentset(self, fix_model: Model) -> None:
        # An AgentSet without agents has no unique_id column yet; it must still
        # be possible to register it (for example in ``Model.__init__``).
        class EmptyAgentSet(AgentSet):
            def step(self) -> None:
                pass

        reg = AgentSetRegistry(fix_model)
        empty = EmptyAgentSet(fix_model)
        reg.add(empty)
        assert len(reg) == 1
        assert empty in reg
        assert reg.ids.len() == 0
        # Registering a populated set next to the empty one keeps only its ids
        populated = EmptyAgentSet(fix_model, name="populated")
        populated.add({"wealth": [1, 2, 3]})
        reg.add(populated)
        assert reg.ids.len() == len(populated) == 3
        # Removing the populated set rebuilds the ids with the empty set left
        reg.remove(populated)
        assert len(reg) == 1
        assert reg.ids.len() == 0

    # Public: contains
    def test_contains(self, fix_registry_with_two: AgentSetRegistry) -> None:
        reg = fix_registry_with_two
        a_name = next(iter(reg)).name
        # Single instance
        assert reg.contains(reg[0]) is True
        # Single type
        assert reg.contains(ExampleAgentSetA) is True
        # Single name
        assert reg.contains(a_name) is True
        # Iterable: instances
        assert reg.contains([reg[0], reg[1]]).to_list() == [True, True]
        # Iterable: types
        types_result = reg.contains([ExampleAgentSetA, ExampleAgentSetB])
        assert types_result.dtype == pl.Boolean
        assert types_result.to_list() == [True, True]
        # Iterable: names
        names = [s.name for s in reg]
        assert reg.contains(names).to_list() == [True, True]
        # An answer per item
        other = ExampleAgentSetA(reg.model)
        assert reg.contains([other, reg[1]]).to_list() == [False, True]
        assert reg.contains([]).to_list() == []

    # Public: do
    def test_do(self, fix_registry_with_two: AgentSetRegistry) -> None:
        reg = fix_registry_with_two
        # Inplace operation across both sets
        reg.do("add_wealth", 5)
        assert reg[0]["wealth"].to_list() == [6, 7, 8, 9]
        assert reg[1]["wealth"].to_list() == [15, 25, 35, 45]
        assert reg.do("count", return_results=True) == {s.name: 4 for s in reg}
        reg.do("add_wealth", 1, sets=ExampleAgentSetA)
        assert reg[0]["wealth"].to_list() == [7, 8, 9, 10]
        assert reg[1]["wealth"].to_list() == [15, 25, 35, 45]
        with pytest.raises(KeyError, match="'Typo' not found"):
            reg.do("step", sets="Typo")

    def test_set_can_remove_itself_during_do(self, fix_model: Model) -> None:
        class Leaving(ExampleAgentSetA):
            def step(self) -> None:
                self.model.sets.remove(self)

        fix_model.sets.add([Leaving(fix_model), ExampleAgentSetB(fix_model)])
        fix_model.sets.do("step")
        assert list(fix_model.sets.keys()) == ["ExampleAgentSetB"]

    def test_set_can_remove_another_set_during_do(self, fix_model: Model) -> None:
        class Before(ExampleAgentSetB):
            pass

        class Removing(ExampleAgentSetA):
            def step(self) -> None:
                self.model.sets.remove([Before, After])

        class After(ExampleAgentSetB):
            pass

        before, after = Before(fix_model), After(fix_model)
        fix_model.sets.add([before, Removing(fix_model), after])
        results = fix_model.sets.do("step", return_results=True)
        assert list(results) == ["Before", "Removing"]
        assert before["wealth"].to_list() == [12, 22, 32, 42]
        assert after["wealth"].to_list() == [10, 20, 30, 40]  # It had no step

    # Public: get
    def test_get(self, fix_registry_with_two: AgentSetRegistry) -> None:
        reg = fix_registry_with_two
        # By index
        assert isinstance(reg.get(0), AgentSet)
        # By name
        name = reg[0].name
        assert reg.get(name) is reg[0]
        # By type returns list
        aset_list = reg.get(ExampleAgentSetA)
        assert isinstance(aset_list, list) and all(
            isinstance(s, ExampleAgentSetA) for s in aset_list
        )
        # Missing returns default None
        assert reg.get(9999) is None
        # Out-of-range index handled without raising
        assert reg.get(10) is None

    # Public: remove
    def test_remove(self, fix_registry_with_two: AgentSetRegistry) -> None:
        reg = fix_registry_with_two
        total_ids = reg.ids.len()
        # By instance
        reg.remove(reg[0])
        assert len(reg) == 1
        # By type
        reg.add(ExampleAgentSetA(reg.model))
        assert len(reg.get(ExampleAgentSetA)) == 1
        reg.remove(ExampleAgentSetA)
        assert all(not isinstance(s, ExampleAgentSetA) for s in reg)
        with pytest.raises(KeyError):
            reg.remove("nonexistent")
        with pytest.raises(TypeError):
            reg.remove(None)
        # ids recomputed and not equal to previous total
        assert reg.ids.len() != total_ids

    def test_remove_clears_space(self, fix_model: Model) -> None:
        reg = fix_model.sets
        aset_a = ExampleAgentSetA(fix_model)
        aset_b = ExampleAgentSetB(fix_model)
        reg.add([aset_a, aset_b])
        space = Grid(fix_model, dimensions=[2, 2], capacity=2)
        fix_model.space = space
        ids_to_place = list(aset_a["unique_id"][:2]) + list(aset_b["unique_id"][:2])
        space.place_agents(
            ids_to_place,
            pos=[[0, 0], [0, 1], [1, 0], [1, 1]],
        )

        reg.remove(aset_a)

        remaining_ids = space.agents["agent_id"]
        assert len(remaining_ids) == 2
        assert not remaining_ids.is_in(aset_a["unique_id"]).any()
        assert remaining_ids.is_in(aset_b["unique_id"]).all()

    # Dunder: __iter__
    def test__iter__(self, fix_registry_with_two: AgentSetRegistry) -> None:
        reg = fix_registry_with_two
        it = list(iter(reg))
        assert it[0] is reg[0]
        assert all(isinstance(s, AgentSet) for s in it)

    # Dunder: __len__
    def test__len__(self, fix_registry_with_two: AgentSetRegistry) -> None:
        reg = fix_registry_with_two
        assert len(reg) == 2

    # Dunder: __repr__
    def test__repr__(self, fix_registry_with_two: AgentSetRegistry) -> None:
        reg = fix_registry_with_two
        repr(reg)

    # Dunder: __str__
    def test__str__(self, fix_registry_with_two: AgentSetRegistry) -> None:
        reg = fix_registry_with_two
        str(reg)

    # Dunder: __reversed__
    def test__reversed__(self, fix_registry_with_two: AgentSetRegistry) -> None:
        reg = fix_registry_with_two
        list(reversed(reg))

    # Public: keys
    def test_keys(self, fix_registry_with_two: AgentSetRegistry) -> None:
        reg = fix_registry_with_two
        # keys by name
        names = list(reg.keys())
        assert names == [s.name for s in reg]
        assert list(reg.items()) == [(s.name, s) for s in reg]

    # Public: values
    def test_values(self, fix_registry_with_two: AgentSetRegistry) -> None:
        reg = fix_registry_with_two
        assert list(reg.values())[0] is reg[0]

    # Public: discard
    def test_discard(self, fix_registry_with_two: AgentSetRegistry) -> None:
        reg = fix_registry_with_two
        original_len = len(reg)
        # Missing selector ignored without error
        reg.discard("missing_name")
        assert len(reg) == original_len
        # Remove by instance
        reg.discard(reg[0])
        assert len(reg) == original_len - 1
        reg.discard(["missing_name", reg[0]])
        assert len(reg) == original_len - 2

    def test_add_agents_through_registry(self, fix_registry_with_two) -> None:
        reg = fix_registry_with_two
        reg["ExampleAgentSetA"] += {"wealth": [5], "age": [50]}
        assert len(reg[0]) == 5
        with pytest.raises(TypeError):
            reg[0] = reg[1]

    # Public: ids (property)
    def test_ids(self, fix_registry_with_two: AgentSetRegistry) -> None:
        reg = fix_registry_with_two
        assert isinstance(reg.ids, pl.Series)
        before = reg.ids.len()
        reg.remove(reg[0])
        assert reg.ids.len() < before
        # Changes made through a set itself show up as well
        ids = reg[0]["unique_id"]
        reg[0].remove(ids[:1])
        assert reg.ids.to_list() == ids[1:].to_list()

    # Dunder: __getitem__
    def test__getitem__(self, fix_registry_with_two: AgentSetRegistry) -> None:
        reg = fix_registry_with_two
        # By index
        assert reg[0] is next(iter(reg))
        # By name
        name0 = reg[0].name
        assert reg[name0] is reg[0]
        # By type
        lst = reg[ExampleAgentSetA]
        assert isinstance(lst, list) and all(
            isinstance(s, ExampleAgentSetA) for s in lst
        )
        # Missing name raises KeyError
        with pytest.raises(KeyError):
            _ = reg["missing"]

    # Dunder: __contains__ (membership)
    def test__contains__(self, fix_registry_with_two: AgentSetRegistry) -> None:
        reg = fix_registry_with_two
        assert reg[0] in reg
        new_set = ExampleAgentSetA(reg.model)
        assert new_set not in reg

    # Dunder: __iadd__
    def test__iadd__(self, fix_model: Model) -> None:
        reg = AgentSetRegistry(fix_model)
        a1 = ExampleAgentSetA(fix_model)
        a2 = ExampleAgentSetB(fix_model)
        reg += a1
        assert len(reg) == 1
        reg += [a2]
        assert len(reg) == 2
        assert reg.contains([a1, a2]).all()

    # Dunder: __isub__
    def test__isub__(self, fix_model: Model) -> None:
        reg = AgentSetRegistry(fix_model)
        a1 = ExampleAgentSetA(fix_model)
        a2 = ExampleAgentSetB(fix_model)
        reg.add([a1, a2])
        reg -= a1
        assert len(reg) == 1 and a1 not in reg
        reg -= [a2]
        assert len(reg) == 0
