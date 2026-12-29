from copy import copy, deepcopy

import polars as pl
import pytest
from numpy.random import Generator

from mesa_frames import AgentSet, Grid, Model


class ExampleAgentSet(AgentSet):
    def __init__(self, model: Model):
        super().__init__(model)
        self.starting_wealth = pl.Series("wealth", [1, 2, 3, 4])

    def add_wealth(self, amount: int) -> None:
        self["wealth"] += amount

    def step(self) -> None:
        self.add_wealth(1)


class ExampleAgentSetNoWealth(AgentSet):
    def __init__(self, model: Model):
        super().__init__(model)
        self.starting_income = pl.Series("income", [1000, 2000, 3000, 4000])

    def add_income(self, amount: int) -> None:
        self["income"] += amount

    def step(self) -> None:
        self.add_income(100)


@pytest.fixture
def fix1_AgentSet() -> ExampleAgentSet:
    model = Model()
    agents = ExampleAgentSet(model)
    agents["wealth"] = agents.starting_wealth
    agents["age"] = [10, 20, 30, 40]
    model.sets.add(agents)
    return agents


@pytest.fixture
def fix2_AgentSet() -> ExampleAgentSet:
    model = Model()
    agents = ExampleAgentSet(model)
    agents["wealth"] = agents.starting_wealth + 10
    agents["age"] = [100, 200, 300, 400]

    model.sets.add(agents)
    space = Grid(model, dimensions=[3, 3], capacity=2)
    model.space = space
    space.place_agents(agents=agents["unique_id"][[0, 1]], pos=[[2, 1], [1, 2]])
    return agents


@pytest.fixture
def fix3_AgentSet() -> ExampleAgentSet:
    model = Model()
    agents = ExampleAgentSet(model)
    agents["wealth"] = agents.starting_wealth + 7
    agents["age"] = [12, 13, 14, 116]
    return agents


@pytest.fixture
def fix1_AgentSet_with_pos(
    fix1_AgentSet: ExampleAgentSet,
) -> ExampleAgentSet:
    space = Grid(fix1_AgentSet.model, dimensions=[3, 3], capacity=2)
    fix1_AgentSet.model.space = space
    space.place_agents(agents=fix1_AgentSet["unique_id"][[0, 1]], pos=[[0, 0], [1, 1]])
    return fix1_AgentSet


@pytest.fixture
def fix1_AgentSet_no_wealth() -> ExampleAgentSetNoWealth:
    model = Model()
    agents = ExampleAgentSetNoWealth(model)
    agents["income"] = agents.starting_income
    agents["age"] = [1, 2, 3, 4]
    model.sets.add(agents)
    return agents


class Test_AgentSet:
    def test__init__(self):
        model = Model()
        agents = ExampleAgentSet(model)
        agents.add({"age": [0, 1, 2, 3]})
        assert agents.model == model
        assert isinstance(agents.df, pl.DataFrame)
        assert agents.df["age"].to_list() == [0, 1, 2, 3]
        assert agents.active_agents.equals(agents.df)
        assert isinstance(agents.random, Generator)
        assert agents.starting_wealth.to_list() == [1, 2, 3, 4]

    def test_add_preserves_selection(self):
        agents = ExampleAgentSet(Model())
        agents.add({"age": [10, 20]})
        agents.select(agents["age"] > 10)
        result = agents.add({"age": [30, 40]}, inplace=False)

        assert result.active_agents["age"].to_list() == [20, 30, 40]
        assert agents.active_agents["age"].to_list() == [20]

    def test_add(
        self,
        fix1_AgentSet: ExampleAgentSet,
    ):
        agents = fix1_AgentSet

        # Test with a pl.Dataframe
        result = agents.add(
            pl.DataFrame({"wealth": [5, 6], "age": [50, 60]}), inplace=False
        )
        assert result.df["wealth"].to_list() == [1, 2, 3, 4, 5, 6]
        assert result.df["age"].to_list() == [10, 20, 30, 40, 50, 60]

        # Test with a list (Sequence[Any])
        result = agents.add([5, 10], inplace=False)
        assert result.df["wealth"].to_list() == [1, 2, 3, 4, 5]
        assert result.df["age"].to_list() == [10, 20, 30, 40, 10]

        # Test with a dict[str, Any]
        agents.add({"wealth": [5, 6], "age": [50, 60]})
        assert agents.df["wealth"].to_list() == [1, 2, 3, 4, 5, 6]
        assert agents.df["age"].to_list() == [10, 20, 30, 40, 50, 60]

        # Test ValueError for dictionary with unique_id key (Line 131)
        with pytest.raises(
            ValueError, match="Dictionary should not have a unique_id key"
        ):
            agents.add({"wealth": [7], "age": [70], "unique_id": [999]})

        # Test ValueError for sequence length mismatch (Line 138)
        with pytest.raises(
            ValueError, match="Length of data .* must match the number of columns"
        ):
            agents.add([10])  # Only one value but agents has 2 columns (wealth, age)

        # Test with wrong sequence length
        with pytest.raises(
            ValueError, match="Length of data .* must match the number of columns"
        ):
            agents.add([10, 20, 30])  # Three values but agents has 2 columns

        # Test adding sequence to empty AgentSet - should raise ValueError
        empty_agents = ExampleAgentSet(agents.model)
        with pytest.raises(
            ValueError, match="Cannot add a sequence to an empty AgentSet"
        ):
            empty_agents.add([1, 2])  # Should raise error for empty AgentSet

    def test_contains(self, fix1_AgentSet: ExampleAgentSet):
        agents = fix1_AgentSet

        # Test with a single value
        assert agents.contains(agents["unique_id"][0])
        assert not agents.contains(0)

        # Test with a list
        assert all(agents.contains(agents["unique_id"][0, 1]) == [True, True])

        # Test with Collection (not string) - Line 177
        unique_ids = agents["unique_id"].to_list()
        result = agents.contains(unique_ids[:2])
        assert all(result == [True, True])

    def test_copy(self, fix1_AgentSet: ExampleAgentSet):
        agents = fix1_AgentSet
        agents.test_list = [[1, 2, 3]]

        # Test with deep=False
        agents2 = agents.copy(deep=False)
        agents2.test_list[0].append(4)
        assert agents.test_list[0][-1] == agents2.test_list[0][-1]

        # Test with deep=True
        agents2 = fix1_AgentSet.copy(deep=True)
        agents2.test_list[0].append(4)
        assert agents.test_list[-1] != agents2.test_list[-1]

    def test_discard(self, fix1_AgentSet_with_pos: ExampleAgentSet):
        agents = fix1_AgentSet_with_pos

        # Test with a single value
        result = agents.discard(agents["unique_id"][0], inplace=False)
        assert all(result["unique_id"] == agents["unique_id"][1, 2, 3])
        assert all(result.pos["unique_id"] == agents["unique_id"][1, 2, 3])
        assert result.pos["dim_0"].to_list() == [1, None, None]
        assert result.pos["dim_1"].to_list() == [1, None, None]
        result += pl.DataFrame({"wealth": 1, "age": 10})

        # Test with a list
        result = agents.discard(agents["unique_id"][0, 1], inplace=False)
        assert all(result["unique_id"] == agents["unique_id"][2, 3])
        assert all(result.pos["unique_id"] == agents["unique_id"][2, 3])
        assert result.pos["dim_0"].to_list() == [None, None]
        assert result.pos["dim_1"].to_list() == [None, None]

        # Test with a pl.DataFrame
        result = agents.discard(
            pl.DataFrame({"unique_id": agents["unique_id"][0, 1]}), inplace=False
        )
        assert all(result["unique_id"] == agents["unique_id"][2, 3])
        assert all(result.pos["unique_id"] == agents["unique_id"][2, 3])
        assert result.pos["dim_0"].to_list() == [None, None]
        assert result.pos["dim_1"].to_list() == [None, None]

        # Test with active_agents
        agents.active_agents = agents["unique_id"][0, 1]
        result = agents.discard("active", inplace=False)
        assert all(result["unique_id"] == agents["unique_id"][2, 3])
        assert all(result.pos["unique_id"] == agents["unique_id"][2, 3])
        assert result.pos["dim_0"].to_list() == [None, None]
        assert result.pos["dim_1"].to_list() == [None, None]

        # Test with empty list
        result = agents.discard([], inplace=False)
        assert all(result.df["unique_id"] == agents["unique_id"])

    def test_do(self, fix1_AgentSet: ExampleAgentSet):
        agents = fix1_AgentSet

        # Test with no return_results, no mask
        agents.do("add_wealth", 1)
        assert agents.df["wealth"].to_list() == [2, 3, 4, 5]

        # Test with return_results=True, no mask
        assert agents.do("add_wealth", 1, return_results=True) is None
        assert agents.df["wealth"].to_list() == [3, 4, 5, 6]

        # Test with a mask
        agents.do("add_wealth", 1, mask=agents["wealth"] > 3)
        assert agents.df["wealth"].to_list() == [3, 5, 6, 7]

    def test_get(self, fix1_AgentSet: ExampleAgentSet):
        agents = fix1_AgentSet

        # Test with a single attribute
        assert agents.get("wealth").to_list() == [1, 2, 3, 4]

        # Test with a list of attributes
        result = agents.get(["wealth", "age"])
        assert isinstance(result, pl.DataFrame)
        assert result.columns == ["wealth", "age"]
        assert result["wealth"].to_list() == agents.df["wealth"].to_list()

        # Test with a single attribute and a mask
        selected = agents.select(agents.df["wealth"] > 1, inplace=False)
        assert selected.get("wealth", mask="active").to_list() == [2, 3, 4]

    def test_remove(self, fix1_AgentSet: ExampleAgentSet):
        agents = fix1_AgentSet
        remaining_agents_id = agents["unique_id"][2, 3]
        agents.remove(agents["unique_id"][0, 1])
        assert all(agents.df["unique_id"] == remaining_agents_id)
        with pytest.raises(KeyError):
            agents.remove([0])

    def test_select(self, fix1_AgentSet: ExampleAgentSet):
        agents = fix1_AgentSet

        # Test with default arguments. Should select all agents
        selected = agents.select(inplace=False)
        assert selected is not agents
        assert (
            selected.active_agents["wealth"].to_list() == agents.df["wealth"].to_list()
        )

    def test_rename(self, fix1_AgentSet: ExampleAgentSet) -> None:
        agents = fix1_AgentSet
        reg = agents.model.sets
        # Inplace rename returns self and updates registry
        old_name = agents.name
        result = agents.rename("alpha", inplace=True)
        assert result is agents
        assert agents.name == "alpha"
        assert reg.get("alpha") is agents
        assert reg.get(old_name) is None

        # Add a second set and claim the same name via registry first
        other = ExampleAgentSet(agents.model)
        other["wealth"] = other.starting_wealth
        other["age"] = [1, 2, 3, 4]
        reg.add(other)
        reg.rename(other, "omega")
        # Now rename the first to an existing name; should canonicalize to omega_1
        agents.rename("omega", inplace=True)
        assert agents.name != "omega"
        assert agents.name.startswith("omega_")
        assert reg.get(agents.name) is agents

        # Non-inplace: returns a renamed copy of the set
        copy_set = agents.rename("beta", inplace=False)
        assert copy_set is not agents
        assert copy_set.name in ("beta", "beta_1")
        # Original remains unchanged
        assert agents.name not in ("beta", "beta_1")

        # Non-inplace rename to an existing name should canonicalize and return the copy
        conflict_copy = agents.rename("omega", inplace=False)
        assert conflict_copy is not agents
        assert conflict_copy.name.startswith("omega")
        assert conflict_copy.name != "omega"

        # Test with a pl.Series[bool]
        mask = pl.Series("mask", [True, False, True, True], dtype=pl.Boolean)
        selected = agents.select(mask, inplace=False)
        assert all(selected.active_agents["unique_id"] == agents["unique_id"][0, 2, 3])

        # Test with a ListLike
        mask = agents["unique_id"][0, 2]
        selected = agents.select(mask, inplace=False)
        assert all(selected.active_agents["unique_id"] == agents["unique_id"][0, 2])

        # Test with a pl.DataFrame
        mask = pl.DataFrame({"unique_id": agents["unique_id"][0, 1]})
        selected = agents.select(mask, inplace=False)
        assert all(selected.active_agents["unique_id"] == agents["unique_id"][0, 1])

        # Test with filter_func
        def filter_func(agentset: AgentSet) -> pl.Series:
            return agentset.df["wealth"] > 1

        selected = agents.select(filter_func=filter_func, inplace=False)
        assert all(selected.active_agents["unique_id"] == agents["unique_id"][1, 2, 3])

        # Test with n
        selected = agents.select(n=3, inplace=False)
        assert len(selected.active_agents) == 3

        # Test with n, filter_func and mask
        mask = pl.Series("mask", [True, False, True, True], dtype=pl.Boolean)
        selected = agents.select(mask, filter_func=filter_func, n=1, inplace=False)
        assert any(
            id in selected.active_agents["unique_id"].to_list()
            for id in agents["unique_id"][2, 3]
        )

    def test_set(self, fix1_AgentSet: ExampleAgentSet):
        agents = fix1_AgentSet

        # Test with a single attribute
        result = agents.set("wealth", 0, inplace=False)
        assert result.df["wealth"].to_list() == [0, 0, 0, 0]

        # Test with a list of attributes
        result = agents.set(["wealth", "age"], 1, inplace=False)
        assert result.df["wealth"].to_list() == [1, 1, 1, 1]
        assert result.df["age"].to_list() == [1, 1, 1, 1]

        # Test with a single attribute and a mask
        selected = agents.select(agents.df["wealth"] > 1, inplace=False)
        selected.set("wealth", 0, mask="active")
        assert selected.df["wealth"].to_list() == [1, 0, 0, 0]

        # Test with a dictionary
        agents.set({"wealth": 10, "age": 20})
        assert agents.df["wealth"].to_list() == [10, 10, 10, 10]
        assert agents.df["age"].to_list() == [20, 20, 20, 20]

        # Test with Collection values (Line 213) - using list as Collection
        result = agents.set("wealth", [100, 200, 300, 400], inplace=False)
        assert result.df["wealth"].to_list() == [100, 200, 300, 400]

    def test_set_empty_agentset(self):
        # Assigning a Series/sequence initializes rows and unique_id on an empty AgentSet
        agents = ExampleAgentSet(Model())
        agents["wealth"] = agents.starting_wealth
        assert agents.df.shape == (4, 2)

        # Multi-column assignment on an empty AgentSet
        multi = ExampleAgentSet(Model())
        multi[["wealth", "age"]] = ([1, 2], [10, 20])
        assert multi.df.shape == (2, 3)

        # Scalar assignment on an empty AgentSet creates schema with 0 rows
        scalar = ExampleAgentSet(Model())
        scalar["wealth"] = 10
        assert scalar.df.shape == (0, 2)

        # An emptied AgentSet with existing columns must still reject mismatched lengths
        agents.remove(agents.df["unique_id"])
        assert len(agents.df) == 0
        with pytest.raises(pl.exceptions.ShapeError):
            agents["wealth"] = [1, 2, 3, 4]

    def test_shuffle(self, fix1_AgentSet: ExampleAgentSet):
        agents = fix1_AgentSet
        for _ in range(10):
            original_order = agents.df["unique_id"].to_list()
            agents.shuffle()
            if original_order != agents.df["unique_id"].to_list():
                return
        assert False

    def test_sort(self, fix1_AgentSet: ExampleAgentSet):
        agents = fix1_AgentSet
        agents.sort("wealth", ascending=False)
        assert agents.df["wealth"].to_list() == [4, 3, 2, 1]

    def test__add__(
        self,
        fix1_AgentSet: ExampleAgentSet,
    ):
        agents = fix1_AgentSet

        # Test with an AgentSet and a DataFrame
        agents3 = agents + pl.DataFrame({"wealth": [5, 6], "age": [50, 60]})
        assert agents3.df["wealth"].to_list() == [1, 2, 3, 4, 5, 6]
        assert agents3.df["age"].to_list() == [10, 20, 30, 40, 50, 60]

        # Test with an AgentSet and a list (Sequence[Any])
        agents3 = agents + [5, 5]  # unique_id, wealth, age
        assert all(agents3.df["unique_id"].to_list()[:-1] == agents["unique_id"])
        assert len(agents3.df) == 5
        assert agents3.df["wealth"].to_list() == [1, 2, 3, 4, 5]
        assert agents3.df["age"].to_list() == [10, 20, 30, 40, 5]

        # Test with an AgentSet and a dict
        agents3 = agents + {"age": 10, "wealth": 5}
        assert agents3.df["wealth"].to_list() == [1, 2, 3, 4, 5]

    def test__contains__(self, fix1_AgentSet: ExampleAgentSet):
        # Test with a single value
        agents = fix1_AgentSet
        assert agents["unique_id"][0] in agents
        assert 0 not in agents

    def test__copy__(self, fix1_AgentSet: ExampleAgentSet):
        agents = fix1_AgentSet
        agents.test_list = [[1, 2, 3]]

        # Test with deep=False
        agents2 = copy(agents)
        agents2.test_list[0].append(4)
        assert agents.test_list[0][-1] == agents2.test_list[0][-1]

    def test__deepcopy__(self, fix1_AgentSet: ExampleAgentSet):
        agents = fix1_AgentSet
        agents.test_list = [[1, 2, 3]]

        agents2 = deepcopy(agents)
        agents2.test_list[0].append(4)
        assert agents.test_list[-1] != agents2.test_list[-1]

    def test__getattr__(self, fix1_AgentSet: ExampleAgentSet):
        agents = fix1_AgentSet
        assert isinstance(agents.model, Model)
        assert agents.wealth.to_list() == [1, 2, 3, 4]

    def test__getitem__(self, fix1_AgentSet: ExampleAgentSet):
        agents = fix1_AgentSet

        # Testing with a string
        assert agents["wealth"].to_list() == [1, 2, 3, 4]

        # Test with a tuple[AgentMask, str]
        assert agents[agents["unique_id"][0], "wealth"].item() == 1

        # Test with a list[str]
        assert agents[["wealth", "age"]].columns == ["wealth", "age"]

        # Testing with a tuple[AgentMask, list[str]]
        result = agents[agents["unique_id"][0], ["wealth", "age"]]
        assert result["wealth"].to_list() == [1]
        assert result["age"].to_list() == [10]

    def test__iadd__(
        self,
        fix1_AgentSet: ExampleAgentSet,
    ):
        # Test with an AgentSet and a DataFrame
        agents = deepcopy(fix1_AgentSet)
        agents += pl.DataFrame({"wealth": [5, 6], "age": [50, 60]})
        assert agents.df["wealth"].to_list() == [1, 2, 3, 4, 5, 6]
        assert agents.df["age"].to_list() == [10, 20, 30, 40, 50, 60]

        # Test with an AgentSet and a list
        agents = deepcopy(fix1_AgentSet)
        agents += [5, 5]  # unique_id, wealth, age
        assert all(
            agents["unique_id"].to_list()[:-1] == fix1_AgentSet["unique_id"][0, 1, 2, 3]
        )
        assert len(agents.df) == 5
        assert agents.df["wealth"].to_list() == [1, 2, 3, 4, 5]
        assert agents.df["age"].to_list() == [10, 20, 30, 40, 5]

        # Test with an AgentSet and a dict
        agents = deepcopy(fix1_AgentSet)
        agents += {"age": 10, "wealth": 5}
        assert agents.df["wealth"].to_list() == [1, 2, 3, 4, 5]

    def test__iter__(self, fix1_AgentSet: ExampleAgentSet):
        agents = fix1_AgentSet
        for i, agent in enumerate(agents):
            assert isinstance(agent, dict)
            assert agent["wealth"] == i + 1

    def test__isub__(self, fix1_AgentSet: ExampleAgentSet):
        # Test with an AgentSet and a DataFrame
        agents = deepcopy(fix1_AgentSet)
        agents -= agents.df
        assert agents.df.is_empty()

    def test__len__(self, fix1_AgentSet: ExampleAgentSet):
        agents = fix1_AgentSet
        assert len(agents) == 4

    def test__repr__(self, fix1_AgentSet):
        agents: ExampleAgentSet = fix1_AgentSet
        repr(agents)

    def test__reversed__(self, fix1_AgentSet: ExampleAgentSet):
        agents = fix1_AgentSet
        reversed_wealth = []
        for i, agent in reversed(list(enumerate(agents))):
            reversed_wealth.append(agent["wealth"])
        assert reversed_wealth == [4, 3, 2, 1]

    def test__setitem__(self, fix1_AgentSet: ExampleAgentSet):
        agents = fix1_AgentSet

        agents = deepcopy(agents)  # To test passing through a df later

        # Test with key=str, value=Anyagents
        agents["wealth"] = 0
        assert agents.df["wealth"].to_list() == [0, 0, 0, 0]

        # Test with key=list[str], value=Any
        agents[["wealth", "age"]] = 1
        assert agents.df["wealth"].to_list() == [1, 1, 1, 1]
        assert agents.df["age"].to_list() == [1, 1, 1, 1]

        # Test with key=tuple, value=Any
        agents[agents["unique_id"][0], "wealth"] = 5
        assert agents.df["wealth"].to_list() == [5, 1, 1, 1]

        # Test with key=AgentMask, value=Any
        agents[agents["unique_id"][0]] = [9, 99]
        assert agents.df.item(0, "wealth") == 9
        assert agents.df.item(0, "age") == 99

    def test__str__(self, fix1_AgentSet: ExampleAgentSet):
        agents: ExampleAgentSet = fix1_AgentSet
        str(agents)

    def test__sub__(self, fix1_AgentSet: ExampleAgentSet):
        agents: ExampleAgentSet = fix1_AgentSet
        agents2: ExampleAgentSet = agents - agents.df
        assert agents2.df.is_empty()
        assert agents.df["wealth"].to_list() == [1, 2, 3, 4]

    def test_agents(
        self,
        fix1_AgentSet: ExampleAgentSet,
        fix2_AgentSet: ExampleAgentSet,
    ):
        agents = fix1_AgentSet
        agents2 = fix2_AgentSet
        assert isinstance(agents.df, pl.DataFrame)

        # Test agents.setter
        agents.df = agents2.df
        assert all(agents["unique_id"] == agents2["unique_id"][0, 1, 2, 3])

    def test_active_agents(self, fix1_AgentSet: ExampleAgentSet):
        agents = fix1_AgentSet

        # Test with select
        selected = agents.select(agents.df["wealth"] > 2, inplace=True)
        assert selected is agents
        assert all(agents.active_agents["unique_id"] == agents["unique_id"][2, 3])

        # Test with active_agents.setter
        agents.active_agents = agents.df["wealth"] > 2
        assert all(agents.active_agents["unique_id"] == agents["unique_id"][2, 3])

    def test_inactive_agents(self, fix1_AgentSet: ExampleAgentSet):
        agents = fix1_AgentSet

        agents.select(agents.df["wealth"] > 2, inplace=True)
        assert all(agents.inactive_agents["unique_id"] == agents["unique_id"][0, 1])

    def test_index_empty(self):
        # A new AgentSet has no agents and therefore no unique_id column yet.
        agents = ExampleAgentSet(Model())
        index = agents.index
        assert isinstance(index, pl.Series)
        assert index.len() == 0
        assert index.dtype == pl.UInt64
        assert index.name == "unique_id"

    def test_pos(self, fix1_AgentSet_with_pos: ExampleAgentSet):
        pos = fix1_AgentSet_with_pos.pos
        assert isinstance(pos, pl.DataFrame)
        assert all(pos["unique_id"] == fix1_AgentSet_with_pos["unique_id"][0, 1, 2, 3])
        assert pos.columns == ["unique_id", "dim_0", "dim_1"]
        assert pos["dim_0"].to_list() == [0, 1, None, None]
        assert pos["dim_1"].to_list() == [0, 1, None, None]


class WealthAgents(AgentSet):
    def __init__(self, model: Model, wealth: list[int]):
        super().__init__(model)
        self.add({"wealth": wealth})
        self.calls = []

    def step(self) -> None: ...

    def bump(self) -> None:
        self["wealth"] += 10
        self.calls.append(len(self))

    def birth(self) -> None:
        self.add({"wealth": [100]})

    def die(self) -> None:
        self.remove(self["wealth"] <= 3)

    def share(self) -> None:
        self["share"] = self["wealth"] * 10 / self.model.sets[0]["wealth"].sum()

    def remove_poorest(self) -> None:
        self.model.sets[0].remove(self.model.sets[0]["wealth"] == 1)

    def fail(self) -> None:
        raise RuntimeError


@pytest.fixture
def wealth_agents() -> WealthAgents:
    """Agents with wealth 1 to 4, of which 3 and 4 are selected."""
    model = Model(seed=1)
    agents = WealthAgents(model, [1, 2, 3, 4])
    model.sets.add(agents)
    agents.select(agents["wealth"] > 2)
    return agents


class TestSelectionFollowsAgents:
    @pytest.mark.parametrize(
        "change",
        [
            lambda a: a.sort("wealth", ascending=False),
            lambda a: a.shuffle(),
            lambda a: setattr(a, "df", a.df.reverse()),
            lambda a: setattr(a, "df", a.df.filter(pl.col("wealth") != 1)),
            lambda a: a.set("age", 5),
            lambda a: a.set("age", 5, mask="active"),
            lambda a: a.remove(a["wealth"] == 1),
            lambda a: a.do("step", mask=a["wealth"] < 2),
        ],
        ids="sort shuffle reverse_df filter_df set set_active remove masked_do".split(),
    )
    def test_selection_is_kept(self, wealth_agents: WealthAgents, change):
        change(wealth_agents)
        assert sorted(wealth_agents.active_agents["wealth"]) == [3, 4]

    def test_two_writes_to_active(self, wealth_agents: WealthAgents):
        wealth_agents["age"] = 0
        wealth_agents["active", "wealth"] -= 1
        wealth_agents["active", "age"] += 1
        assert wealth_agents["wealth"].to_list() == [1, 2, 2, 3]
        assert wealth_agents["age"].to_list() == [0, 0, 1, 1]

    def test_agents_new_in_df_are_active(self, wealth_agents: WealthAgents):
        new = pl.DataFrame({"unique_id": [7], "wealth": [9]}).cast(
            {"unique_id": pl.UInt64}
        )
        wealth_agents.df = pl.concat([wealth_agents.df, new], how="diagonal")
        assert wealth_agents.active_agents["wealth"].to_list() == [3, 4, 9]

    def test_select_expression_on_empty_set(self):
        agents = ExampleAgentSet(Model())
        agents.select(pl.col("wealth") > 0)
        assert len(agents.active_agents) == 0


class TestMaskedDo:
    def test_acts_on_the_masked_agents(self, wealth_agents: WealthAgents):
        ids = wealth_agents["unique_id"]
        calls = wealth_agents.calls
        # The order of the ids doesn't matter
        wealth_agents.do("bump", mask=ids[[3, 0]])
        assert wealth_agents["wealth"].to_list() == [11, 2, 3, 14]
        assert wealth_agents["unique_id"].to_list() == ids.to_list()
        assert wealth_agents.active_agents["wealth"].to_list() == [3, 14]
        assert wealth_agents.calls is calls
        assert calls == [2]

    def test_model_still_has_all_agents(self, wealth_agents: WealthAgents):
        wealth_agents.do("share", mask=wealth_agents["wealth"] > 2)
        assert wealth_agents["share"].to_list() == [None, None, 3, 4]
        wealth_agents.do("remove_poorest", mask=wealth_agents["wealth"] > 2)
        assert wealth_agents["wealth"].to_list() == [2, 3, 4]

    def test_births_and_deaths(self, wealth_agents: WealthAgents):
        wealth_agents.do("birth", mask=wealth_agents["wealth"] > 2)
        assert wealth_agents["wealth"].to_list() == [1, 2, 3, 4, 100]
        assert wealth_agents.active_agents["wealth"].to_list() == [3, 4, 100]
        wealth_agents.do("die", mask=wealth_agents["wealth"] > 2)
        assert wealth_agents["wealth"].to_list() == [1, 2, 4, 100]
        assert wealth_agents.active_agents["wealth"].to_list() == [4, 100]

    def test_not_inplace(self, wealth_agents: WealthAgents):
        result = wealth_agents.do(
            "bump", mask=wealth_agents["wealth"] > 2, inplace=False
        )
        assert result["wealth"].to_list() == [1, 2, 13, 14]
        assert wealth_agents["wealth"].to_list() == [1, 2, 3, 4]

    def test_error_in_method_loses_no_agents(self, wealth_agents: WealthAgents):
        with pytest.raises(RuntimeError):
            wealth_agents.do("fail", mask=wealth_agents["wealth"] > 2)
        assert wealth_agents["wealth"].to_list() == [1, 2, 3, 4]


class TestSetValues:
    @pytest.mark.parametrize(
        "mask", [pl.col("age") > 3, pl.Series([True, None, False, True])]
    )
    def test_null_in_mask_is_false(self, wealth_agents: WealthAgents, mask):
        wealth_agents["age"] = [5, None, 1, 4]
        wealth_agents[mask, "wealth"] = 100
        assert wealth_agents["wealth"].to_list() == [100, 2, 3, 100]
        assert wealth_agents["age"].to_list() == [5, None, 1, 4]
        wealth_agents.select(mask)
        assert len(wealth_agents.active_agents) == 2
        assert len(wealth_agents.inactive_agents) == 2

    def test_null_from_filter_func(self, wealth_agents: WealthAgents):
        wealth_agents["age"] = [5, None, 1, 4]
        wealth_agents.select(filter_func=lambda a: a["age"] > 3, negate=True)
        assert wealth_agents.active_agents["wealth"].to_list() == [2, 3]
        # An expression works too
        wealth_agents.select(filter_func=lambda a: pl.col("age") > 3)
        assert wealth_agents.sort("age").active_agents["wealth"].to_list() == [4, 1]

    def test_dataframe_values_match_by_name(self, wealth_agents: WealthAgents):
        wealth_agents["age"] = [10, 20, 30, 40]
        wealth_agents[["wealth", "age"]] += 1
        assert wealth_agents["wealth"].to_list() == [2, 3, 4, 5]
        assert wealth_agents["age"].to_list() == [11, 21, 31, 41]
        wealth_agents["active", ["wealth", "age"]] = pl.DataFrame(
            {"age": [1, 2], "wealth": [3, 4]}
        )
        assert wealth_agents["wealth"].to_list() == [2, 3, 3, 4]
        assert wealth_agents["age"].to_list() == [11, 21, 1, 2]
        with pytest.raises(ValueError, match="takes one column"):
            wealth_agents["age"] = wealth_agents[["wealth", "age"]]

    def test_string_value(self, wealth_agents: WealthAgents):
        wealth_agents[["state", "next"]] = "SI"
        assert wealth_agents["state"].to_list() == ["SI"] * 4
        wealth_agents["active", "state"] = "R"
        assert wealth_agents["state"].to_list() == ["SI", "SI", "R", "R"]

    def test_repeated_id_raises(self, wealth_agents: WealthAgents):
        ids = wealth_agents["unique_id"][[0, 0, 1]]
        with pytest.raises(ValueError, match="more than once"):
            wealth_agents[ids, "wealth"] += 1
        assert wealth_agents["wealth"].to_list() == [1, 2, 3, 4]

    @pytest.mark.parametrize("key", ["active", "all"])
    def test_mask_name_is_not_a_column(self, wealth_agents: WealthAgents, key: str):
        with pytest.raises(KeyError, match="is a mask"):
            wealth_agents[key] = False
        assert wealth_agents["wealth"].to_list() == [1, 2, 3, 4]


class TestBirthsAndDeathsOnGrid:
    @pytest.fixture
    def agents(self, wealth_agents: WealthAgents) -> WealthAgents:
        model = wealth_agents.model
        model.space = Grid(model, [2, 3], capacity=1)
        model.space.place_agents(wealth_agents, [[0, 0], [0, 1], [0, 2], [1, 0]])
        return wealth_agents

    @pytest.mark.parametrize(
        "die",
        [
            lambda a, ids: a.remove(ids),
            lambda a, ids: a.discard(ids),
            lambda a, ids: a.discard([*ids, 12345]),
            lambda a, ids: a.__isub__(ids),
            lambda a, ids: a.model.sets.do("remove", ids),
            lambda a, ids: a.do("die", mask=a["wealth"] < 3),
            # What models had to do before the cells were freed automatically
            lambda a, ids: (a.remove(ids), a.model.space.remove_agents(ids)),
            lambda a, ids: (a.model.space.remove_agents(ids), a.remove(ids)),
        ],
        ids="remove discard discard_unknown -= registry_do masked_do then_space space_first".split(),
    )
    def test_death_frees_the_cell(self, agents: WealthAgents, die):
        space, ids = agents.model.space, agents["unique_id"]
        die(agents, ids[:2])
        assert agents["wealth"].to_list() == [3, 4]
        assert space.agents["agent_id"].to_list() == ids[2:].to_list()
        assert space.remaining_capacity == 4
        assert len(space.empty_cells) == 4

    @pytest.mark.parametrize(
        "die",
        [
            lambda a, ids: a.remove(ids, inplace=False),
            lambda a, ids: a.copy(deep=True).remove(ids),
            lambda a, ids: a.do("remove", ids, inplace=False),
            lambda a, ids: a.model.sets.do("remove", ids, inplace=False),
            lambda a, ids: a.model.sets.remove(a.name, inplace=False),
        ],
        ids="remove copy do registry_do registry_remove".split(),
    )
    def test_death_in_a_copy_leaves_the_grid_alone(self, agents: WealthAgents, die):
        die(agents, agents["unique_id"][:2])
        assert len(agents) == len(agents.model.space.agents) == 4
        assert agents.model.space.remaining_capacity == 2

    def test_newborns_can_be_placed_right_away(self, agents: WealthAgents):
        def birth_and_place():
            agents.birth()
            agents.model.space.place_to_empty(agents["unique_id"][-1:])

        agents.birth_and_place = birth_and_place
        agents.do("birth_and_place")
        assert len(agents) == len(agents.model.space.agents) == 5


def test_select_n_follows_the_model_seed():
    def selected(seed: int) -> list[int]:
        agents = WealthAgents(Model(seed), list(range(100)))
        return agents.select(n=10).active_agents["wealth"].to_list()

    assert selected(1) == selected(1) != selected(2)
