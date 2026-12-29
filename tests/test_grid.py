from copy import deepcopy
from itertools import product

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from mesa_frames import Grid, Model
from tests.test_agentset import ExampleAgentSet


def get_unique_ids(model: Model) -> pl.Series:
    # Collect unique_id across all concrete AgentSets in the registry
    series_list = [aset["unique_id"].cast(pl.Int64) for aset in model.sets]
    return pl.concat(series_list)


class TestGrid:
    @pytest.fixture
    def model(self) -> Model:
        return Model()

    @pytest.fixture(autouse=True)
    def fix1_AgentSet(self, model: Model) -> ExampleAgentSet:
        agents = ExampleAgentSet(model)
        agents.add({"wealth": [1, 2, 3, 4], "age": [10, 20, 30, 40]})
        model.sets.add(agents)
        return agents

    @pytest.fixture(autouse=True)
    def fix2_AgentSet(
        self, model: Model, fix1_AgentSet: ExampleAgentSet
    ) -> ExampleAgentSet:
        agents = ExampleAgentSet(model)
        agents.add({"wealth": [11, 12, 13, 14], "age": [100, 200, 300, 400]})
        model.sets.add(agents)
        return agents

    @pytest.fixture
    def grid_moore(self, model: Model) -> Grid:
        space = Grid(model, dimensions=[3, 3], capacity=2)
        unique_ids = get_unique_ids(model)
        space.place_agents(agents=unique_ids[[0, 1]], pos=[[0, 0], [1, 1]])
        space.set_cells(
            [[0, 0], [1, 1]], properties={"capacity": [1, 3], "property_0": "value_0"}
        )
        return space

    @pytest.fixture
    def grid_moore_torus(self, model: Model) -> Grid:
        space = Grid(model, dimensions=[3, 3], capacity=2, torus=True)
        unique_ids = get_unique_ids(model)
        space.place_agents(agents=unique_ids[[0, 1]], pos=[[0, 0], [1, 1]])
        space.set_cells(
            [[0, 0], [1, 1]], properties={"capacity": [1, 3], "property_0": "value_0"}
        )
        return space

    @pytest.fixture
    def grid_von_neumann(self, model: Model) -> Grid:
        space = Grid(model, dimensions=[3, 3], neighborhood_type="von_neumann")
        unique_ids = get_unique_ids(model)
        space.place_agents(agents=unique_ids[[0, 1]], pos=[[0, 0], [1, 1]])
        return space

    @pytest.fixture
    def grid_hexagonal(self, model: Model) -> Grid:
        space = Grid(model, dimensions=[10, 10], neighborhood_type="hexagonal")
        unique_ids = get_unique_ids(model)
        space.place_agents(agents=unique_ids[[0, 1]], pos=[[0, 0], [1, 1]])
        return space

    def test___init__(self, model: Model):
        # Test with default parameters
        grid1 = Grid(model, dimensions=[3, 3])
        assert isinstance(grid1, Grid)
        assert isinstance(grid1.agents, pl.DataFrame)
        assert grid1.agents.is_empty()
        assert isinstance(grid1.cells, pl.DataFrame)
        assert grid1.cells.is_empty()
        assert isinstance(grid1.dimensions, list)
        assert len(grid1.dimensions) == 2
        assert isinstance(grid1.neighborhood_type, str)
        assert grid1.neighborhood_type == "moore"
        assert grid1.remaining_capacity == float("inf")
        assert grid1.model == model

        # Test with capacity = 10
        grid2 = Grid(model, dimensions=[3, 3], capacity=10)
        assert grid2.remaining_capacity == (10 * 3 * 3)

        # Test with torus = True
        grid3 = Grid(model, dimensions=[3, 3], torus=True)
        assert grid3.torus

        # Test with neighborhood_type = "von_neumann"
        grid4 = Grid(model, dimensions=[3, 3], neighborhood_type="von_neumann")
        assert grid4.neighborhood_type == "von_neumann"

        # Test with neighborhood_type = "moore"
        grid5 = Grid(model, dimensions=[3, 3], neighborhood_type="moore")
        assert grid5.neighborhood_type == "moore"

        # Test with neighborhood_type = "hexagonal"
        grid6 = Grid(model, dimensions=[3, 3], neighborhood_type="hexagonal")
        assert grid6.neighborhood_type == "hexagonal"

    def test_get_cells(self, grid_moore: Grid):
        # Test with None (all cells)
        result = grid_moore.get_cells()
        assert isinstance(result, pl.DataFrame)
        assert result.select(pl.col("dim_0")).to_series().to_list() == [0, 1]
        assert result.select(pl.col("dim_1")).to_series().to_list() == [0, 1]
        assert result.select(pl.col("capacity")).to_series().to_list() == [1, 3]
        assert result.select(pl.col("property_0")).to_series().to_list() == [
            "value_0",
            "value_0",
        ]

        # Test with GridCoordinate
        result = grid_moore.get_cells([0, 0])
        assert isinstance(result, pl.DataFrame)
        assert result.select(pl.col("dim_0")).to_series().to_list() == [0]
        assert result.select(pl.col("dim_1")).to_series().to_list() == [0]
        assert result.select(pl.col("capacity")).to_series().to_list() == [1]
        assert result.select(pl.col("property_0")).to_series().to_list() == ["value_0"]

        # Test with GridCoordinates
        result = grid_moore.get_cells([[0, 0], [1, 1]])
        assert isinstance(result, pl.DataFrame)
        assert result.select(pl.col("dim_0")).to_series().to_list() == [0, 1]
        assert result.select(pl.col("dim_1")).to_series().to_list() == [0, 1]
        assert result.select(pl.col("capacity")).to_series().to_list() == [1, 3]
        assert result.select(pl.col("property_0")).to_series().to_list() == [
            "value_0",
            "value_0",
        ]

    def test_get_directions(
        self,
        grid_moore: Grid,
        fix1_AgentSet: ExampleAgentSet,
        fix2_AgentSet: ExampleAgentSet,
    ):
        unique_ids = get_unique_ids(grid_moore.model)
        # Test with GridCoordinate
        dir = grid_moore.get_directions(pos0=[1, 1], pos1=[2, 2])
        assert isinstance(dir, pl.DataFrame)
        assert dir.select(pl.col("dim_0")).to_series().to_list() == [1]
        assert dir.select(pl.col("dim_1")).to_series().to_list() == [1]

        # Test with GridCoordinates
        dir = grid_moore.get_directions(pos0=[[0, 0], [2, 2]], pos1=[[1, 2], [1, 1]])
        assert isinstance(dir, pl.DataFrame)
        assert dir.select(pl.col("dim_0")).to_series().to_list() == [1, -1]
        assert dir.select(pl.col("dim_1")).to_series().to_list() == [2, -1]

        # Test with agents that aren't placed (raises ValueError)
        with pytest.raises(ValueError):
            grid_moore.get_directions(agents0=fix1_AgentSet, agents1=fix2_AgentSet)

        # Test with IdsLike
        grid_moore.place_agents(fix2_AgentSet, [[0, 1], [0, 2], [1, 0], [1, 2]])
        assert_frame_equal(
            grid_moore.agents,
            pl.DataFrame(
                {
                    "agent_id": unique_ids[[0, 1, 4, 5, 6, 7]],
                    "dim_0": [0, 1, 0, 0, 1, 1],
                    "dim_1": [0, 1, 1, 2, 0, 2],
                }
            ),
            check_row_order=False,
        )

        dir = grid_moore.get_directions(
            agents0=unique_ids[[0, 1]], agents1=unique_ids[[4, 5]]
        )
        print(dir)
        assert isinstance(dir, pl.DataFrame)
        assert dir.select(pl.col("dim_0")).to_series().to_list() == [0, -1]
        assert dir.select(pl.col("dim_1")).to_series().to_list() == [1, 1]

        # Test with two AgentSets
        grid_moore.place_agents(unique_ids[[2, 3]], [[1, 1], [2, 2]])
        dir = grid_moore.get_directions(agents0=fix1_AgentSet, agents1=fix2_AgentSet)
        assert isinstance(dir, pl.DataFrame)
        assert dir.select(pl.col("dim_0")).to_series().to_list() == [0, -1, 0, -1]
        assert dir.select(pl.col("dim_1")).to_series().to_list() == [1, 1, -1, 0]

        # Test with AgentSetRegistry
        dir = grid_moore.get_directions(
            agents0=grid_moore.model.sets, agents1=grid_moore.model.sets
        )
        assert isinstance(dir, pl.DataFrame)
        assert grid_moore._df_all(dir == 0).all()

        # Test with normalize
        dir = grid_moore.get_directions(
            agents0=unique_ids[[0, 1]], agents1=unique_ids[[4, 5]], normalize=True
        )
        # Check if the vectors are normalized (length should be 1)
        assert np.allclose(
            np.sqrt(
                dir.select(pl.col("dim_0")).to_series().to_numpy() ** 2
                + dir.select(pl.col("dim_1")).to_series().to_numpy() ** 2
            ),
            1.0,
        )
        # Check specific normalized values
        assert np.allclose(
            dir.select(pl.col("dim_0")).to_series().to_list(), [0, -1 / np.sqrt(2)]
        )
        assert np.allclose(
            dir.select(pl.col("dim_1")).to_series().to_list(), [1, 1 / np.sqrt(2)]
        )

    def test_get_distances(
        self,
        grid_moore: Grid,
        fix1_AgentSet: ExampleAgentSet,
        fix2_AgentSet: ExampleAgentSet,
    ):
        # Test with GridCoordinate
        dist = grid_moore.get_distances(pos0=[1, 1], pos1=[2, 2])
        assert isinstance(dist, pl.DataFrame)
        assert np.allclose(
            dist.select(pl.col("distance")).to_series().to_list(), [np.sqrt(2)]
        )

        # Test with GridCoordinates
        dist = grid_moore.get_distances(pos0=[[0, 0], [2, 2]], pos1=[[1, 2], [1, 1]])
        assert isinstance(dist, pl.DataFrame)
        assert np.allclose(
            dist.select(pl.col("distance")).to_series().to_list(),
            [np.sqrt(5), np.sqrt(2)],
        )

        # Test with agents that aren't placed (raises ValueError)
        with pytest.raises(ValueError):
            grid_moore.get_distances(agents0=fix1_AgentSet, agents1=fix2_AgentSet)

        # Test with IdsLike
        grid_moore.place_agents(fix2_AgentSet, [[0, 1], [0, 2], [1, 0], [1, 2]])
        unique_ids = get_unique_ids(grid_moore.model)
        dist = grid_moore.get_distances(
            agents0=unique_ids[[0, 1]], agents1=unique_ids[[4, 5]]
        )
        assert isinstance(dist, pl.DataFrame)
        assert np.allclose(
            dist.select(pl.col("distance")).to_series().to_list(), [1.0, np.sqrt(2)]
        )

        # Test with two AgentSets
        grid_moore.place_agents(unique_ids[[2, 3]], [[1, 1], [2, 2]])
        dist = grid_moore.get_distances(agents0=fix1_AgentSet, agents1=fix2_AgentSet)
        assert isinstance(dist, pl.DataFrame)
        assert np.allclose(
            dist.select(pl.col("distance")).to_series().to_list(),
            [1.0, np.sqrt(2), 1.0, 1.0],
        )

        # Test with AgentSetRegistry
        dist = grid_moore.get_distances(
            agents0=grid_moore.model.sets, agents1=grid_moore.model.sets
        )
        assert grid_moore._df_all(dist == 0).all()

    def test_get_neighborhood(
        self,
        grid_moore: Grid,
        grid_hexagonal: Grid,
        grid_von_neumann: Grid,
        grid_moore_torus: Grid,
    ):
        # Test with radius = int, pos=GridCoordinate
        neighborhood = grid_moore.get_neighborhood(radius=1, pos=[1, 1])
        assert isinstance(neighborhood, pl.DataFrame)
        assert set(neighborhood.columns) == {
            "dim_0",
            "dim_1",
            "radius",
            "dim_0_center",
            "dim_1_center",
        }
        assert neighborhood.shape == (8, 5)
        assert neighborhood.select(pl.col("dim_0")).to_series().to_list() == [
            0,
            0,
            0,
            1,
            1,
            2,
            2,
            2,
        ]
        assert neighborhood.select(pl.col("dim_1")).to_series().to_list() == [
            0,
            1,
            2,
            0,
            2,
            0,
            1,
            2,
        ]
        assert neighborhood.select(pl.col("radius")).to_series().to_list() == [1] * 8
        assert (
            neighborhood.select(pl.col("dim_0_center")).to_series().to_list() == [1] * 8
        )
        assert (
            neighborhood.select(pl.col("dim_1_center")).to_series().to_list() == [1] * 8
        )

        # Test with a radius per position. The second one covers the whole grid
        by_pos = grid_moore.get_neighborhood(radius=[1, 2], pos=[[1, 1], [2, 2]])
        assert sorted(by_pos["dim_0_center"]) == [1] * 8 + [2] * 8

        # With agents, it also says whose neighborhood it is
        unique_ids = get_unique_ids(grid_moore.model)
        grid_moore.move_agents(unique_ids[[0, 1]], [[1, 1], [2, 2]])
        by_agent = grid_moore.get_neighborhood(radius=[1, 2], agents=unique_ids[[0, 1]])
        assert_frame_equal(by_agent.drop("agent_id_center"), by_pos)
        assert (by_agent["agent_id_center"] == by_agent["dim_0_center"]).all()

        # Test with include_center
        neighborhood = grid_moore.get_neighborhood(
            radius=1, pos=[1, 1], include_center=True
        )
        neighborhood = neighborhood.sort(["dim_0_center", "dim_1_center", "radius"])
        assert isinstance(neighborhood, pl.DataFrame)
        assert neighborhood.shape == (9, 5)
        assert neighborhood.select(pl.col("dim_0")).to_series().to_list() == [
            1,
            0,
            0,
            0,
            1,
            1,
            2,
            2,
            2,
        ]
        assert neighborhood.select(pl.col("dim_1")).to_series().to_list() == [
            1,
            0,
            1,
            2,
            0,
            2,
            0,
            1,
            2,
        ]
        assert (
            neighborhood.select(pl.col("radius")).to_series().to_list() == [0] + [1] * 8
        )
        assert (
            neighborhood.select(pl.col("dim_0_center")).to_series().to_list() == [1] * 9
        )
        assert (
            neighborhood.select(pl.col("dim_1_center")).to_series().to_list() == [1] * 9
        )

        # Test with torus
        neighborhood = grid_moore_torus.get_neighborhood(radius=1, pos=[0, 0])
        neighborhood = neighborhood.sort(["dim_0_center", "dim_1_center", "radius"])
        assert isinstance(neighborhood, pl.DataFrame)
        assert neighborhood.shape == (8, 5)
        assert neighborhood.select(pl.col("dim_0")).to_series().to_list() == [
            2,
            2,
            2,
            0,
            0,
            1,
            1,
            1,
        ]
        assert neighborhood.select(pl.col("dim_1")).to_series().to_list() == [
            2,
            0,
            1,
            2,
            1,
            2,
            0,
            1,
        ]
        assert neighborhood.select(pl.col("radius")).to_series().to_list() == [1] * 8
        assert (
            neighborhood.select(pl.col("dim_0_center")).to_series().to_list() == [0] * 8
        )
        assert (
            neighborhood.select(pl.col("dim_1_center")).to_series().to_list() == [0] * 8
        )

        # Test with radius and pos of different length
        with pytest.raises(ValueError):
            neighborhood = grid_moore.get_neighborhood(radius=[1, 2], pos=[1, 1])

        # Test with von_neumann neighborhood
        neighborhood = grid_von_neumann.get_neighborhood(radius=1, pos=[1, 1])
        assert isinstance(neighborhood, pl.DataFrame)
        assert neighborhood.shape == (4, 5)
        assert neighborhood.select(pl.col("dim_0")).to_series().to_list() == [
            0,
            1,
            1,
            2,
        ]
        assert neighborhood.select(pl.col("dim_1")).to_series().to_list() == [
            1,
            0,
            2,
            1,
        ]
        assert neighborhood.select(pl.col("radius")).to_series().to_list() == [1] * 4
        assert (
            neighborhood.select(pl.col("dim_0_center")).to_series().to_list() == [1] * 4
        )
        assert (
            neighborhood.select(pl.col("dim_1_center")).to_series().to_list() == [1] * 4
        )

        # Test with hexagonal neighborhood (odd cell [2,1] and even cell [2,2])
        neighborhood = grid_hexagonal.get_neighborhood(
            radius=[2, 3], pos=[[5, 4], [5, 5]]
        )
        assert isinstance(neighborhood, pl.DataFrame)
        assert neighborhood.shape == (
            6 * 2 + 12 * 2 + 18,
            5,
        )  # 6 neighbors for radius 1, 12 for radius 2, 18 for radius 3

        # Sort the neighborhood for consistent ordering
        neighborhood = neighborhood.sort(
            ["dim_0_center", "dim_1_center", "radius", "dim_0", "dim_1"]
        )

        # Expected neighbors for [5,4] and [5,5]
        expected_neighbors = [
            # Neighbors of [5,4]
            # radius 1
            (4, 4),
            (4, 5),
            (5, 3),
            (5, 5),
            (6, 3),
            (6, 4),
            # radius 2
            (3, 4),
            (3, 5),
            (3, 6),
            (4, 3),
            (4, 6),
            (5, 2),
            (5, 6),
            (6, 2),
            (6, 5),
            (7, 2),
            (7, 3),
            (7, 4),
            # Neighbors of [5,5]
            # radius 1
            (4, 5),
            (4, 6),
            (5, 4),
            (5, 6),
            (6, 4),
            (6, 5),
            # radius 2
            (3, 5),
            (3, 6),
            (3, 7),
            (4, 4),
            (4, 7),
            (5, 3),
            (5, 7),
            (6, 3),
            (6, 6),
            (7, 3),
            (7, 4),
            (7, 5),
            # radius 3
            (2, 5),
            (2, 6),
            (2, 7),
            (2, 8),
            (3, 4),
            (3, 8),
            (4, 3),
            (4, 8),
            (5, 2),
            (5, 8),
            (6, 2),
            (6, 7),
            (7, 2),
            (7, 6),
            (8, 2),
            (8, 3),
            (8, 4),
            (8, 5),
        ]

        assert (
            list(
                zip(
                    neighborhood.select(pl.col("dim_0")).to_series().to_list(),
                    neighborhood.select(pl.col("dim_1")).to_series().to_list(),
                )
            )
            == expected_neighbors
        )

        # Ensure per-position radii on a hex grid are not overwritten by in-between offsets
        var_radii = grid_hexagonal.get_neighborhood(radius=[1, 4], pos=[[5, 4], [5, 5]])
        first_center = var_radii.filter(
            (pl.col("dim_0_center") == 5) & (pl.col("dim_1_center") == 4)
        )
        second_center = var_radii.filter(
            (pl.col("dim_0_center") == 5) & (pl.col("dim_1_center") == 5)
        )
        assert len(first_center) == 6
        assert first_center["radius"].max() == 1
        assert second_center["radius"].max() == 4

    def test_get_neighbors(
        self,
        fix2_AgentSet: ExampleAgentSet,
        grid_moore: Grid,
        grid_hexagonal: Grid,
        grid_von_neumann: Grid,
        grid_moore_torus: Grid,
    ):
        # Place agents in the grid
        unique_ids = get_unique_ids(grid_moore.model)
        grid_moore.move_agents(
            unique_ids[[0, 1, 2, 3, 4, 5, 6, 7]],
            [[0, 0], [0, 1], [0, 2], [1, 0], [1, 2], [2, 0], [2, 1], [2, 2]],
        )

        # Test with radius = int, pos=GridCoordinate
        neighbors = grid_moore.get_neighbors(radius=1, pos=[1, 1])
        assert_frame_equal(
            neighbors.select("agent_id", "dim_0", "dim_1").unique(),
            pl.DataFrame(
                {
                    "agent_id": unique_ids[[0, 1, 2, 3, 4, 5, 6, 7]],
                    "dim_0": [0, 0, 0, 1, 1, 2, 2, 2],
                    "dim_1": [0, 1, 2, 0, 2, 0, 1, 2],
                }
            ),
            check_row_order=False,
        )

        # Test with Sequence[int], pos=Sequence[GridCoordinate]
        neighbors = grid_moore.get_neighbors(radius=[1, 2], pos=[[1, 1], [2, 2]])
        assert_frame_equal(
            neighbors.select("agent_id", "dim_0", "dim_1").unique(),
            pl.DataFrame(
                {
                    "agent_id": unique_ids[[0, 1, 2, 3, 4, 5, 6, 7]],
                    "dim_0": [0, 0, 0, 1, 1, 2, 2, 2],
                    "dim_1": [0, 1, 2, 0, 2, 0, 1, 2],
                }
            ),
            check_row_order=False,
        )

        # Test with agent=int
        neighbors = grid_moore.get_neighbors(radius=1, agents=unique_ids[0])
        assert_frame_equal(
            neighbors.select("agent_id", "dim_0", "dim_1").unique(),
            pl.DataFrame(
                {"agent_id": unique_ids[[1, 3]], "dim_0": [0, 1], "dim_1": [1, 0]}
            ),
            check_row_order=False,
        )

        # Test with agent=Sequence[int]
        neighbors = grid_moore.get_neighbors(radius=[1, 2], agents=unique_ids[[0, 7]])
        assert_frame_equal(
            neighbors.select("agent_id", "dim_0", "dim_1").unique(),
            pl.DataFrame(
                {
                    "agent_id": unique_ids[[0, 1, 2, 3, 4, 5, 6]],
                    "dim_0": [0, 0, 0, 1, 1, 2, 2],
                    "dim_1": [0, 1, 2, 0, 2, 0, 1],
                }
            ),
            check_row_order=False,
        )

        # Test with include_center
        neighbors = grid_moore.get_neighbors(radius=1, pos=[1, 1], include_center=True)
        assert_frame_equal(
            neighbors.select("agent_id", "dim_0", "dim_1").unique(),
            pl.DataFrame(
                {
                    "agent_id": unique_ids[[0, 1, 2, 3, 4, 5, 6, 7]],
                    "dim_0": [0, 0, 0, 1, 1, 2, 2, 2],
                    "dim_1": [0, 1, 2, 0, 2, 0, 1, 2],
                }
            ),
            check_row_order=False,
        )

        # Test with torus
        grid_moore_torus.move_agents(
            unique_ids[[0, 1, 2, 3, 4, 5, 6, 7]],
            [[2, 2], [2, 0], [2, 1], [0, 2], [0, 1], [1, 2], [1, 0], [1, 1]],
        )
        neighbors = grid_moore_torus.get_neighbors(radius=1, pos=[0, 0])
        assert_frame_equal(
            neighbors.select("agent_id", "dim_0", "dim_1").unique(),
            pl.DataFrame(
                {
                    "agent_id": unique_ids[[0, 1, 2, 3, 4, 5, 6, 7]],
                    "dim_0": [2, 2, 2, 0, 0, 1, 1, 1],
                    "dim_1": [2, 0, 1, 2, 1, 2, 0, 1],
                }
            ),
            check_row_order=False,
        )

        # Test with radius and pos of different length
        with pytest.raises(ValueError):
            neighbors = grid_moore.get_neighbors(radius=[1, 2], pos=[1, 1])

        # Test with von_neumann neighborhood
        grid_von_neumann.move_agents(
            unique_ids[[0, 1, 2, 3]], [[0, 1], [1, 0], [1, 2], [2, 1]]
        )
        neighbors = grid_von_neumann.get_neighbors(radius=1, pos=[1, 1])
        assert_frame_equal(
            neighbors.select("agent_id", "dim_0", "dim_1").unique(),
            pl.DataFrame(
                {
                    "agent_id": unique_ids[[0, 1, 2, 3]],
                    "dim_0": [0, 1, 1, 2],
                    "dim_1": [1, 0, 2, 1],
                }
            ),
            check_row_order=False,
        )

        # Test with hexagonal neighborhood (odd cell [5,4] and even cell [5,5])
        unique_ids = get_unique_ids(grid_hexagonal.model)
        grid_hexagonal.move_agents(
            unique_ids[:8],
            [[4, 4], [4, 5], [5, 3], [5, 5], [6, 3], [6, 4], [5, 4], [5, 6]],
        )
        neighbors = grid_hexagonal.get_neighbors(radius=[2, 3], pos=[[5, 4], [5, 5]])
        assert_frame_equal(
            neighbors.select("agent_id", "dim_0", "dim_1").unique(),
            pl.DataFrame(
                {
                    "agent_id": unique_ids[:8],
                    "dim_0": [4, 4, 5, 5, 6, 6, 5, 5],
                    "dim_1": [4, 5, 3, 5, 3, 4, 4, 6],
                }
            ),
            check_row_order=False,
            check_column_order=False,
        )

    @pytest.mark.parametrize("by", ["agents", "pos"])
    def test_neighbors_say_whose_neighbor_they_are(self, model: Model, by: str):
        grid = Grid(model, [5, 5])
        coords = [[0, 0], [0, 1], [0, 1], [4, 4]]
        grid.place_agents([1, 2, 3, 4], coords)
        centers = {"agents": [1, 2, 4]} if by == "agents" else {"pos": [coords[0]]}
        columns = ["agent_id_center" if by == "agents" else "dim_0_center", "agent_id"]
        found = grid.get_neighbors(1, **centers).select(columns).rows()
        # Agents 2 and 3 share a cell, which isn't a neighbor of itself
        assert (
            sorted(found)
            == {
                "agents": [(1, 2), (1, 3), (2, 1)],
                "pos": [(0, 2), (0, 3)],
            }[by]
        )
        found = grid.get_neighbors(0, agents=[2], include_center=True)
        assert sorted(found["agent_id"]) == [2, 3]

    def test_is_available(self, grid_moore: Grid):
        # Test with GridCoordinate
        result = grid_moore.is_available([0, 0])
        assert isinstance(result, pl.DataFrame)
        assert result.select(pl.col("available")).to_series().to_list() == [False]
        result = grid_moore.is_available([1, 1])
        assert result.select(pl.col("available")).to_series().to_list() == [True]

        # Test with GridCoordinates
        result = grid_moore.is_available([[0, 0], [1, 1]])
        assert result.select(pl.col("available")).to_series().to_list() == [False, True]

    def test_is_empty(self, grid_moore: Grid):
        # Test with GridCoordinate
        result = grid_moore.is_empty([0, 0])
        assert isinstance(result, pl.DataFrame)
        assert result.select(pl.col("empty")).to_series().to_list() == [False]
        result = grid_moore.is_empty([1, 1])
        assert result.select(pl.col("empty")).to_series().to_list() == [False]

        # Test with GridCoordinates
        result = grid_moore.is_empty([[0, 0], [1, 1]])
        assert result.select(pl.col("empty")).to_series().to_list() == [False, False]

    def test_is_full(self, grid_moore: Grid):
        # Test with GridCoordinate
        result = grid_moore.is_full([0, 0])
        assert isinstance(result, pl.DataFrame)
        assert result.select(pl.col("full")).to_series().to_list() == [True]
        result = grid_moore.is_full([1, 1])
        assert result.select(pl.col("full")).to_series().to_list() == [False]

        # Test with GridCoordinates
        result = grid_moore.is_full([[0, 0], [1, 1]])
        assert result.select(pl.col("full")).to_series().to_list() == [True, False]

    def test_move_agents(
        self,
        grid_moore: Grid,
        fix1_AgentSet: ExampleAgentSet,
        fix2_AgentSet: ExampleAgentSet,
    ):
        # Test with IdsLike
        unique_ids = get_unique_ids(grid_moore.model)
        space = deepcopy(grid_moore).move_agents(agents=unique_ids[1], pos=[1, 1])
        assert space.remaining_capacity == (2 * 3 * 3 - 2)
        assert_frame_equal(
            space.agents,
            pl.DataFrame(
                {"agent_id": unique_ids[[0, 1]], "dim_0": [0, 1], "dim_1": [0, 1]}
            ),
            check_row_order=False,
        )

        # Test with AgentSet
        with pytest.warns(RuntimeWarning):
            space = deepcopy(grid_moore).move_agents(
                agents=fix2_AgentSet,
                pos=[[0, 2], [1, 0], [2, 0], [0, 1]],
            )
        assert space.remaining_capacity == (2 * 3 * 3 - 6)
        assert_frame_equal(
            space.agents,
            pl.DataFrame(
                {
                    "agent_id": unique_ids[[0, 1, 4, 5, 6, 7]],
                    "dim_0": [0, 1, 0, 1, 2, 0],
                    "dim_1": [0, 1, 2, 0, 0, 1],
                }
            ),
            check_row_order=False,
        )

        # Test with Collection[AgentSet]
        with pytest.warns(RuntimeWarning):
            space = deepcopy(grid_moore).move_agents(
                agents=[fix1_AgentSet, fix2_AgentSet],
                pos=[[0, 2], [1, 2], [2, 2], [0, 1], [1, 1], [2, 1], [0, 0], [1, 0]],
            )
        assert space.remaining_capacity == (2 * 3 * 3 - 8)
        assert_frame_equal(
            space.agents,
            pl.DataFrame(
                {
                    "agent_id": unique_ids[[0, 1, 2, 3, 4, 5, 6, 7]],
                    "dim_0": [0, 1, 2, 0, 1, 2, 0, 1],
                    "dim_1": [2, 2, 2, 1, 1, 1, 0, 0],
                }
            ),
            check_row_order=False,
        )

        # Raises ValueError if len(agents) != len(pos)
        with pytest.raises(ValueError):
            space = deepcopy(grid_moore).move_agents(
                agents=unique_ids[[0, 1]], pos=[[0, 0], [1, 1], [2, 2]]
            )

        # Test with AgentSetRegistry, pos=DataFrame
        pos = pl.DataFrame(
            {
                "dim_0": [0, 1, 2, 0, 1, 2, 0, 1],
                "dim_1": [2, 2, 2, 1, 1, 1, 0, 0],
            }
        )

        with pytest.warns(RuntimeWarning):
            space = deepcopy(grid_moore).move_agents(
                agents=grid_moore.model.sets,
                pos=pos,
            )
        assert space.remaining_capacity == (2 * 3 * 3 - 8)
        assert_frame_equal(
            space.agents,
            pl.DataFrame(
                {
                    "agent_id": unique_ids[[0, 1, 2, 3, 4, 5, 6, 7]],
                    "dim_0": [0, 1, 2, 0, 1, 2, 0, 1],
                    "dim_1": [2, 2, 2, 1, 1, 1, 0, 0],
                }
            ),
            check_row_order=False,
        )

        # Test with agents=int, pos=DataFrame
        pos = pl.DataFrame({"dim_0": [0], "dim_1": [2]})
        space = deepcopy(grid_moore).move_agents(agents=unique_ids[1], pos=pos)
        assert space.remaining_capacity == (2 * 3 * 3 - 2)
        assert_frame_equal(
            space.agents,
            pl.DataFrame(
                {"agent_id": unique_ids[[0, 1]], "dim_0": [0, 0], "dim_1": [0, 2]}
            ),
            check_row_order=False,
        )

    def test_move_to_available(self, grid_moore: Grid):
        # Test with GridCoordinate
        unique_ids = get_unique_ids(grid_moore.model)
        last = None
        different = False
        for _ in range(10):
            available_cells = grid_moore.available_cells
            space = deepcopy(grid_moore).move_to_available(unique_ids[0])
            if last is not None and not different:
                if (
                    space.agents.select(pl.col("dim_0", "dim_1")).to_numpy() != last
                ).any():
                    different = True
            assert (
                space.agents.select(pl.col("dim_0", "dim_1")).row(0)
                in available_cells.rows()
            )
            last = space.agents.select(pl.col("dim_0", "dim_1")).to_numpy()
        assert different

        # Test with GridCoordinates
        last = None
        different = False
        for _ in range(10):
            available_cells = grid_moore.available_cells
            space = deepcopy(grid_moore).move_to_available(unique_ids[[0, 1]])
            if last is not None and not different:
                if (
                    space.agents.select(pl.col("dim_0", "dim_1")).to_numpy() != last
                ).any():
                    different = True
            assert (
                space.agents.select(pl.col("dim_0", "dim_1")).row(0)
                in available_cells.rows()
            ) and (
                space.agents.select(pl.col("dim_0", "dim_1")).row(1)
                in available_cells.rows()
            )
            last = space.agents.select(pl.col("dim_0", "dim_1")).to_numpy()
        assert different

        # Test with AgentSet
        last = None
        different = False
        for _ in range(10):
            available_cells = grid_moore.available_cells
            space = deepcopy(grid_moore).move_to_available(grid_moore.model.sets)
            if last is not None and not different:
                if (space.agents.select(pl.col("dim_0")).to_numpy() != last).any():
                    different = True
            assert (
                space.agents.select(pl.col("dim_0", "dim_1")).row(0)
                in available_cells.rows()
            ) and (
                space.agents.select(pl.col("dim_0", "dim_1")).row(1)
                in available_cells.rows()
            )
            last = space.agents.select(pl.col("dim_0")).to_numpy()
        assert different

    def test_move_to_empty(self, grid_moore: Grid):
        # Test with GridCoordinate
        unique_ids = get_unique_ids(grid_moore.model)
        last = None
        different = False
        for _ in range(10):
            empty_cells = grid_moore.empty_cells
            space = deepcopy(grid_moore).move_to_empty(unique_ids[0])
            if last is not None and not different:
                if (
                    space.agents.select(pl.col("dim_0", "dim_1")).to_numpy() != last
                ).any():
                    different = True
            assert (
                space.agents.filter(pl.col("agent_id") == unique_ids[0]).row(0)[1:]
                in empty_cells.rows()
            )
            last = space.agents.select(pl.col("dim_0", "dim_1")).to_numpy()
        assert different

        # Test with GridCoordinates
        last = None
        different = False
        for _ in range(10):
            empty_cells = grid_moore.empty_cells
            space = deepcopy(grid_moore).move_to_empty(unique_ids[[0, 1]])
            if last is not None and not different:
                if (
                    space.agents.select(pl.col("dim_0", "dim_1")).to_numpy() != last
                ).any():
                    different = True
            assert (
                space.agents.select(pl.col("dim_0", "dim_1")).row(0)
                in empty_cells.rows()
            ) and (
                space.agents.select(pl.col("dim_0", "dim_1")).row(1)
                in empty_cells.rows()
            )
            last = space.agents.select(pl.col("dim_0", "dim_1")).to_numpy()
        assert different

        # Test with AgentSet
        last = None
        different = False
        for _ in range(10):
            empty_cells = grid_moore.empty_cells
            space = deepcopy(grid_moore).move_to_empty(grid_moore.model.sets[0])
            if last is not None and not different:
                if (space.agents.select(pl.col("dim_0")).to_numpy() != last).any():
                    different = True
            assert (
                space.agents.select(pl.col("dim_0", "dim_1")).row(0)
                in empty_cells.rows()
            ) and (
                space.agents.select(pl.col("dim_0", "dim_1")).row(1)
                in empty_cells.rows()
            )
            last = space.agents.select(pl.col("dim_0")).to_numpy()
        assert different

    def test_out_of_bounds(self, grid_moore: Grid):
        # Test with GridCoordinate
        out_of_bounds = grid_moore.out_of_bounds([11, 11])
        assert isinstance(out_of_bounds, pl.DataFrame)
        assert out_of_bounds.shape == (1, 3)
        assert out_of_bounds.columns == ["dim_0", "dim_1", "out_of_bounds"]
        assert out_of_bounds.row(0) == (11, 11, True)

        # Test with GridCoordinates
        out_of_bounds = grid_moore.out_of_bounds([[0, 0], [11, 11]])
        assert isinstance(out_of_bounds, pl.DataFrame)
        assert out_of_bounds.shape == (2, 3)
        assert out_of_bounds.columns == ["dim_0", "dim_1", "out_of_bounds"]
        assert out_of_bounds.row(0) == (0, 0, False)
        assert out_of_bounds.row(1) == (11, 11, True)

    def test_place_agents(
        self,
        grid_moore: Grid,
        fix1_AgentSet: ExampleAgentSet,
        fix2_AgentSet: ExampleAgentSet,
    ):
        # Test with IdsLike
        unique_ids = get_unique_ids(grid_moore.model)
        with pytest.warns(RuntimeWarning):
            space = deepcopy(grid_moore).place_agents(
                agents=unique_ids[[1, 2]], pos=[[1, 1], [2, 2]]
            )
        assert space.remaining_capacity == (2 * 3 * 3 - 3)
        assert len(space.agents) == 3
        assert (
            space.agents.select(pl.col("agent_id")).to_series().to_list()
            == unique_ids[
                [
                    0,
                    1,
                    2,
                ]
            ].to_list()
        )
        assert space.agents.select(pl.col("dim_0")).to_series().to_list() == [0, 1, 2]
        assert space.agents.select(pl.col("dim_1")).to_series().to_list() == [0, 1, 2]

        # Test with agents not in the model
        with pytest.raises(ValueError):
            space = deepcopy(grid_moore).place_agents(
                agents=[0, 1],
                pos=[[0, 0], [1, 0]],
            )

        # Test with AgentSet
        space = deepcopy(grid_moore).place_agents(
            agents=fix2_AgentSet,
            pos=[[0, 2], [1, 0], [2, 0], [0, 1]],
        )
        unique_ids = get_unique_ids(space.model)
        assert space.remaining_capacity == (2 * 3 * 3 - 6)
        assert len(space.agents) == 6
        assert_frame_equal(
            space.agents,
            pl.DataFrame(
                {
                    "agent_id": unique_ids[
                        [
                            0,
                            1,
                            4,
                            5,
                            6,
                            7,
                        ]
                    ],
                    "dim_0": [
                        0,
                        1,
                        0,
                        1,
                        2,
                        0,
                    ],
                    "dim_1": [
                        0,
                        1,
                        2,
                        0,
                        0,
                        1,
                    ],
                }
            ),
            check_row_order=False,
        )

        # Test with Collection[AgentSet]
        with pytest.warns(RuntimeWarning):
            space = deepcopy(grid_moore).place_agents(
                agents=[fix1_AgentSet, fix2_AgentSet],
                pos=[[0, 2], [1, 2], [2, 2], [0, 1], [1, 1], [2, 1], [0, 0], [1, 0]],
            )
        unique_ids = get_unique_ids(space.model)
        assert space.remaining_capacity == (2 * 3 * 3 - 8)
        assert_frame_equal(
            space.agents,
            pl.DataFrame(
                {
                    "agent_id": unique_ids[
                        [
                            0,
                            1,
                            2,
                            3,
                            4,
                            5,
                            6,
                            7,
                        ]
                    ],
                    "dim_0": [
                        0,
                        1,
                        2,
                        0,
                        1,
                        2,
                        0,
                        1,
                    ],
                    "dim_1": [
                        2,
                        2,
                        2,
                        1,
                        1,
                        1,
                        0,
                        0,
                    ],
                }
            ),
            check_row_order=False,
        )

        # Test with AgentSetRegistry, pos=DataFrame
        pos = pl.DataFrame(
            {
                "dim_0": [0, 1, 2, 0, 1, 2, 0, 1],
                "dim_1": [2, 2, 2, 1, 1, 1, 0, 0],
            }
        )
        with pytest.warns(RuntimeWarning):
            space = deepcopy(grid_moore).place_agents(
                agents=grid_moore.model.sets,
                pos=pos,
            )
        assert space.remaining_capacity == (2 * 3 * 3 - 8)
        assert_frame_equal(
            space.agents,
            pl.DataFrame(
                {
                    "agent_id": unique_ids[
                        [
                            0,
                            1,
                            2,
                            3,
                            4,
                            5,
                            6,
                            7,
                        ]
                    ],
                    "dim_0": [
                        0,
                        1,
                        2,
                        0,
                        1,
                        2,
                        0,
                        1,
                    ],
                    "dim_1": [
                        2,
                        2,
                        2,
                        1,
                        1,
                        1,
                        0,
                        0,
                    ],
                }
            ),
            check_row_order=False,
        )

        # Test with agents=unique_id, pos=DataFrame
        pos = pl.DataFrame({"dim_0": [0], "dim_1": [2]})
        with pytest.warns(RuntimeWarning):
            space = deepcopy(grid_moore).place_agents(agents=unique_ids[1], pos=pos)
        assert space.remaining_capacity == (2 * 3 * 3 - 2)
        assert_frame_equal(
            space.agents,
            pl.DataFrame(
                {"agent_id": unique_ids[[0, 1]], "dim_0": [0, 0], "dim_1": [0, 2]}
            ),
            check_row_order=False,
        )

    def test_place_to_available(self, grid_moore: Grid):
        # Test with GridCoordinate
        unique_ids = get_unique_ids(grid_moore.model)
        last = None
        different = False
        for _ in range(10):
            available_cells = grid_moore.available_cells
            space = deepcopy(grid_moore).place_to_available(unique_ids[0])
            if last is not None and not different:
                if (
                    space.agents.select(pl.col("dim_0", "dim_1")).to_numpy() != last
                ).any():
                    different = True
            assert (
                space.agents.select(pl.col("dim_0", "dim_1")).row(0)
                in available_cells.rows()
            )
            last = space.agents.select(pl.col("dim_0", "dim_1")).to_numpy()
        assert different

        # Test with GridCoordinates
        last = None
        different = False
        for _ in range(10):
            available_cells = grid_moore.available_cells
            space = deepcopy(grid_moore).place_to_available(unique_ids[[0, 1]])
            if last is not None and not different:
                if (
                    space.agents.select(pl.col("dim_0", "dim_1")).to_numpy() != last
                ).any():
                    different = True
            assert (
                space.agents.select(pl.col("dim_0", "dim_1")).row(0)
                in available_cells.rows()
            ) and (
                space.agents.select(pl.col("dim_0", "dim_1")).row(1)
                in available_cells.rows()
            )
            last = space.agents.select(pl.col("dim_0", "dim_1")).to_numpy()
        assert different

        # Test with AgentSet
        last = None
        different = False
        for _ in range(10):
            available_cells = grid_moore.available_cells
            space = deepcopy(grid_moore).place_to_available(grid_moore.model.sets)
            if last is not None and not different:
                if (space.agents.select(pl.col("dim_0")).to_numpy() != last).any():
                    different = True
            assert (
                space.agents.select(pl.col("dim_0", "dim_1")).row(0)
                in available_cells.rows()
            ) and (
                space.agents.select(pl.col("dim_0", "dim_1")).row(1)
                in available_cells.rows()
            )
            last = space.agents.select(pl.col("dim_0")).to_numpy()
        assert different

    def test_place_to_empty(self, grid_moore: Grid):
        # Test with GridCoordinate
        unique_ids = get_unique_ids(grid_moore.model)
        last = None
        different = False
        for _ in range(10):
            empty_cells = grid_moore.empty_cells
            space = deepcopy(grid_moore).place_to_empty(unique_ids[0])
            if last is not None and not different:
                if (
                    space.agents.select(pl.col("dim_0", "dim_1")).to_numpy() != last
                ).any():
                    different = True
            assert (
                space.agents.filter(pl.col("agent_id") == unique_ids[0]).row(0)[1:]
                in empty_cells.rows()
            )
            last = space.agents.select(pl.col("dim_0", "dim_1")).to_numpy()
        assert different

        # Test with GridCoordinates
        last = None
        different = False
        for _ in range(10):
            empty_cells = grid_moore.empty_cells
            space = deepcopy(grid_moore).place_to_empty(unique_ids[[0, 1]])
            if last is not None and not different:
                if (
                    space.agents.select(pl.col("dim_0", "dim_1")).to_numpy() != last
                ).any():
                    different = True
            assert (
                space.agents.select(pl.col("dim_0", "dim_1")).row(0)
                in empty_cells.rows()
            ) and (
                space.agents.select(pl.col("dim_0", "dim_1")).row(1)
                in empty_cells.rows()
            )
            last = space.agents.select(pl.col("dim_0", "dim_1")).to_numpy()
        assert different

        # Test with AgentSet
        last = None
        different = False
        for _ in range(10):
            empty_cells = grid_moore.empty_cells
            space = deepcopy(grid_moore).place_to_empty(grid_moore.model.sets[0])
            if last is not None and not different:
                if (space.agents.select(pl.col("dim_0")).to_numpy() != last).any():
                    different = True
            assert (
                space.agents.select(pl.col("dim_0", "dim_1")).row(0)
                in empty_cells.rows()
            ) and (
                space.agents.select(pl.col("dim_0", "dim_1")).row(1)
                in empty_cells.rows()
            )
            last = space.agents.select(pl.col("dim_0")).to_numpy()
        assert different

    def test_random_agents(self, grid_moore: Grid):
        different = False
        agents0 = grid_moore.random_agents(1)
        for _ in range(100):
            agents1 = grid_moore.random_agents(1)
            if (agents0.to_numpy() != agents1.to_numpy()).all():
                different = True
                break
        assert different

    def test_random_pos(self, grid_moore: Grid):
        different = False
        last = None
        for _ in range(10):
            random_pos = grid_moore.random_pos(5)
            assert isinstance(random_pos, pl.DataFrame)
            assert len(random_pos) == 5
            assert random_pos.columns == ["dim_0", "dim_1"]
            assert (
                not grid_moore.out_of_bounds(random_pos)
                .select(pl.col("out_of_bounds"))
                .to_series()
                .any()
            )
            if last is not None and not different:
                if (last.to_numpy() != random_pos.to_numpy()).any():
                    different = True
                break
            last = random_pos
        assert different

    def test_remove_agents(
        self,
        grid_moore: Grid,
        fix1_AgentSet: ExampleAgentSet,
        fix2_AgentSet: ExampleAgentSet,
    ):
        unique_ids = get_unique_ids(grid_moore.model)
        grid_moore.move_agents(
            unique_ids[[0, 1, 2, 3, 4, 5, 6, 7]],
            [[0, 0], [0, 1], [1, 0], [1, 1], [1, 2], [2, 0], [2, 1], [2, 2]],
        )
        capacity = grid_moore.remaining_capacity
        # Test with IdsLike
        space = deepcopy(grid_moore).remove_agents(unique_ids[[1, 2]])
        assert space.agents.shape == (6, 3)
        assert space.remaining_capacity == capacity + 2
        assert (
            space.agents.select(pl.col("agent_id")).to_series().to_list()
            == unique_ids[
                [
                    0,
                    3,
                    4,
                    5,
                    6,
                    7,
                ]
            ].to_list()
        )
        assert [
            x for id in [s.index for s in space.model.sets] for x in id.to_list()
        ] == unique_ids[:8].to_list()

        # Test with AgentSet
        space = deepcopy(grid_moore).remove_agents(fix1_AgentSet)
        assert space.agents.shape == (4, 3)
        assert space.remaining_capacity == capacity + 4
        assert (
            space.agents.select(pl.col("agent_id")).to_series().to_list()
            == unique_ids[
                [
                    4,
                    5,
                    6,
                    7,
                ]
            ].to_list()
        )
        assert [
            x for id in [s.index for s in space.model.sets] for x in id.to_list()
        ] == unique_ids[:8].to_list()

        # Test with Collection[AgentSet]
        space = deepcopy(grid_moore).remove_agents([fix1_AgentSet, fix2_AgentSet])
        assert [
            x for id in [s.index for s in space.model.sets] for x in id.to_list()
        ] == unique_ids[:8].to_list()
        assert space.agents.is_empty()
        assert space.remaining_capacity == capacity + 8
        # Test with AgentSetRegistry
        space = deepcopy(grid_moore).remove_agents(grid_moore.model.sets)
        assert space.remaining_capacity == capacity + 8
        assert space.agents.is_empty()
        assert [
            x for id in [s.index for s in space.model.sets] for x in id.to_list()
        ] == unique_ids[:8].to_list()

    def test_sample_cells(self, grid_moore: Grid):
        # Test with default parameters
        replacement = False
        same = True
        last = None
        for _ in range(10):
            result = grid_moore.sample_cells(10)
            assert len(result) == 10
            assert isinstance(result, pl.DataFrame)
            assert result.columns == ["dim_0", "dim_1"]
            counts = result.group_by("dim_0", "dim_1").agg(pl.len())
            if not replacement and (counts.select(pl.col("len")) > 1).to_series().any():
                replacement = True
            if same and last is not None:
                same = (result.to_numpy() == last).all()
            if not same and replacement:
                break
            last = result.to_numpy()
        assert replacement and not same

        # Capacity doesn't matter for any cell
        assert len(grid_moore.sample_cells(100)) == 100

        # Test with 'empty' cell_type
        result = grid_moore.sample_cells(14, cell_type="empty")
        assert len(result) == 14
        assert isinstance(result, pl.DataFrame)
        assert result.columns == ["dim_0", "dim_1"]
        counts = result.group_by("dim_0", "dim_1").agg(pl.len())

        ## (0, 1) and (1, 1) are not in the result
        assert not (
            result.select(pl.col("dim_0") == 0).to_series()
            & (result.select(pl.col("dim_1") == 0)).to_series()
        ).any(), "Found (0, 1) in the result"
        assert not (
            result.select(pl.col("dim_0") == 1).to_series()
            & (result.select(pl.col("dim_1") == 1)).to_series()
        ).any(), "Found (1, 1) in the result"

        # 14 should be the max number of empty cells
        with pytest.raises(ValueError):
            grid_moore.sample_cells(15, cell_type="empty")

        # Test with 'available' cell_type
        result = grid_moore.sample_cells(16, cell_type="available")
        assert len(result) == 16
        assert isinstance(result, pl.DataFrame)
        assert result.columns == ["dim_0", "dim_1"]
        counts = result.group_by("dim_0", "dim_1").agg(pl.len())

        # 16 should be the max number of available cells
        with pytest.raises(ValueError):
            grid_moore.sample_cells(17, cell_type="available")

        # Test with 'full' cell_type and no replacement
        grid_moore.set_cells([[0, 0], [1, 1]], properties={"capacity": 1})
        result = grid_moore.sample_cells(2, cell_type="full", with_replacement=False)
        assert len(result) == 2
        assert isinstance(result, pl.DataFrame)
        assert result.columns == ["dim_0", "dim_1"]
        assert (
            (
                result.select(pl.col("dim_0") == 0).to_series()
                & (result.select(pl.col("dim_1") == 0)).to_series()
            )
            | (
                result.select(pl.col("dim_0") == 1).to_series()
                & (result.select(pl.col("dim_1") == 1)).to_series()
            )
        ).all()
        # 2 should be the max number of full cells
        with pytest.raises(ValueError):
            grid_moore.sample_cells(3, cell_type="full", with_replacement=False)

    def test_set_cells(self, model: Model):
        # Initialize Grid
        grid_moore = Grid(model, dimensions=[3, 3], capacity=2)

        # Test with GridCoordinate
        grid_moore.set_cells(
            [0, 0], properties={"capacity": 1, "property_0": "value_0"}
        )
        assert grid_moore.remaining_capacity == (2 * 3 * 3 - 1)
        cell_df = grid_moore.get_cells([0, 0])
        assert cell_df["capacity"][0] == 1
        assert cell_df["property_0"][0] == "value_0"

        # Test with GridCoordinates
        grid_moore.set_cells(
            [[1, 1], [2, 2]], properties={"capacity": 3, "property_1": "value_1"}
        )
        assert grid_moore.remaining_capacity == (2 * 3 * 3 - 1 + 2)
        cell_df = grid_moore.get_cells([[1, 1], [2, 2]])
        assert cell_df["capacity"][0] == 3
        assert cell_df["property_1"][0] == "value_1"
        assert cell_df["capacity"][1] == 3
        assert cell_df["property_1"][1] == "value_1"

        cell_df = grid_moore.get_cells([0, 0])
        assert cell_df["capacity"][0] == 1
        assert cell_df["property_0"][0] == "value_0"

        # Test with DataFrame
        df = pl.DataFrame(
            {"dim_0": [0, 1, 2], "dim_1": [0, 1, 2], "capacity": [2, 2, 2]}
        )
        grid_moore.set_cells(df)
        assert grid_moore.remaining_capacity == (2 * 3 * 3)

        cells_df = grid_moore.get_cells([[0, 0], [1, 1], [2, 2]])
        assert cells_df["capacity"][0] == 2
        assert cells_df["capacity"][1] == 2
        assert cells_df["capacity"][2] == 2
        assert cells_df["property_0"][0] == "value_0"
        assert cells_df["property_1"][1] == "value_1"
        assert cells_df["property_1"][2] == "value_1"

        # Add 2 agents to a cell, then set the cell capacity to 1
        unique_ids = get_unique_ids(grid_moore.model)
        grid_moore.place_agents(unique_ids[[1, 2]], [[0, 0], [0, 0]])
        with pytest.raises(ValueError):
            grid_moore.set_cells([0, 0], properties={"capacity": 1})

    def test_swap_agents(
        self,
        grid_moore: Grid,
        fix1_AgentSet: ExampleAgentSet,
        fix2_AgentSet: ExampleAgentSet,
    ):
        unique_ids = get_unique_ids(grid_moore.model)
        grid_moore.move_agents(
            unique_ids[[0, 1, 2, 3, 4, 5, 6, 7]],
            [[0, 0], [0, 1], [1, 0], [1, 1], [1, 2], [2, 0], [2, 1], [2, 2]],
        )
        # Test with IdsLike
        space = deepcopy(grid_moore).swap_agents(unique_ids[[0, 1]], unique_ids[[2, 3]])
        assert (
            space.agents.filter(pl.col("agent_id") == unique_ids[0]).row(0)[1:]
            == grid_moore.agents.filter(pl.col("agent_id") == unique_ids[2]).row(0)[1:]
        )
        assert (
            space.agents.filter(pl.col("agent_id") == unique_ids[1]).row(0)[1:]
            == grid_moore.agents.filter(pl.col("agent_id") == unique_ids[3]).row(0)[1:]
        )
        assert (
            space.agents.filter(pl.col("agent_id") == unique_ids[2]).row(0)[1:]
            == grid_moore.agents.filter(pl.col("agent_id") == unique_ids[0]).row(0)[1:]
        )
        assert (
            space.agents.filter(pl.col("agent_id") == unique_ids[3]).row(0)[1:]
            == grid_moore.agents.filter(pl.col("agent_id") == unique_ids[1]).row(0)[1:]
        )
        # Test with AgentSets
        space = deepcopy(grid_moore).swap_agents(fix1_AgentSet, fix2_AgentSet)
        assert (
            space.agents.filter(pl.col("agent_id") == unique_ids[0]).row(0)[1:]
            == grid_moore.agents.filter(pl.col("agent_id") == unique_ids[4]).row(0)[1:]
        )
        assert (
            space.agents.filter(pl.col("agent_id") == unique_ids[1]).row(0)[1:]
            == grid_moore.agents.filter(pl.col("agent_id") == unique_ids[5]).row(0)[1:]
        )
        assert (
            space.agents.filter(pl.col("agent_id") == unique_ids[2]).row(0)[1:]
            == grid_moore.agents.filter(pl.col("agent_id") == unique_ids[6]).row(0)[1:]
        )
        assert (
            space.agents.filter(pl.col("agent_id") == unique_ids[3]).row(0)[1:]
            == grid_moore.agents.filter(pl.col("agent_id") == unique_ids[7]).row(0)[1:]
        )

    def test_torus_adj(self, grid_moore: Grid, grid_moore_torus: Grid):
        # Test with non-toroidal grid
        with pytest.raises(ValueError):
            grid_moore.torus_adj([10, 10])

        # Test with toroidal grid (GridCoordinate)
        adj_df = grid_moore_torus.torus_adj([10, 8])
        assert isinstance(adj_df, pl.DataFrame)
        assert adj_df.shape == (1, 2)
        assert adj_df.columns == ["dim_0", "dim_1"]
        assert adj_df.row(0) == (1, 2)

        # Test with toroidal grid (GridCoordinates)
        adj_df = grid_moore_torus.torus_adj([[10, 8], [15, 11]])
        assert isinstance(adj_df, pl.DataFrame)
        assert adj_df.shape == (2, 2)
        assert adj_df.columns == ["dim_0", "dim_1"]
        assert adj_df.row(0) == (1, 2)
        assert adj_df.row(1) == (0, 2)

    def test___getitem__(self, grid_moore: Grid):
        # Test out of bounds
        with pytest.raises(ValueError):
            grid_moore[[5, 5]]

        # Test with GridCoordinate
        unique_ids = get_unique_ids(grid_moore.model)
        df = grid_moore[[0, 0]]
        assert_frame_equal(
            df,
            pl.DataFrame(
                {
                    "dim_0": [0],
                    "dim_1": [0],
                    "capacity": [1],
                    "property_0": ["value_0"],
                    "agent_id": unique_ids[0],
                }
            ),
            check_dtypes=False,
        )

        # Test with GridCoordinates
        df = grid_moore[[[0, 0], [1, 1]]]
        assert_frame_equal(
            df,
            pl.DataFrame(
                {
                    "dim_0": [0, 1],
                    "dim_1": [0, 1],
                    "capacity": [1, 3],
                    "property_0": ["value_0", "value_0"],
                    "agent_id": unique_ids[[0, 1]],
                }
            ),
            check_dtypes=False,
        )

    def test___setitem__(self, grid_moore: Grid):
        # Test with out-of-bounds
        with pytest.raises(ValueError):
            grid_moore[[5, 5]] = {"capacity": 10}

        # Test with GridCoordinate
        grid_moore[[0, 0]] = {"capacity": 10}
        assert grid_moore.get_cells([[0, 0]])["capacity"][0] == 10
        # Test with GridCoordinates
        grid_moore[[[0, 0], [1, 1]]] = {"capacity": 20}
        assert grid_moore.get_cells([[0, 0], [1, 1]]).select(
            pl.col("capacity")
        ).to_series().to_list() == [20, 20]

    # Property tests
    def test_agents(self, grid_moore: Grid):
        unique_ids = get_unique_ids(grid_moore.model)
        assert_frame_equal(
            grid_moore.agents,
            pl.DataFrame(
                {"agent_id": unique_ids[[0, 1]], "dim_0": [0, 1], "dim_1": [0, 1]}
            ),
        )

    def test_available_cells(self, grid_moore: Grid):
        result = grid_moore.available_cells
        assert len(result) == 8
        assert isinstance(result, pl.DataFrame)
        assert result.columns == ["dim_0", "dim_1"]

    def test_cells(self, grid_moore: Grid):
        result = grid_moore.cells
        unique_ids = get_unique_ids(grid_moore.model)
        assert_frame_equal(
            result,
            pl.DataFrame(
                {
                    "dim_0": [0, 1],
                    "dim_1": [0, 1],
                    "capacity": [1, 3],
                    "property_0": ["value_0", "value_0"],
                    "agent_id": unique_ids[[0, 1]],
                }
            ),
            check_dtypes=False,
        )

    def test_empty_cells(self, grid_moore: Grid):
        result = grid_moore.empty_cells
        assert len(result) == 7
        assert isinstance(result, pl.DataFrame)
        assert result.columns == ["dim_0", "dim_1"]

    def test_full_cells(self, grid_moore: Grid):
        grid_moore.set_cells([[0, 0], [1, 1]], {"capacity": 1})
        result = grid_moore.full_cells
        assert len(result) == 2
        assert isinstance(result, pl.DataFrame)
        assert result.columns == ["dim_0", "dim_1"]
        assert (
            (
                result.select(pl.col("dim_0") == 0).to_series()
                & (result.select(pl.col("dim_1") == 0)).to_series()
            )
            | (
                result.select(pl.col("dim_0") == 1).to_series()
                & (result.select(pl.col("dim_1") == 1)).to_series()
            )
        ).all()

    def test_model(self, grid_moore: Grid, model: Model):
        assert grid_moore.model == model

    def test_rng(self, grid_moore: Grid):
        assert grid_moore.rng is grid_moore.model.rng

    def test_remaining_capacity(self, grid_moore: Grid):
        assert grid_moore.remaining_capacity == (3 * 3 * 2 - 2)

    @pytest.mark.parametrize("torus", [False, True])
    @pytest.mark.parametrize(
        "neighborhood", ["moore", "von_neumann", "cross", "hexagonal"]
    )
    def test_neighborhood_matches_reference(
        self, model: Model, neighborhood: str, torus: bool
    ):
        """Compare with plain Python, for centers that share cells and for a radius that wraps around."""
        width, height = 5, 4
        centers, radii = [(0, 0), (1, 0), (0, 0), (4, 3)], [1, 3, 2, 4]

        def distance(a: int, b: int) -> int | None:
            if neighborhood == "hexagonal":
                return max(abs(a), abs(b), abs(a + b))
            if neighborhood == "moore":
                return max(abs(a), abs(b))
            if neighborhood == "cross" and a and b:
                return None  # only straight lines
            return abs(a) + abs(b)

        def reference(x: int, y: int, radius: int) -> list[tuple[int, ...]]:
            cells = {}
            for a, b in product(range(-radius, radius + 1), repeat=2):
                cell, d = (x + a, y + b), distance(a, b)
                if torus:
                    cell = (cell[0] % width, cell[1] % height)
                elif not (0 <= cell[0] < width and 0 <= cell[1] < height):
                    continue
                if d is not None and d <= radius and cell != (x, y):
                    cells[cell] = min(d, cells.get(cell, d))
            return [(*cell, d, x, y) for cell, d in cells.items()]

        grid = Grid(model, [width, height], torus=torus, neighborhood_type=neighborhood)
        ids = get_unique_ids(model)[: len(centers)]
        grid.place_agents(ids, centers)
        columns = ["dim_0", "dim_1", "radius", "dim_0_center", "dim_1_center"]
        for radius in (1, 2, 4, radii):
            each = radius if isinstance(radius, list) else [radius] * len(centers)
            expected = [n for c, r in zip(centers, each) for n in reference(*c, r)]
            for by in ({"pos": centers}, {"agents": ids}):
                found = grid.get_neighborhood(radius, **by).select(columns)
                assert sorted(found.rows()) == sorted(expected)

    def test_swap_several_pairs(self, model: Model):
        grid = Grid(model, [5, 5])
        ids = get_unique_ids(model)[:4]
        grid.place_agents(ids, [[0, 0], [1, 1], [2, 2], [3, 3]])
        grid.swap_agents(ids[[0, 1]], ids[[3, 2]])
        assert dict(grid.agents.select("agent_id", "dim_0").rows()) == dict(
            zip(ids, [3, 2, 1, 0])
        )

    def test_one_coordinate_out_of_bounds(self, model: Model):
        grid = Grid(model, [5, 5])
        ids = get_unique_ids(model)
        coords = [[0, 10], [-1, 2], [5, 0], [4, 4]]
        assert grid.out_of_bounds(coords)["out_of_bounds"].to_list() == [
            True,
            True,
            True,
            False,
        ]
        for pos in coords[:3]:
            with pytest.raises(ValueError, match="in-bound"):
                grid.place_agents(ids[:1], pos)
        assert grid.agents.is_empty()

    def test_placing_wraps_on_torus(self, model: Model):
        grid = Grid(model, [5, 5], torus=True, capacity=1)
        ids = get_unique_ids(model)[:2]
        grid.place_agents(ids, [[-1, 2], [5, 7]])
        assert grid.agents.select("dim_0", "dim_1").rows() == [(4, 2), (0, 2)]
        assert grid.is_full([[4, 2], [0, 2]])["full"].all()

    def test_cell_capacity_is_enforced(self, model: Model):
        grid = Grid(model, [5, 5], capacity=1)
        ids = get_unique_ids(model)
        with pytest.raises(ValueError, match="Not enough capacity"):
            grid.place_agents(ids[:2], [[1, 1], [1, 1]])
        grid.place_agents(ids[:2], [[1, 1], [2, 2]])
        with pytest.raises(ValueError, match="Not enough capacity"):
            grid.move_agents(ids[:1], [2, 2])
        # A refused move changes nothing
        assert grid.remaining_capacity == 23
        assert grid.is_full([[1, 1], [2, 2]])["full"].all()
        # Trading places is possible
        grid.move_agents(ids[:2], [[2, 2], [1, 1]])
        assert grid.remaining_capacity == 23

    def test_same_agent_twice(self, model: Model):
        ids = get_unique_ids(model)
        with pytest.raises(ValueError, match="multiple times"):
            Grid(model, [5, 5]).place_agents(ids[[0, 0]], [[1, 1], [2, 2]])
        grid = Grid(model, [5, 5])
        grid.place_agents(ids[:3], [[0, 0], [1, 1], [2, 2]])
        with pytest.raises(ValueError, match="multiple times"):
            grid.swap_agents(ids[[0, 0]], ids[[1, 2]])

    @pytest.mark.parametrize("cell_type", ["empty", "available"])
    def test_default_capacity(self, model: Model, cell_type: str):
        grid = Grid(model, [5, 5])
        getattr(grid, f"place_to_{cell_type}")(model.sets)
        getattr(grid, f"move_to_{cell_type}")(model.sets)
        assert len(grid.agents) == 8
        assert len(grid.random_pos(3)) == 3

    def test_three_dimensions(self, model: Model):
        for neighborhood, size in {
            "moore": 124,
            "von_neumann": 24,
            "cross": 12,
        }.items():
            grid = Grid(model, [5, 5, 5], neighborhood_type=neighborhood)
            assert len(grid.get_neighborhood(2, pos=[[2, 2, 2]])) == size
        with pytest.raises(ValueError):
            Grid(model, [5, 5, 5], neighborhood_type="hexagonal")

    def test_shortest_way_on_torus(self, model: Model):
        grid = Grid(model, [10, 5], torus=True)
        way = {"pos0": [[0, 0], [9, 4], [1, 1]], "pos1": [[9, 4], [0, 0], [3, 3]]}
        assert grid.get_directions(**way).rows() == [(-1, -1), (1, 1), (2, 2)]
        assert grid.get_distances(**way)["distance"].round(2).to_list() == [
            1.41,
            1.41,
            2.83,
        ]

    @pytest.mark.parametrize("seed", range(5))
    def test_empty_cells_get_one_agent(self, seed: int):
        model = Model(rng=seed)
        agents = ExampleAgentSet(model)
        agents.add({"wealth": [0] * 9})
        model.sets.add(agents)
        grid = Grid(model, [3, 3], capacity=2)
        grid.place_to_empty(agents)
        assert grid.empty_cells.is_empty()
        with pytest.raises(ValueError):
            grid.move_to_empty([1])

    def test_random_pos_includes_full_cells(self, model: Model):
        grid = Grid(model, [2, 1], capacity=1)
        grid.place_agents([1], [0, 0])
        assert grid.random_pos(50)["dim_0"].n_unique() == 2

    def test_capacity_of_one_cell(self, model: Model):
        grid = Grid(model, [2, 2])
        grid.set_cells([0, 0], {"capacity": 1})
        grid.place_agents([1], [0, 0])
        assert grid.is_full([[0, 0], [0, 1]])["full"].to_list() == [True, False]
        with pytest.raises(ValueError, match="Not enough capacity"):
            grid.place_agents([2], [0, 0])
        assert Grid(model, [2, 2], capacity=0).available_cells.is_empty()

    def test_cells_on_torus_wrap(self, model: Model):
        grid = Grid(model, [3, 3], torus=True)
        grid.place_agents([1], [2, 0])
        assert grid.is_empty([[-1, 0], [0, 0]])["empty"].to_list() == [False, True]
        grid.set_cells([-1, 0], {"sugar": 5})
        assert grid.cells.select("dim_0", "dim_1", "sugar").rows() == [(2, 0, 5)]

    def test_set_cells_refuses_wrong_cells(self, model: Model):
        grid = Grid(model, [3, 3])
        for cells in ([[0, 3]], [[1, 1], [1, 1]]):
            with pytest.raises(ValueError):
                grid.set_cells(cells, {"sugar": 1})
        assert not hasattr(grid, "sugar")

    def test_set_cells_from_cells(self, model: Model):
        """Update a property for all cells, also if there are several agents in one."""
        grid = Grid(model, [3, 3], capacity=2)
        ids = get_unique_ids(model)
        grid.place_agents(ids[:3], [[0, 0], [0, 0], [1, 1]])
        grid.set_cells([[0, 0], [1, 1]], {"sugar_right": [1, 2]})
        for _ in range(2):
            grid.cells = grid.cells.with_columns(pl.col("sugar_right") + 1)
        grid.move_agents(ids[2:3], [2, 2])
        assert grid.cells.select(pl.exclude("capacity")).rows() == [
            (0, 0, 3, ids[0]),
            (0, 0, 3, ids[1]),
            (1, 1, 4, None),
        ]

    def test_set_cells_to_none(self, model: Model):
        grid = Grid(model, [3, 3], capacity=2)
        grid.set_cells([[0, 0], [1, 1]], {"capacity": 0, "sugar": 1})
        grid.set_cells([0, 0], {"capacity": None, "sugar": None})
        assert grid.cells.sort("dim_0").rows() == [
            (0, 0, None, None, None),
            (1, 1, 0, 1, None),
        ]
        assert grid.remaining_capacity == 16

    def test_failed_set_cells_changes_nothing(self, model: Model):
        grid = Grid(model, [3, 3], capacity=2)
        grid.set_cells([[0, 0], [1, 1]], {"sugar": 1})
        before = grid.cells
        with pytest.raises(TypeError, match="sugar"):
            grid.set_cells([0, 0], {"capacity": 0, "sugar": "much"})
        with pytest.raises(ValueError):
            grid.set_cells([0, 0], {"capacity": float("nan")})
        assert_frame_equal(grid.cells, before)
        assert grid.remaining_capacity == 18

    def test_get_cells_without_properties(self, model: Model):
        grid = Grid(model, [3, 3])
        grid.place_agents(1, [0, 0])
        assert grid.get_cells([[0, 0], [1, 1]])["agent_id"].to_list() == [1, None]

    @pytest.mark.parametrize(
        "pos",
        [
            np.array([[0.7, 1.9]]),
            np.array([[None, 1]]),
            np.array([[0, 1, 2]]),
            np.array(["a", "b"]),
            pl.DataFrame({"dim_0": [0.5], "dim_1": [1.0]}),
            pl.DataFrame({"dim_0": [None], "dim_1": [1]}),
        ],
    )
    def test_invalid_positions(self, pos):
        model = Model()
        model.sets.add(ExampleAgentSet(model))
        model.sets[0].add({"wealth": [1, 1], "age": [1, 1]})
        grid = Grid(model, [3, 3], capacity=1)
        grid.place_agents([1, 2], [[0, 0], [1, 1]])
        with pytest.raises(ValueError, match="[Pp]ositions|coordinates"):
            grid.move_agents(1, pos)
        with pytest.raises(ValueError, match="capacity"):
            grid.move_agents(2, [0, 0])

    @pytest.mark.parametrize("dtype", [pl.UInt64, pl.Int8, pl.Float64])
    def test_positions_of_other_types(self, model: Model, dtype):
        grid = Grid(model, [100, 100], torus=True)
        near = pl.DataFrame(
            {"dim_0": [3], "dim_1": [3]}, schema_overrides={"dim_0": dtype}
        )
        far = pl.DataFrame({"dim_0": [99], "dim_1": [1]}).cast(dtype)
        assert grid.get_directions(near, far).rows() == [(-4, -2)]
        grid.place_agents(1, far)
        assert set(grid.agents.dtypes) == {pl.Int64}
        grid.place_agents(np.array([2, 3]), np.array([[0, 1], [2, 3]]))
        assert grid.agents.sort("agent_id").rows() == [(1, 99, 1), (2, 0, 1), (3, 2, 3)]
        grid.move_agents([], [])
        assert len(grid.agents) == 3

    def test_radius_per_agent(self, model: Model):
        grid = Grid(model, [9, 9])
        cells = grid.get_neighborhood([2, 0, 1], pos=[[4, 4], [1, 1], [4, 5]])
        for column, size in ((4, 24), (5, 8)):
            assert len(cells.filter(dim_1_center=column)) == size
        assert len(cells) == 32
        with pytest.raises(TypeError, match="whole number"):
            grid.get_neighborhood(pl.Series([1.9]), pos=[4, 4])

    def test_hexagonal_directions(self, model: Model):
        grid = Grid(model, [9, 9], neighborhood_type="hexagonal", torus=True)
        with pytest.raises(NotImplementedError):
            grid.get_directions([0, 0], [4, 4])

    def test_ways_to_write_agents(self, model: Model):
        grid = Grid(model, [3, 3])
        grid.place_agents(np.int64(1), [0, 0])
        grid.place_agents(model.sets[0].df[1:3], [[1, 1], [2, 2]])
        assert grid.agents["agent_id"].sort().to_list() == [1, 2, 3]
        with pytest.raises(TypeError):
            grid.remove_agents([True, False])
        with pytest.raises(ValueError, match="missing"):
            grid.place_agents(pl.Series([4, None]), [[0, 1], [0, 2]])

    def test_negative_capacity(self, model: Model):
        with pytest.raises(ValueError):
            Grid(model, [3, 3], capacity=-1)
