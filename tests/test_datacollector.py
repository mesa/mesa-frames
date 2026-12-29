from pathlib import Path

import numpy as np
import polars as pl
import pytest

from mesa_frames import AgentSet, DataCollector, Model


class Animals(AgentSet):
    def step(self) -> None:
        self["energy"] += 1


@pytest.fixture
def model() -> Model:
    """A model with 3 wolves and 2 sheep. Only the sheep have wool."""
    model = Model(rng=42)
    wolves, sheep = Animals(model, "wolves"), Animals(model, "sheep")
    wolves.add({"energy": [1, 2, 3]})
    sheep.add({"energy": [10, 20], "wool": [0.5, 1.5]})
    model.sets.add([wolves, sheep])
    return model


def run_and_collect(model: Model, collector: DataCollector, steps: int) -> None:
    for _ in range(steps):
        model.run_for(1)
        collector.collect()


REPORTERS = {
    "model_reporters": {"n": lambda m: len(m.sets["wolves"])},
    "agent_reporters": {"energy": "energy", "wool": "wool"},
}


def test_model_data(model: Model):
    collector = DataCollector(
        model, model_reporters={"total": lambda m: m.sets["wolves"]["energy"].sum()}
    )
    run_and_collect(model, collector, 2)
    assert collector.data["model"].rows(named=True) == [
        {"time": 1.0, "seed": "42", "batch": 0, "total": 9},
        {"time": 2.0, "seed": "42", "batch": 0, "total": 12},
    ]
    assert collector.data["agent"].is_empty()


def test_agent_data_has_a_row_per_agent(model: Model):
    """Sets of different sizes, one of which lacks a column."""
    collector = DataCollector(
        model,
        agent_reporters={
            "energy": "energy",
            "wool": "wool",
            "double": lambda s: s["energy"] * 2,
            "bald": lambda s: s["wool"] < 1 if s.name == "sheep" else None,
        },
    )
    run_and_collect(model, collector, 2)
    data = collector.data["agent"]
    assert data.columns[:5] == ["time", "seed", "batch", "agent_set", "unique_id"]
    assert data.filter(time=1.0).drop("time", "seed", "batch").rows() == [
        ("wolves", 1, 2, None, 4, None),
        ("wolves", 2, 3, None, 6, None),
        ("wolves", 3, 4, None, 8, None),
        ("sheep", 4, 11, 0.5, 22, True),
        ("sheep", 5, 21, 1.5, 42, False),
    ]
    assert len(data) == 10


def test_batch_counts_collections_at_the_same_time(model: Model):
    collector = DataCollector(model, **REPORTERS)
    collector.collect()
    collector.collect()
    model.run_for(1)
    collector.collect()
    assert collector.data["model"].select("time", "batch").rows() == [
        (0.0, 0),
        (0.0, 1),
        (1.0, 0),
    ]


def test_conditional_collect(model: Model):
    collector = DataCollector(model, trigger=lambda m: m.time % 2 == 0, **REPORTERS)
    for _ in range(4):
        model.run_for(1)
        collector.conditional_collect()
    assert collector.data["model"]["time"].to_list() == [2.0, 4.0]
    with pytest.raises(ValueError, match="no trigger"):
        DataCollector(model, **REPORTERS).conditional_collect()


@pytest.mark.parametrize("storage", ["csv", "parquet"])
def test_flush(model: Model, tmp_path: Path, storage: str):
    folder = tmp_path / "new" / "run_1"
    read = getattr(pl, f"read_{storage}")
    collector = DataCollector(model, storage=storage, storage_uri=folder, **REPORTERS)
    run_and_collect(model, collector, 2)
    expected = collector.data
    collector.flush()
    assert collector.data["model"].is_empty()
    collector.flush()  # Nothing new, so no files
    run_and_collect(model, collector, 1)
    collector.flush()
    assert len(list(folder.iterdir())) == 4
    assert read(folder / f"agent_0.{storage}").shape == expected["agent"].shape
    model_data = pl.concat(read(f) for f in sorted(folder.glob("model_*")))
    assert model_data["time"].to_list() == [1.0, 2.0, 3.0]


def test_runs_dont_overwrite_each_other(model: Model, tmp_path: Path):
    options = {"storage": "csv", "storage_uri": tmp_path, **REPORTERS}
    first, second = DataCollector(model, **options), DataCollector(model, **options)
    first.collect()
    second.collect()
    first.flush()
    before = (tmp_path / "model_0.csv").read_text()
    with pytest.raises(FileExistsError):
        second.flush()
    assert len(second.data["model"]) == 1  # Still in memory
    assert (tmp_path / "model_0.csv").read_text() == before
    with pytest.raises(FileExistsError, match="another folder"):
        DataCollector(model, **options)


def test_failed_flush_keeps_the_data(model: Model, tmp_path: Path):
    # CSV can't hold lists. The model data is written before that
    collector = DataCollector(
        model,
        model_reporters=REPORTERS["model_reporters"],
        agent_reporters={"pair": lambda s: pl.Series([[1, 2]] * len(s))},
        storage="csv",
        storage_uri=tmp_path,
    )
    collector.collect()
    with pytest.raises(pl.exceptions.ComputeError):
        collector.flush()
    assert len(collector.data["agent"]) == 5
    assert [f.name for f in tmp_path.iterdir()] == ["model_0.csv"]
    collector.collect()
    with pytest.raises(pl.exceptions.ComputeError):
        collector.flush()  # The same error, and no complaint about model_0


def test_spawned_seeds_differ():
    models = [Model(rng=rng) for rng in np.random.default_rng(5).spawn(2)]
    assert [DataCollector(model).seed for model in models] == ["5:0", "5:1"]


def test_mistakes(model: Model):
    with pytest.raises(ValueError, match="needs a folder"):
        DataCollector(model, storage="csv")
    with pytest.raises(ValueError, match="time"):
        DataCollector(model, model_reporters={"time": lambda m: 1})
    with pytest.raises(ValueError, match="nothing to flush to"):
        DataCollector(model).flush()
    with pytest.raises(KeyError, match="wol"):
        DataCollector(model, agent_reporters={"wool": "wol"}).collect()
    with pytest.raises(TypeError, match="each of the 3 agents"):
        DataCollector(model, agent_reporters={"n": lambda s: s["energy"][:1]}).collect()


def test_error_in_a_reporter_leaves_no_half_collection(model: Model):
    collector = DataCollector(
        model,
        model_reporters=REPORTERS["model_reporters"],
        agent_reporters={"wool": lambda s: s["wool"]},
    )
    with pytest.raises(pl.exceptions.ColumnNotFoundError):
        collector.collect()
    assert collector.data["model"].is_empty()


def test_column_that_changes_type(model: Model):
    collector = DataCollector(
        model, model_reporters={"half": lambda m: m.time / 2 if m.time else None}
    )
    collector.collect()
    run_and_collect(model, collector, 1)
    assert collector.data["model"]["half"].to_list() == [None, 0.5]


def test_column_of_a_removed_set(model: Model):
    collector = DataCollector(model, agent_reporters=REPORTERS["agent_reporters"])
    collector.collect()
    model.sets.remove("sheep")  # The only set with wool
    collector.collect()
    last = collector.data["agent"].filter(batch=1)
    assert last["agent_set"].to_list() == ["wolves"] * 3
    assert last["wool"].to_list() == [None] * 3
    model.sets.remove("wolves")
    collector.collect()  # No sets left
    assert len(collector.data["agent"]) == 8


def test_sets_with_different_types_in_a_column(model: Model):
    goats = Animals(model, "goats")
    goats.add({"energy": ["high"]})
    model.sets.add(goats)
    collector = DataCollector(model, agent_reporters={"energy": "energy"})
    with pytest.raises(TypeError, match="'energy' has values of type Int64"):
        collector.collect()
    assert collector.data["agent"].is_empty()


def test_column_that_changes_to_text_between_collections(model: Model):
    collector = DataCollector(model, agent_reporters={"energy": "energy"})
    collector.collect()
    model.sets["wolves"]["energy"] = "high"
    model.sets["sheep"]["energy"] = "low"
    with pytest.raises(TypeError, match="'energy' has values of type Int64"):
        collector.collect()
    assert len(collector.data["agent"]) == 5


def test_integers_and_floats_go_together(model: Model):
    collector = DataCollector(model, agent_reporters={"energy": "energy"})
    collector.collect()
    model.sets["wolves"]["energy"] = 0.5
    collector.collect()
    assert collector.data["agent"]["energy"].dtype == pl.Float64
