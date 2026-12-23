# SPDX-License-Identifier: LicenseRef-PolyForm-Noncommercial-1.0.0
# Copyright (c) 2024-2026 Mario Andrés Muñoz
"""Negative performance stops training and exploration, and reruns stay raw (#377)."""

from typing import Any

import numpy as np
import pandas as pd
import pytest

from instancespace import InstanceSpace
from instancespace.data.metadata import Metadata
from instancespace.data.options import InstanceSpaceOptions
from instancespace.stages.pilot import PilotStage
from instancespace.stages.prelim import PrelimStage
from instancespace.stages.preprocessing import PreprocessingStage
from instancespace.stages.sifted import SiftedStage

N_INSTANCES = 40


def _table() -> pd.DataFrame:
    """Return a small table with two learnable algorithms."""
    rng = np.random.default_rng(0)
    features = rng.normal(size=(N_INSTANCES, 3))
    table = pd.DataFrame(features, columns=["feature_a", "feature_b", "feature_c"])
    table.insert(0, "instances", [f"case{i}" for i in range(N_INSTANCES)])
    table["algo_fast"] = np.exp(features[:, 0])
    table["algo_robust"] = np.exp(-features[:, 0])
    return table


def _space(table: pd.DataFrame, **options: Any) -> InstanceSpace:  # noqa: ANN401
    settings = {"perf": {"abs_perf": True, "epsilon": 1.0}, **options}
    return InstanceSpace(
        Metadata.from_data_frame(table),
        InstanceSpaceOptions.from_dict(settings),
    )


def test_training_names_the_negative_algorithm_and_instance() -> None:
    """The build stops in PRELIM and says what to correct."""
    table = _table()
    table.loc[3, "algo_robust"] = -1.0

    with pytest.raises(ValueError, match=r"algorithms: robust; instances: case3\."):
        _space(table).run_until_stage(PrelimStage)


def test_training_ignores_an_algorithm_that_is_not_selected() -> None:
    """Only the selected portfolio has to satisfy the check."""
    table = _table()
    table["algo_unused"] = -1.0

    output = _space(table, selvars={"algos": ["fast", "robust"]}).run_until_stage(
        PrelimStage,
    )

    assert output["algo_labels"] == ["fast", "robust"]


def test_exploration_rejects_negative_outcomes_before_predicting() -> None:
    """Evaluation applies the same rule as training."""
    space = _space(_table())
    space.build()
    test_table = _table().head(5)
    space.explore(Metadata.from_data_frame(test_table))
    test_table.loc[2, "algo_fast"] = -0.5

    with pytest.raises(ValueError, match=r"algorithms: fast; instances: case2\."):
        next(space.explore_stage_iter(Metadata.from_data_frame(test_table)))


def test_rerunning_a_stage_uses_its_original_inputs() -> None:
    """A second PRELIM or SIFTED run must not process its own output."""
    space = _space(_table())
    space.run_stage(PreprocessingStage)
    first = space.run_stage(PrelimStage)
    first_sifted = space.run_stage(SiftedStage)
    space.run_stage(PilotStage)

    second_sifted = space.run_stage(SiftedStage)
    second = space.run_stage(PrelimStage)

    np.testing.assert_array_equal(second_sifted.x, first_sifted.x)
    np.testing.assert_array_equal(second.y_bin, first.y_bin)
    np.testing.assert_array_equal(second.x, first.x)
    np.testing.assert_array_equal(second.y, first.y)
    np.testing.assert_array_equal(second.y_raw, first.y_raw)
