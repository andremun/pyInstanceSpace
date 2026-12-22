# SPDX-License-Identifier: LicenseRef-PolyForm-Noncommercial-1.0.0
# Copyright (c) 2024-2026 Mario Andrés Muñoz
"""Log messages follow the MATLAB toolkit's ``[STAGE] message`` format."""

import re
from collections.abc import Generator
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from loguru import logger

from instancespace import InstanceSpace
from instancespace.data.metadata import Metadata
from instancespace.data.options import InstanceSpaceOptions

N_INSTANCES = 60
STAGE_LINE = re.compile(
    r"\[(BUILD|EXPLORE|PRELIM|SIFTED|PILOT|CLOISTER|PYTHIA|TRACE|FILTER|OUTPUT)\] \S",
)


@pytest.fixture()
def messages() -> Generator[list[str], None, None]:
    """Collect every message at every level."""
    collected: list[str] = []
    sink = logger.add(lambda message: collected.append(message.record["message"]))
    yield collected
    logger.remove(sink)


def _metadata() -> Metadata:
    rng = np.random.default_rng(0)
    features = rng.normal(size=(N_INSTANCES, 5))
    table = pd.DataFrame(features, columns=[f"feature_{name}" for name in "abcde"])
    table.insert(0, "instances", [f"case{i}" for i in range(N_INSTANCES)])
    table["algo_fast"] = np.exp(features[:, 0])
    table["algo_robust"] = np.exp(-features[:, 0] + 0.1 * features[:, 1])
    return Metadata.from_data_frame(table)


def _options(**overrides: Any) -> InstanceSpaceOptions:  # noqa: ANN401
    settings: dict[str, Any] = {
        "general": {"verbose": True},
        "perf": {"abs_perf": True, "epsilon": 1.0},
        "pilot": {"n_tries": 2},
        "pythia": {"n_tuning_iter": 2},
    }
    return InstanceSpaceOptions.from_dict(settings | overrides)


@pytest.mark.parametrize(
    "overrides",
    [
        pytest.param({"trace": {"method": "legacy"}}, id="legacy"),
        pytest.param({"trace": {"method": "trace3"}}, id="trace3"),
        pytest.param({"pilot": {"n_tries": 2, "dims": 3}}, id="three-dimensional"),
        pytest.param({"pilot": {"method": "pls"}}, id="pls"),
        pytest.param(
            {"selvars": {"feats": ["a", "b", "c"], "density_flag": True}},
            id="selection-and-density",
        ),
    ],
)
def test_every_message_has_a_stage_and_no_decoration(
    overrides: dict[str, Any],
    messages: list[str],
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    """Build, export and exploration use one flat format and never print."""
    space = InstanceSpace(_metadata(), _options(**overrides))
    model = space.build()
    model.save_to_csv(tmp_path)
    space.explore(_metadata())
    space.close()

    assert messages
    for message in messages:
        first_line = message.splitlines()[0]
        assert STAGE_LINE.match(first_line), message
        assert "->" not in first_line
        assert "=>" not in first_line
        assert "---" not in first_line
        assert "===" not in first_line
        assert "  " not in first_line
    assert capsys.readouterr().out == ""


def test_shared_events_use_the_matlab_wording(messages: list[str]) -> None:
    """The main events can be compared line by line with a MATLAB log."""
    InstanceSpace(_metadata(), _options(trace={"method": "trace3"})).build()

    for expected in (
        "[PRELIM] Calling PRELIM for data pre-processing.",
        "[SIFTED] Calling SIFTED for automated feature selection.",
        "[SIFTED] Selecting features based on correlation with performance.",
        "[PILOT] Calling PILOT to find the optimal projection.",
        "[PILOT] PILOT has completed trial 1",
        "[CLOISTER] Finding empirical bounds using CLOISTER.",
        "[PYTHIA] Summoning PYTHIA to train the prediction models.",
        "[PYTHIA] Classifier: svm | Tuning: sobol (2 evals) | CV: 5-fold.",
        "[PYTHIA] PYTHIA trained 'fast'; 1 model left.",
        "[PYTHIA] PYTHIA trained 'robust'; no models left.",
        "[TRACE] Calling TRACE to perform the footprint analysis.",
        "[TRACE] TRACE3 is calculating the space area and density.",
        "[TRACE] Good performance footprint for 'fast'",
        "[TRACE] TRACE3 is calculating the beta-footprint.",
    ):
        assert expected in messages
    assert re.fullmatch(r"\[BUILD\] Completed in \d+\.\d s\.", messages[-1])
