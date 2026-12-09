# SPDX-License-Identifier: LicenseRef-PolyForm-Noncommercial-1.0.0
# Copyright (c) 2026 Mario Andrés Muñoz
"""The skill scripts in .claude/skills/ against the package.

evaluate (feature-proposal) and threshold_sweep (performance-thresholds) predict
what preprocessing, PRELIM and SIFTED will do with a metadata file, and verify
(feature-recovery) decides when a definition reproduces a column. These cases
keep those predictions tied to the package, so a change to the missing-value
rule, to PRELIM's labelling or to SIFTED's minimum fails here rather than
leaving the scripts quietly out of date.
"""

import dataclasses
import importlib.util
import subprocess
import sys
import warnings
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd
import pytest
from numpy.typing import NDArray

from instancespace.data.metadata import from_csv_file
from instancespace.data.options import InstanceSpaceOptions, PerformanceOptions
from instancespace.instance_space import InstanceSpace
from instancespace.stages import preprocessing
from instancespace.stages.prelim import PrelimStage
from instancespace.stages.preprocessing import PreprocessingStage
from instancespace.stages.sifted import SiftedStage

SKILLS = Path(__file__).parents[1] / ".claude" / "skills"
EVALUATE = SKILLS / "feature-proposal" / "scripts" / "evaluate.py"
SWEEP = SKILLS / "performance-thresholds" / "scripts" / "threshold_sweep.py"
VERIFY = SKILLS / "feature-recovery" / "scripts" / "verify.py"

N = 60
IDS = [f"i{i}" for i in range(N)]


def _load(path: Path, monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    spec = importlib.util.spec_from_file_location(path.stem, path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # threshold_sweep's dataclass resolves its annotations through sys.modules;
    # monkeypatch takes the entry out again when the test ends.
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


def _run(script: Path, *args: str | Path, code: int = 0) -> str:
    """Run a script to the end; a crash anywhere in its report fails the test."""
    done = subprocess.run(
        [sys.executable, str(script), *map(str, args)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert "Traceback" not in done.stderr, done.stderr
    assert done.returncode == code, done.stdout + done.stderr
    return done.stdout + done.stderr


@pytest.fixture()
def data() -> tuple[NDArray[np.double], NDArray[np.double], NDArray[np.double]]:
    """Three existing features, two outcomes tied to them, one good candidate."""
    rng = np.random.default_rng(3)
    e = rng.random((N, 3))
    y = np.c_[e[:, 0] + 0.1 * rng.random(N), 1 - e[:, 1] + 0.1 * rng.random(N)]
    c1 = e[:, 0] ** 2 + 0.05 * rng.random(N)
    return e, y, c1


def _table(prefix: str, x: NDArray[np.double]) -> dict[str, Any]:
    return {f"{prefix}{j}": x[:, j] for j in range(x.shape[1])}


def _write_metadata(
    folder: Path,
    x: NDArray[np.double],
    y: NDArray[np.double],
) -> Path:
    path = folder / "metadata.csv"
    frame = pd.DataFrame(
        {
            "Instances": IDS,
            **_table("feature_x", x),
            "Source": ["genA", "genB", "genC"] * (N // 3),
            "algo_a": y[:, 0],
            "algo_b": y[:, 1],
        },
    )
    frame.to_csv(path, index=False)
    return path


def _evaluate_on(
    folder: Path,
    e: NDArray[np.double] | None,
    c: NDArray[np.double],
    y: NDArray[np.double],
    code: int = 0,
) -> dict[str, str]:
    """Run evaluate and return each candidate's degeneracy line by name."""
    pd.DataFrame({"Instances": IDS, **_table("feature_c", c)}).to_csv(
        folder / "cand.csv",
        index=False,
    )
    pd.DataFrame({"Instances": IDS, "algo_a": y[:, 0], "algo_b": y[:, 1]}).to_csv(
        folder / "perf.csv",
        index=False,
    )
    args: list[str | Path] = [
        "--features",
        folder / "cand.csv",
        "--performance",
        folder / "perf.csv",
    ]
    if e is not None:
        pd.DataFrame({"Instances": IDS, **_table("feature_e", e)}).to_csv(
            folder / "exist.csv",
            index=False,
        )
        args += ["--existing", folder / "exist.csv"]
    out = _run(EVALUATE, *args, code=code)
    degeneracy = out.split("== reject 1")[1].split("== reject 2")[0]
    lines = {
        line.split()[0]: line
        for line in degeneracy.splitlines()
        if line.startswith("c") and line.split()[0][1:].isdigit()
    }
    lines["_all"] = out
    return lines


def test_evaluate_drops_what_preprocessing_drops(
    tmp_path: Path,
    data: tuple[NDArray[np.double], NDArray[np.double], NDArray[np.double]],
) -> None:
    # c1 misses 12 of 60 values, exactly the 20% cut, so preprocessing drops
    # the column; c2 misses one, so preprocessing keeps it with the gap in place.
    e, y, c1 = data
    rng = np.random.default_rng(5)
    c = np.c_[c1, rng.random(N), rng.random(N)]
    c[:12, 1] = np.nan
    c[5, 2] = np.nan
    lines = _evaluate_on(tmp_path, e, c, y)
    assert "FAIL" not in lines["c0"]
    assert "preprocessing would drop it" in lines["c1"]
    assert "1 missing, the build may stop" in lines["c2"]

    x = np.c_[e, c]
    labels = [f"x{j}" for j in range(x.shape[1])]
    new_x, _, _, new_labels, _ = (
        PreprocessingStage.remove_instances_with_many_missing_values(
            x=x,
            y=y,
            inst_labels=pd.Series(IDS),
            feat_labels=labels,
            s=None,
        )
    )
    assert "x4" not in new_labels
    assert "x5" in new_labels
    assert np.isnan(new_x[:, new_labels.index("x5")]).sum() == 1


def test_evaluate_survives_empty_or_infinite_candidate(
    tmp_path: Path,
    data: tuple[NDArray[np.double], NDArray[np.double], NDArray[np.double]],
) -> None:
    # A wholly missing or infinite candidate fails on its own and must not abort
    # the evaluation of the others.
    e, y, c1 = data
    rng = np.random.default_rng(5)
    for bad, reason in ((np.nan, "preprocessing would drop it"), (np.inf, "not load")):
        c = np.c_[c1, rng.random(N), np.full(N, bad)]
        lines = _evaluate_on(tmp_path, e, c, y)
        assert "FAIL" not in lines["c0"]
        assert reason in lines["c2"]
        assert "2/3 pass" in lines["_all"]

    # The package refuses an infinite value on loading.
    x = e.copy()
    x[4, 2] = np.inf
    assert from_csv_file(_write_metadata(tmp_path, x, y)) is None


def test_evaluate_small_feature_sets_follow_the_package(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    data: tuple[NDArray[np.double], NDArray[np.double], NDArray[np.double]],
) -> None:
    # The script hard-codes the package's two minimums; it must follow them.
    script = _load(EVALUATE, monkeypatch)
    assert script.SIFTED_MIN_FEATS == SiftedStage.MIN_FEAT_REQUIRED
    assert preprocessing.MIN_FEATURES == SiftedStage.MIN_FEAT_REQUIRED

    # Three features in all: SIFTED keeps every one, so a candidate that clears
    # the floor nowhere still passes.
    e, y, c1 = data
    rng = np.random.default_rng(5)
    lines = _evaluate_on(tmp_path, e[:, :2], rng.random((N, 1)), y)
    assert "3 or fewer features in all" in lines["_all"]
    correlation = lines["_all"].split("== reject 2")[1]
    row = next(r for r in correlation.splitlines() if r.startswith("c0 "))
    assert row.endswith("kept")
    assert "1/1 pass" in correlation

    # Two in all: preprocessing stops the build, and so does evaluate.
    lines = _evaluate_on(tmp_path, e[:, :1], c1[:, None], y, code=1)
    assert "only 2 usable feature(s) in all" in lines["_all"]
    with pytest.raises(ValueError, match="at least three features"):
        preprocessing.validate_viable_dimensions(np.c_[e[:, :1], c1], y)


def _prelim_labels(path: Path, epsilon: float) -> NDArray[np.bool_]:
    metadata = from_csv_file(path)
    assert metadata is not None
    defaults = InstanceSpaceOptions.default()
    perf = PerformanceOptions(
        max_perf=False,
        abs_perf=False,
        epsilon=epsilon,
        beta_threshold=defaults.perf.beta_threshold,
    )
    space = InstanceSpace(metadata, dataclasses.replace(defaults, perf=perf))
    out = space.run_until_stage(PrelimStage)
    return np.asarray(out["y_bin"], dtype=bool)


def test_sweep_labels_match_prelim(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    data: tuple[NDArray[np.double], NDArray[np.double], NDArray[np.double]],
) -> None:
    # The labels must be PRELIM's on the instances preprocessing keeps. Row 7
    # misses every outcome and row 9 every feature; both go.
    e, y, _ = data
    yg, x = y.copy(), e.copy()
    yg[7, :] = np.nan
    x[9, :] = np.nan
    path = _write_metadata(tmp_path, x, yg)
    sweep = _load(SWEEP, monkeypatch)
    r = sweep.threshold_sweep(str(path), epsilon=[0.05, 0.2, 0.5])
    assert r.data["nDropped"] == 2
    assert r.data["nIncomplete"] == 0
    for k, epsilon in enumerate(r.sweep["epsilon"]):
        np.testing.assert_array_equal(
            r.labels[k],
            _prelim_labels(path, float(epsilon)),
            err_msg=f"rung {k}",
        )


def test_sweep_counts_the_gaps_preprocessing_keeps(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    data: tuple[NDArray[np.double], NDArray[np.double], NDArray[np.double]],
) -> None:
    # Row 11 misses one outcome and row 12 one feature value. Preprocessing
    # keeps both, gaps and all, and the sweep must count them.
    e, y, _ = data
    yg, x = y.copy(), e.copy()
    yg[11, 0] = np.nan
    x[12, 1] = np.nan
    sweep = _load(SWEEP, monkeypatch)
    with pytest.warns(RuntimeWarning, match="the build may stop on them"):
        r = sweep.threshold_sweep(str(_write_metadata(tmp_path, x, yg)))
    assert r.data["nIncomplete"] == 2
    assert r.data["nMissingOutcome"] == 1

    new_x, new_y, _, _, _ = (
        PreprocessingStage.remove_instances_with_many_missing_values(
            x=x,
            y=yg,
            inst_labels=pd.Series(IDS),
            feat_labels=["x0", "x1", "x2"],
            s=None,
        )
    )
    gaps = np.isnan(new_x).any(axis=1) | np.isnan(new_y).any(axis=1)
    assert int(gaps.sum()) == r.data["nIncomplete"]


def test_sweep_refuses_infinite_and_accepts_negative(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    data: tuple[NDArray[np.double], NDArray[np.double], NDArray[np.double]],
) -> None:
    e, y, _ = data
    sweep = _load(SWEEP, monkeypatch)
    # An infinite value, outcome or feature, is refused on loading, so there
    # are no labels.
    yi, xi = y.copy(), e.copy()
    yi[4, 1] = np.inf
    xi[6, 0] = np.inf
    for x, yy in ((e, yi), (xi, y)):
        path = _write_metadata(tmp_path, x, yy)
        with pytest.warns(RuntimeWarning, match="infinite"):
            r = sweep.threshold_sweep(str(path), abs_perf=True, epsilon=[0.5])
        assert r.data["nInvalid"] == 1
        assert not r.labels
        assert from_csv_file(path) is None

    # The package accepts a negative value, so the sweep labels it.
    yn = y.copy()
    yn[4, 1] = -1.0
    path = _write_metadata(tmp_path, e, yn)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r = sweep.threshold_sweep(str(path), abs_perf=True, epsilon=[0.5])
    assert r.data["nInvalid"] == 0
    assert r.labels
    assert from_csv_file(path) is not None


def _write_defs(folder: Path, name: str, trim_values: str) -> Path:
    path = folder / f"{name}.py"
    path.write_text(
        "def load(path):\n"
        "    return {k: i for i, k in enumerate('abcd')}\n"
        f"TRIM = {trim_values}\n"
        "SIG = [12345.64, 0.1234561, 3.141592, 271.8282]\n"
        "DEFINITIONS = {\n"
        "    'feature_trim': lambda i: TRIM[i],\n"
        "    'feature_sig': lambda i: SIG[i],\n"
        "}\n",
    )
    return path


def _verdicts(folder: Path, defs: Path) -> list[str]:
    out = _run(
        VERIFY,
        "--features",
        folder / "feats.csv",
        "--defs",
        defs,
        "--instances",
        folder,
    )
    return [line.split()[1] for line in out.splitlines() if line.startswith("feature_")]


def test_verify_keeps_trimmed_cell_precision(tmp_path: Path) -> None:
    # A writer that trims trailing zeros prints 0.00 as 0. A wrong 0.49 against
    # that cell must not pass as EXACT, while a column at fixed significant
    # figures still matches at its own precision.
    (tmp_path / "feats.csv").write_text(
        "Instances,feature_trim,feature_sig\n"
        "a,0,12345.6\nb,0.2,0.123456\nc,0.4,3.14159\nd,0.6,271.828\n",
    )
    wrong = _write_defs(tmp_path, "defs_wrong", "[0.49, 0.2, 0.4, 0.6]")
    right = _write_defs(tmp_path, "defs_right", "[0.004, 0.2, 0.4, 0.6]")
    assert _verdicts(tmp_path, wrong) == ["PARTIAL", "EXACT"]
    assert _verdicts(tmp_path, right) == ["EXACT", "EXACT"]
