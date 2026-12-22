# SPDX-License-Identifier: LicenseRef-PolyForm-Noncommercial-1.0.0
# Copyright (c) 2024-2026 Mario Andrés Muñoz
"""Defines a comprehensive set of data classes used in the instance space analysis.

These classes are designed to encapsulate various aspects of the data and the results
of different analytical processes, facilitating a structured and organized approach
to data analysis and model building.
"""

from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING, Any, TypeVar

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from shapely.geometry import MultiPolygon, Polygon

from instancespace.utils.alpha_shape import TetrahedralMesh, remove_slivers
from instancespace.utils.boundary import boundary_faces
from instancespace.utils.footprint_membership import footprint_covers

if TYPE_CHECKING:
    from instancespace.stages.pilot_viewpoint import PilotViewpointResult

# MATLAB TRACE_legacy.m calls rmslivers(footprint.polygon, 1e-2) on the joined
# cluster outlines, after trace.sliver_tolerance has been applied to each one.
LEGACY_FOOTPRINT_SLIVER_TOLERANCE = 0.01


def pointwise_covers(
    polygon: Polygon | MultiPolygon | TetrahedralMesh,
    points: NDArray[np.double],
    tolerance: float = 0.0,
) -> NDArray[np.bool_]:
    """Apply the shared MATLAB/Python closed-boundary TRACE membership policy."""
    return footprint_covers(polygon, points, tolerance)


@dataclass(frozen=True)
class Data:
    """Holds initial dataset from metadata and processed data after operations."""

    inst_labels: pd.Series  # type: ignore[type-arg]
    feat_labels: list[str]
    algo_labels: list[str]
    x: NDArray[np.double]
    y: NDArray[np.double]
    x_raw: NDArray[np.double]
    y_raw: NDArray[np.double]
    y_bin: NDArray[np.bool_]
    y_best: NDArray[np.double]
    p: NDArray[np.int_]
    num_good_algos: NDArray[np.double]
    beta: NDArray[np.bool_]
    s: pd.Series | None  # type: ignore[type-arg]
    # uniformity: float | None

    T = TypeVar("T", bound="Data")

    @classmethod
    def from_stage_runner_output(
        cls: type[T],
        stage_runner_output: dict[str, Any],
    ) -> T:
        """Initialize a Data object from the output of an InstanceSpace StageRunner.

        Parameters
        ----------
        cls : type[T]
            The class.
        stage_runner_output : dict[str, Any]
            The output of the StageRunner for an InstanceSpace.

        Returns
        -------
        Data
            The Data object.
        """
        return cls(
            inst_labels=stage_runner_output["inst_labels"],
            feat_labels=stage_runner_output["feat_labels"],
            algo_labels=stage_runner_output["algo_labels"],
            x=stage_runner_output["x"],
            y=stage_runner_output["y"],
            x_raw=stage_runner_output["x_raw"],
            y_raw=stage_runner_output["y_raw"],
            y_bin=stage_runner_output["y_bin"],
            y_best=stage_runner_output["y_best"],
            p=stage_runner_output["p"],
            num_good_algos=stage_runner_output["num_good_algos"],
            beta=stage_runner_output["beta"],
            s=stage_runner_output["s"],
            # uniformity=stage_runner_output["uniformity"],
        )


@dataclass(frozen=True)
class DataDense:
    """Retain full instance data before density-based subsampling.

    Stores processed and raw features/performance, derived good/bad labels,
    winners, and instance metadata so SIFTED can re-filter instances using its
    selected features.
    """

    inst_labels: pd.Series  # type: ignore[type-arg]
    x: NDArray[np.double]
    y: NDArray[np.double]
    x_raw: NDArray[np.double]
    y_raw: NDArray[np.double]
    y_bin: NDArray[np.bool_]
    y_best: NDArray[np.double]
    p: NDArray[np.int_]
    num_good_algos: NDArray[np.double]
    beta: NDArray[np.bool_]
    s: pd.Series | None  # type: ignore[type-arg]


@dataclass(frozen=True)
class PrelimOut:
    """Contains preliminary output metrics calculated from the data."""

    med_val: NDArray[np.double]
    iq_range: NDArray[np.double]
    hi_bound: NDArray[np.double]
    lo_bound: NDArray[np.double]
    min_x: NDArray[np.double]
    lambda_x: NDArray[np.double]
    mu_x: NDArray[np.double]
    sigma_x: NDArray[np.double]
    min_y: float
    lambda_y: NDArray[np.double]
    sigma_y: NDArray[np.double]
    mu_y: NDArray[np.double]

    T = TypeVar("T", bound="PrelimOut")

    @classmethod
    def from_stage_runner_output(
        cls: type[T],
        stage_runner_output: dict[str, Any],
    ) -> T:
        """Initialize a PrelimOut object from the output of InstanceSpace StageRunner.

        Parameters
        ----------
        cls : type[T]
            The class.
        stage_runner_output : dict[str, Any]
            The output of the StageRunner for an InstanceSpace.

        Returns
        -------
        PrelimOut
            The PrelimOut object.
        """
        return cls(
            med_val=stage_runner_output["med_val"],
            iq_range=stage_runner_output["iq_range"],
            hi_bound=stage_runner_output["hi_bound"],
            lo_bound=stage_runner_output["lo_bound"],
            min_x=stage_runner_output["min_x"],
            lambda_x=stage_runner_output["lambda_x"],
            mu_x=stage_runner_output["mu_x"],
            sigma_x=stage_runner_output["sigma_x"],
            min_y=stage_runner_output["min_y"],
            lambda_y=stage_runner_output["lambda_y"],
            sigma_y=stage_runner_output["sigma_y"],
            mu_y=stage_runner_output["mu_y"],
        )


@dataclass(frozen=True)
class SiftedOut:
    """Results of the sifting process in the data analysis pipeline."""

    selvars: NDArray[np.intc]
    rho: NDArray[np.double] | None
    pval: NDArray[np.double] | None
    silhouette_scores: list[float] | None
    clust: NDArray[np.bool_] | None

    T = TypeVar("T", bound="SiftedOut")

    @classmethod
    def from_stage_runner_output(
        cls: type[T],
        stage_runner_output: dict[str, Any],
    ) -> T:
        """Initialize a SiftedOut object from the output of InstanceSpace StageRunner.

        Parameters
        ----------
        cls : type[T]
            The class.
        stage_runner_output : dict[str, Any]
            The output of the StageRunner for an InstanceSpace.

        Returns
        -------
        SiftedOut
            The SiftedOut object.
        """
        return cls(
            selvars=stage_runner_output["selvars"],
            rho=stage_runner_output["rho"],
            pval=stage_runner_output["pval"],
            silhouette_scores=stage_runner_output["silhouette_scores"],
            clust=stage_runner_output["clust"],
        )


@dataclass(frozen=True)
class PilotOut:
    """Results of the Pilot process in the data analysis pipeline."""

    X0: NDArray[np.double] | None  # not sure about the dimensions
    alpha: NDArray[np.double] | None
    eoptim: NDArray[np.double] | None
    perf: NDArray[np.double] | None
    a: NDArray[np.double]
    z: NDArray[np.double]
    c: NDArray[np.double]
    b: NDArray[np.double]
    error: NDArray[np.double]  # or just the double
    r2: NDArray[np.double]
    summary: pd.DataFrame
    viewpoint: "PilotViewpointResult | None" = None
    x_mean: NDArray[np.double] | None = None

    T = TypeVar("T", bound="PilotOut")

    @classmethod
    def from_stage_runner_output(
        cls: type[T],
        stage_runner_output: dict[str, Any],
    ) -> T:
        """Initialize a PilotOut object from the output of an InstanceSpace StageRunner.

        Parameters
        ----------
        cls : type[T]
            The class.
        stage_runner_output : dict[str, Any]
            The output of the StageRunner for an InstanceSpace.

        Returns
        -------
        PilotOut
            The PilotOut object.
        """
        return cls(
            X0=stage_runner_output["X0"],
            alpha=stage_runner_output["alpha"],
            eoptim=stage_runner_output["eoptim"],
            perf=stage_runner_output["perf"],
            a=stage_runner_output["a"],
            z=stage_runner_output["z"],
            c=stage_runner_output["c"],
            b=stage_runner_output["b"],
            error=stage_runner_output["error"],
            r2=stage_runner_output["r2"],
            summary=stage_runner_output["pilot_summary"],
            viewpoint=stage_runner_output.get("viewpoint"),
            x_mean=stage_runner_output.get("pilot_x_mean"),
        )


@dataclass(frozen=True)
class CloisterOut:
    """Results of the Cloister process in the data analysis pipeline."""

    z_edge: NDArray[np.double]
    z_ecorr: NDArray[np.double]

    @property
    def z_edge_faces(self) -> NDArray[np.int_]:
        """Zero-based triangles, reconstructed from persisted boundary vertices."""
        return boundary_faces(self.z_edge)

    @property
    def z_ecorr_faces(self) -> NDArray[np.int_]:
        """Zero-based triangles for the persisted correlation-constrained boundary."""
        return boundary_faces(self.z_ecorr)

    def __iter__(self) -> Iterator[NDArray[np.double]]:
        """Allow unpacking directly."""
        return iter((self.z_edge, self.z_ecorr))

    T = TypeVar("T", bound="CloisterOut")

    @classmethod
    def from_stage_runner_output(
        cls: type[T],
        stage_runner_output: dict[str, Any],
    ) -> T:
        """Initialize CloisterOut object from the output of InstanceSpace StageRunner.

        Parameters
        ----------
        cls : type[T]
            The class.
        stage_runner_output : dict[str, Any]
            The output of the StageRunner for an InstanceSpace.

        Returns
        -------
        CloisterOut
            The CloisterOut object.
        """
        return cls(
            z_edge=stage_runner_output["z_edge"],
            z_ecorr=stage_runner_output["z_ecorr"],
        )


@dataclass(frozen=True)
class PythiaOut:
    """Results of the Pythia process in the data analysis pipeline."""

    # Training produces arrays; legacy callers and saved models may use lists.
    mu: NDArray[np.double] | list[float]
    sigma: NDArray[np.double] | list[float]
    cp: Any  # Change it to proper type
    svm: Any  # Change it to proper type
    cvcmat: NDArray[np.double]
    y_sub: NDArray[np.bool_]
    y_hat: NDArray[np.bool_]
    pr0_sub: NDArray[np.double]
    pr0_hat: NDArray[np.double]
    box_consnt: list[float]
    k_scale: list[float]
    precision: list[float]
    recall: list[float]
    accuracy: list[float]
    selection0: NDArray[np.int_]
    selection1: Any  # Change it to proper type
    summary: pd.DataFrame

    T = TypeVar("T", bound="PythiaOut")

    @classmethod
    def from_stage_runner_output(
        cls: type[T],
        stage_runner_output: dict[str, Any],
    ) -> T:
        """Initialize a PythiaOut object from the output of InstanceSpace StageRunner.

        Parameters
        ----------
        cls : type[T]
            The class.
        stage_runner_output : dict[str, Any]
            The output of the StageRunner for an InstanceSpace.

        Returns
        -------
        PythiaOut
            The PythiaOut object.
        """
        return cls(
            mu=stage_runner_output["mu"],
            sigma=stage_runner_output["sigma"],
            cp=stage_runner_output["cp"],
            svm=stage_runner_output["svm"],
            cvcmat=stage_runner_output["cvcmat"],
            y_sub=stage_runner_output["y_sub"],
            y_hat=stage_runner_output["y_hat"],
            pr0_sub=stage_runner_output["pr0_sub"],
            pr0_hat=stage_runner_output["pr0_hat"],
            box_consnt=stage_runner_output["box_consnt"],
            k_scale=stage_runner_output["k_scale"],
            precision=stage_runner_output["precision"],
            recall=stage_runner_output["recall"],
            accuracy=stage_runner_output["accuracy"],
            selection0=stage_runner_output["selection0"],
            selection1=stage_runner_output["selection1"],
            summary=stage_runner_output["pythia_summary"],
        )


@dataclass(frozen=True)
class Footprint:
    """A class to represent a footprint with geometric and statistical properties.

    Attributes
    ----------
    polygon : Polygon | MultiPolygon | TetrahedralMesh | None
        The geometric shape of the footprint.
    area : float
        The area (2D) or volume (3D), retained under the legacy field name.
    elements : int
        The number of data points within the footprint.
    good_elements : int
        The number of "good" data points within the footprint.
    density : float
        The density of points within the footprint.
    purity : float
        The purity of "good" elements in relation to all elements in the footprint.
    dimension : int
        The geometry coordinate count. Defaults to two for legacy constructors.
    """

    polygon: Polygon | MultiPolygon | TetrahedralMesh | None
    area: float
    elements: int
    good_elements: int
    density: float
    purity: float
    dimension: int = 2

    def __setstate__(self, state: dict[str, object]) -> None:
        """Load pre-3D joblib footprints with their implicit 2D dimension."""
        for name, value in state.items():
            object.__setattr__(self, name, value)
        if "dimension" not in state:
            object.__setattr__(self, "dimension", 2)

    @property
    def measure(self) -> float:
        """Return area in 2D or volume in 3D through one stable alias."""
        return self.area

    @classmethod
    def from_polygon(
        cls: type["Footprint"],
        polygon: Polygon | MultiPolygon | TetrahedralMesh | None,
        z: NDArray[np.double],
        y_bin: NDArray[np.bool_],
        smoothen: bool = False,
        boundary_tolerance: float = 0.0,
    ) -> "Footprint":
        """Create a Footprint object based on the given polygon.

        Parameters
        ----------
        polygon : Polygon | MultiPolygon | TetrahedralMesh
            The geometry to create the footprint from.
        z : NDArray[np.double]
            The space of instances, represented as an array of data points (features).
        y_bin : NDArray[np.bool_]
            Binary array indicating the points corresponding to the footprint.
        smoothen : bool, optional
            Remove slivers narrower than ``LEGACY_FOOTPRINT_SLIVER_TOLERANCE``, as
            legacy TRACE does once the cluster outlines are joined. False by default.
        boundary_tolerance : float, optional
            Inclusive Euclidean boundary distance in projection units; default zero.

        Returns
        -------
        Footprint
            The created footprint, or an empty one if the polygon is empty.
        """
        if polygon is None or polygon.is_empty:
            return cls(None, 0, 0, 0, 0, 0)

        if smoothen:
            if isinstance(polygon, TetrahedralMesh):
                msg = "Three-dimensional TRACE meshes cannot be polygon-smoothed."
                raise ValueError(msg)
            polygon = remove_slivers(polygon, LEGACY_FOOTPRINT_SLIVER_TOLERANCE)

        if polygon.is_empty:
            return cls(None, 0, 0, 0, 0, 0)

        measure = (
            polygon.volume if isinstance(polygon, TetrahedralMesh) else polygon.area
        )
        inside = pointwise_covers(polygon, z, boundary_tolerance)
        elements = int(np.sum(inside))
        good_elements = int(np.sum(inside & y_bin))
        density = float(elements / measure) if measure != 0 else 0.0
        purity = float(good_elements / elements) if elements != 0 else 0.0

        return cls(
            polygon=polygon,
            area=float(measure),
            elements=elements,
            good_elements=good_elements,
            density=density,
            purity=purity,
            dimension=polygon.dimension if isinstance(polygon, TetrahedralMesh) else 2,
        )


@dataclass(frozen=True)
class TraceOut:
    """Results of the Trace process in the data analysis pipeline."""

    space: Footprint
    good: list[Footprint]
    best: list[Footprint]
    hard: Footprint
    summary: pd.DataFrame
    boundary_tolerance: float = 0.0

    T = TypeVar("T", bound="TraceOut")

    @classmethod
    def from_stage_runner_output(
        cls: type[T],
        stage_runner_output: dict[str, Any],
    ) -> T:
        """Initialize a TraceOut object from the output of an InstanceSpace StageRunner.

        Parameters
        ----------
        cls : type[T]
            The class.
        stage_runner_output : dict[str, Any]
            The output of the StageRunner for an InstanceSpace.

        Returns
        -------
        TraceOut
            The TraceOut object.
        """
        return cls(
            space=stage_runner_output["space"],
            good=stage_runner_output["good"],
            best=stage_runner_output["best"],
            hard=stage_runner_output["hard"],
            summary=stage_runner_output["trace_summary"],
            boundary_tolerance=stage_runner_output.get("trace_boundary_tolerance", 0.0),
        )


@dataclass(frozen=True)
class ExploreResult:
    """Results of applying trained model to test data.

    This class encapsulates all outputs from the explore() pipeline, which applies
    a trained instance space model to new test data.

    Attributes
    ----------
    dataset_id : str
        Identifier for this test dataset.
    timestamp : datetime
        When the explore operation was performed.
    x : NDArray[np.double]
        Processed features after PRELIM/SIFTED transformations.
        Shape: (n_instances, n_selected_features).
    z : NDArray[np.double]
        Projected coordinates from PILOT. Shape:
        (n_instances, n_projection_dimensions), where the projection has two
        or three coordinates. TRACE3 supports full 3D exploration.
    y_hat : NDArray[np.bool_] | None
        Binary algorithm predictions from PYTHIA SVMs.
        Shape: (n_instances, n_algorithms). None if PYTHIA not applied.
        `n_algorithms` includes a trailing column (always `False`) per
        test-set-only algorithm absent from training when ground truth is
        present - see `algo_labels`.
    pr0_hat : NDArray[np.double] | None
        Probability predictions from PYTHIA SVMs.
        Shape: (n_instances, n_algorithms). None if PYTHIA not applied.
        Same new-algorithm-column convention as `y_hat` (trailing `0.0`).
    selection0 : NDArray[np.int_] | None
        Recommended algorithm index for each instance.
        Shape: (n_instances,). None if PYTHIA not applied. Never points at a
        new-algorithm column (see `y_hat`) - those are given zero selection
        precision, so they can never be the recommended algorithm.
    in_good : NDArray[np.bool_] | None
        Whether each instance falls in "good" footprint for each algorithm.
        Shape: (n_instances, n_algorithms). None if TRACE not applied. Same
        new-algorithm-column convention as `y_hat` (trailing `False` - no
        trained footprint exists to test membership against).
    in_best : NDArray[np.bool_] | None
        Whether each instance falls in "best" footprint for each algorithm.
        Shape: (n_instances, n_algorithms). None if TRACE not applied. Same
        new-algorithm-column convention as `in_good`.
    inst_labels : pd.Series
        Instance labels/identifiers from the test metadata.
    y_actual : NDArray[np.bool_] | None
        Ground-truth binary good/bad label per algorithm, derived from
        `test_metadata`'s own `algo_*` performance columns using the
        *trained* `PerformanceOptions`. Shape: (n_instances, n_algorithms).
        `None` when the test set carries no algorithm performance columns at
        all (the feature-only case - existing callers see no change).
    y_best_actual : NDArray[np.double] | None
        Best observed ground-truth performance per instance. Shape:
        (n_instances,). `None` under the same condition as `y_actual`.
    p_actual : NDArray[np.int_] | None
        1-based index of the best-performing algorithm per instance, ties
        broken with MATLAB-compatible seeded random selection. Shape:
        (n_instances,). `None`
        under the same condition as `y_actual`.
    beta_actual : NDArray[np.bool_] | None
        Whether each instance clears the beta threshold's fraction of good
        algorithms. Shape: (n_instances,). `None` under the same condition
        as `y_actual`.
    accuracy_actual : NDArray[np.double] | None
        Per-algorithm accuracy of PYTHIA's trained classifiers against
        `y_actual`. Shape: (n_algorithms,). `NaN` for an algorithm absent
        from the test set's ground truth, or a test-set-only algorithm with
        no trained classifier to score (both "no CV model", matching
        MATLAB's convention). `None` under the same condition as `y_actual`.
    precision_actual : NDArray[np.double] | None
        Per-algorithm precision, same shape/NaN convention as
        `accuracy_actual`.
    recall_actual : NDArray[np.double] | None
        Per-algorithm recall, same shape/NaN convention as `accuracy_actual`.
    cvcmat_actual : NDArray[np.double] | None
        Per-algorithm confusion matrix `[tn, fp, fn, tp]` against
        `y_actual`. Shape: (n_algorithms, 4). `NaN` row under the same
        conditions as `accuracy_actual`. `None` under the same condition as
        `y_actual`.
    algo_labels : list[str] | None
        The full algorithm order (trained algorithms, then any test-set-only
        algorithm absent from training, in first-encountered order) that
        `y_hat`/`pr0_hat`/`in_good`/`in_best`/`accuracy_actual`/etc.'s
        per-algorithm columns index into (including new test-set algorithms) - needed
        to interpret those columns once new algorithms widen them beyond
        `Model.data.algo_labels`' own length. `None` under the same
        condition as `y_actual` (when there's no ground truth, column order
        is implicitly `Model.data.algo_labels` and never widened).
    trace_out : TraceOut | None
        Trained TRACE geometry rescored against this test set's ground truth.
        Geometry and area remain unchanged; evidence metrics are updated. It is
        `None` for feature-only explore data.
    """

    dataset_id: str
    timestamp: datetime
    x: NDArray[np.double]
    z: NDArray[np.double]
    y_hat: NDArray[np.bool_] | None
    pr0_hat: NDArray[np.double] | None
    selection0: NDArray[np.int_] | None
    in_good: NDArray[np.bool_] | None
    in_best: NDArray[np.bool_] | None
    inst_labels: pd.Series  # type: ignore[type-arg]
    y_actual: NDArray[np.bool_] | None = None
    y_best_actual: NDArray[np.double] | None = None
    p_actual: NDArray[np.int_] | None = None
    beta_actual: NDArray[np.bool_] | None = None
    accuracy_actual: NDArray[np.double] | None = None
    precision_actual: NDArray[np.double] | None = None
    recall_actual: NDArray[np.double] | None = None
    cvcmat_actual: NDArray[np.double] | None = None
    algo_labels: list[str] | None = None
    trace_out: TraceOut | None = None


@dataclass(frozen=True)
class FeatSel:
    """Holds indices for feature selection."""

    idx: NDArray[np.intc]

    T = TypeVar("T", bound="FeatSel")

    @classmethod
    def from_stage_runner_output(
        cls: type[T],
        stage_runner_output: dict[str, Any],
    ) -> T:
        """Initialize a FeatSel object from the output of an InstanceSpace StageRunner.

        Parameters
        ----------
        cls : type[T]
            The class.
        stage_runner_output : dict[str, Any]
            The output of the StageRunner for an InstanceSpace.

        Returns
        -------
        FeatSel
            The FeatSel object.
        """
        return cls(
            idx=stage_runner_output["selvars"],
        )
