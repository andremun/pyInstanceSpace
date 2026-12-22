"""Focused invariants for the local two-dimensional alpha-shape engine."""

import warnings

import numpy as np
import pytest
from shapely.geometry import MultiPoint, MultiPolygon, Polygon

from instancespace.data.model import pointwise_covers
from instancespace.utils.alpha_shape import (
    AlphaShape2D,
    AlphaShape3D,
    TetrahedralMesh,
    _one_region_radius,
    legacy_boundary,
    remove_slivers,
)

EXPECTED_COMPONENTS = 2
UNIT_TETRAHEDRON_RADIUS = np.sqrt(3.0) / 2.0
UNIT_TETRAHEDRON_VOLUME = 1.0 / 6.0


def test_default_radius_is_smallest_radius_covering_every_point() -> None:
    """The default all-points radius includes every input point."""
    points = np.array(
        [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
        dtype=np.double,
    )

    shape = AlphaShape2D.from_points(points)

    assert shape is not None
    assert shape.critical_radius == pytest.approx(np.sqrt(0.5))
    geometry = shape.geometry(shape.critical_radius)
    assert geometry is not None
    assert geometry.area == pytest.approx(1.0)
    assert pointwise_covers(geometry, points).all()


def test_default_radius_and_region_threshold_preserve_components() -> None:
    """Match R2026a's all-points radius without merging valid regions."""
    points = np.array(
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [5.0, 0.0],
            [6.0, 0.0],
            [5.0, 1.0],
        ],
        dtype=np.double,
    )
    shape = AlphaShape2D.from_points(points)

    assert shape is not None
    assert shape.critical_radius == pytest.approx(np.sqrt(0.5))
    geometry = shape.geometry(shape.critical_radius)
    assert isinstance(geometry, MultiPolygon)
    assert len(geometry.geoms) == EXPECTED_COMPONENTS
    assert geometry.area == pytest.approx(1.0)
    assert pointwise_covers(geometry, points).all()
    assert shape.geometry(shape.critical_radius, region_threshold=0.499999) is not None
    assert shape.geometry(shape.critical_radius, region_threshold=0.5) is None


def test_region_threshold_groups_triangles_that_touch_at_one_vertex() -> None:
    """MATLAB considers point-connected alpha simplices one threshold region."""
    points = np.array(
        [
            [0.0, 0.0],
            [-1.0, 0.0],
            [-1.0, 0.1],
            [1.0, 0.0],
            [1.0, -0.1],
        ],
        dtype=np.double,
    )
    shape = AlphaShape2D.from_points(points)

    assert shape is not None
    geometry = shape.geometry(0.6, region_threshold=0.075)

    assert isinstance(geometry, MultiPolygon)
    assert len(geometry.geoms) == EXPECTED_COMPONENTS
    assert geometry.area == pytest.approx(0.1)


def test_degenerate_point_cloud_has_no_alpha_shape() -> None:
    """Collinear points produce the canonical no-shape result."""
    collinear = np.array(
        [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [2.0, 0.0]],
        dtype=np.double,
    )

    assert AlphaShape2D.from_points(collinear) is None


# Reference values from MATLAB R2026b: criticalAlpha(alphaShape(P), 'one-region')
# and the area returned by [K, V] = boundary(P, 1).
# Forty uniform points whose one-region shape has a gap enclosed by parts that
# touch only at a vertex. MATLAB fills that gap; the raw alpha shape area is
# 0.4292161682.
PINCHED_POINTS = np.array(
    [
        [0.011024, 0.455611],
        [0.014427, 0.314397],
        [0.113251, 0.122617],
        [0.172808, 0.113317],
        [0.174486, 0.532658],
        [0.224786, 0.695724],
        [0.246906, 0.147804],
        [0.248591, 0.891946],
        [0.280458, 0.066237],
        [0.283055, 0.506934],
        [0.302727, 0.134885],
        [0.320105, 0.564161],
        [0.323063, 0.579653],
        [0.349589, 0.698769],
        [0.390626, 0.452411],
        [0.403408, 0.239376],
        [0.411829, 0.165995],
        [0.412498, 0.925971],
        [0.412797, 0.941271],
        [0.476362, 0.892839],
        [0.489747, 0.435163],
        [0.544283, 0.348708],
        [0.621998, 0.16566],
        [0.623708, 0.342393],
        [0.640334, 0.670008],
        [0.645786, 0.111741],
        [0.680415, 0.448426],
        [0.708543, 0.194115],
        [0.708652, 0.787174],
        [0.743658, 0.227247],
        [0.75157, 0.752944],
        [0.75376, 0.29981],
        [0.767876, 0.111277],
        [0.777286, 0.181251],
        [0.778826, 0.214368],
        [0.845344, 0.072598],
        [0.869904, 0.420661],
        [0.959855, 0.612225],
        [0.983846, 0.100074],
        [0.985971, 0.151074],
    ],
    dtype=np.double,
)
PINCHED_ONE_REGION_RADIUS = 0.169189911038843
PINCHED_BOUNDARY_AREA = 0.5254361141345
# Points on a 0.1 lattice. Many circumradii are equal in exact arithmetic but
# differ by a few units in the last place; MATLAB treats them as ties.
LATTICE_POINTS = 0.1 * np.array(
    [
        [1, 9],
        [1, 10],
        [2, 1],
        [2, 2],
        [2, 5],
        [2, 9],
        [3, 3],
        [3, 4],
        [3, 5],
        [3, 7],
        [3, 8],
        [5, 2],
        [5, 3],
        [5, 5],
        [5, 6],
        [6, 3],
        [6, 4],
        [6, 6],
        [6, 9],
        [7, 5],
        [7, 7],
        [8, 2],
        [8, 9],
        [9, 2],
        [9, 3],
        [9, 4],
        [9, 7],
        [9, 9],
        [10, 2],
    ],
    dtype=np.double,
)
LATTICE_BOUNDARY_AREA = 0.45


def test_one_region_radius_matches_matlab_critical_alpha() -> None:
    """The legacy alpha is MATLAB's one-region critical alpha, not a constant."""
    shape = AlphaShape2D.from_points(PINCHED_POINTS)

    assert shape is not None
    radius = _one_region_radius(
        shape.simplices,
        shape.circumradii,
        shape.critical_radius,
    )
    assert radius == pytest.approx(PINCHED_ONE_REGION_RADIUS, rel=1e-12)


@pytest.mark.parametrize(
    "circumradii",
    [
        pytest.param([1.0, 1.0], id="disconnected-regions"),
        pytest.param([1.0, np.inf], id="degenerate-triangle"),
    ],
)
def test_one_region_radius_is_none_without_a_covering_region(
    circumradii: list[float],
) -> None:
    """No radius qualifies if finite triangles never join into one region.

    A triangle with an infinite circumradius cannot be added at any radius, so
    the points that only it covers stay outside.
    """
    simplices = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int_)
    radii = np.array(circumradii, dtype=np.double)

    assert _one_region_radius(simplices, radii, float(np.max(radii))) is None


def test_legacy_boundary_fills_vertex_pinched_gaps_like_matlab() -> None:
    """Gaps enclosed through a shared vertex are filled, as by HoleThreshold."""
    geometry = legacy_boundary(PINCHED_POINTS)

    assert geometry.area == pytest.approx(PINCHED_BOUNDARY_AREA, rel=1e-12)
    parts = geometry.geoms if isinstance(geometry, MultiPolygon) else [geometry]
    assert all(not part.interiors for part in parts)


def test_legacy_boundary_treats_roundoff_radii_as_ties() -> None:
    """Lattice triangles with equal radii are all kept, matching MATLAB."""
    geometry = legacy_boundary(LATTICE_POINTS)

    assert geometry.area == pytest.approx(LATTICE_BOUNDARY_AREA, rel=1e-12)


def test_legacy_boundary_adapts_to_coordinate_scale() -> None:
    """Scaling the points scales the boundary; no fixed alpha is involved."""
    scale = 10.0

    small = legacy_boundary(PINCHED_POINTS)
    large = legacy_boundary(PINCHED_POINTS * scale)

    assert large.area == pytest.approx(small.area * scale**2, rel=1e-12)


def test_legacy_boundary_uses_hull_for_small_or_convex_sets() -> None:
    """Few points, or a one-region alpha near the largest, give the hull."""
    triangle = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.double)
    square = np.array(
        [[0.0, 0.0], [0.2, 0.0], [0.2, 0.2], [0.0, 0.2]],
        dtype=np.double,
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        triangle_shape = legacy_boundary(triangle)
        square_shape = legacy_boundary(square)

    assert triangle_shape.area == pytest.approx(0.5)
    assert square_shape.area == pytest.approx(MultiPoint(square).convex_hull.area)


def test_legacy_boundary_returns_empty_for_collinear_points() -> None:
    """Collinear points have no area, as MATLAB boundary returns no facets."""
    points = np.array(
        [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]],
        dtype=np.double,
    )

    assert legacy_boundary(points).is_empty


# Areas below are MATLAB R2026b rmslivers(polyshape(...), 5e-2).
SLIVER_TOLERANCE = 0.05


@pytest.mark.parametrize(
    ("bump", "expected_area"),
    [
        pytest.param([(1, 0.48), (2, 0.5), (1, 0.52)], 1.0, id="thin-spike"),
        pytest.param([(1, 0.48), (0.5, 0.5), (1, 0.52)], 1.0, id="thin-notch"),
        pytest.param([(1, 0.45), (2, 0.5), (1, 0.55)], 1.05, id="wide-spike"),
        pytest.param(
            [(1, 0.48), (2, 0.48), (2, 0.52), (1, 0.52)],
            1.0,
            id="thin-strip",
        ),
        pytest.param(
            [(1, 0.47), (2, 0.47), (2, 0.53), (1, 0.53)],
            1.06,
            id="wide-strip",
        ),
        # Every vertex is shallow, so the run goes although it bulges by 0.07.
        pytest.param([(1.04, 0.25), (1.07, 0.5), (1.04, 0.75)], 1.0, id="shallow-run"),
    ],
)
def test_remove_slivers_matches_matlab_on_a_square(
    bump: list[tuple[float, float]],
    expected_area: float,
) -> None:
    """Features narrower than the tolerance go; wider ones stay exactly."""
    square = Polygon([(0, 0), (1, 0), *bump, (1, 1), (0, 1)])

    cleaned = remove_slivers(square, SLIVER_TOLERANCE)

    assert cleaned.area == pytest.approx(expected_area, rel=1e-12)
    assert remove_slivers(Polygon(square.exterior.coords[::-1]), 0.05).equals(cleaned)


def test_remove_slivers_matches_matlab_on_a_cluster_outline() -> None:
    """The boundary and sliver steps together reproduce MATLAB's outline."""
    outline = legacy_boundary(PINCHED_POINTS)

    cleaned = remove_slivers(outline, SLIVER_TOLERANCE)

    assert cleaned.area == pytest.approx(0.498687248702, rel=1e-12)


def test_remove_slivers_drops_thin_parts_and_keeps_the_rest() -> None:
    """A thin part disappears, a thin hole closes and a wide hole stays."""
    hole = [(0.4, 0.4), (0.4, 0.6), (0.6, 0.6), (0.6, 0.4)]
    thin_hole = [(0.1, 0.1), (0.1, 0.9), (0.12, 0.9), (0.12, 0.1)]
    body = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)], [hole, thin_hole])
    thin = Polygon([(2, 0), (3, 0), (3, 0.04), (2, 0.04)])

    cleaned = remove_slivers(MultiPolygon([body, thin]), SLIVER_TOLERANCE)

    assert cleaned.area == pytest.approx(0.96)
    assert remove_slivers(thin, SLIVER_TOLERANCE).is_empty
    assert remove_slivers(thin, 0.0) is thin


def _unit_tetrahedron() -> np.ndarray:  # type: ignore[type-arg]
    return np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.double,
    )


def test_3d_unit_tetrahedron_measure_boundary_and_membership() -> None:
    """Match R2026a's audited unit-tetrahedron alpha-shape contract."""
    points = _unit_tetrahedron()

    shape = AlphaShape3D.from_points(points)

    assert shape is not None
    assert shape.critical_radius == pytest.approx(UNIT_TETRAHEDRON_RADIUS)
    np.testing.assert_allclose(shape.spectrum, [UNIT_TETRAHEDRON_RADIUS])
    mesh = shape.geometry(shape.critical_radius)
    assert isinstance(mesh, TetrahedralMesh)
    assert mesh.volume == pytest.approx(UNIT_TETRAHEDRON_VOLUME)
    assert mesh.surface_area == pytest.approx(1.5 + np.sqrt(3.0) / 2.0)
    assert mesh.region_count == 1
    assert mesh.tetrahedra.shape == (1, 4)
    assert mesh.boundary_faces.shape == (4, 3)

    probes = np.array(
        [
            [0.1, 0.1, 0.1],
            [0.5, 0.0, 0.0],
            [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
            [0.0, 0.0, 0.0],
            [0.34, 0.34, 0.34],
        ],
        dtype=np.double,
    )
    np.testing.assert_array_equal(
        mesh.covers(probes),
        [True, True, True, True, False],
    )

    centroid = np.mean(points, axis=0)
    for face in mesh.boundary_faces:
        first, second, third = mesh.vertices[face]
        outward = np.cross(second - first, third - first)
        assert np.dot(outward, centroid - first) < 0


def test_3d_membership_exactly_resolves_adjacent_floats_at_a_face() -> None:
    """A face is inclusive while its nearest inside/outside floats stay distinct."""
    shape = AlphaShape3D.from_points(_unit_tetrahedron())
    assert shape is not None
    mesh = shape.geometry(shape.critical_radius)
    assert mesh is not None
    coordinate = 0.25
    probes = np.array(
        [
            [0.5, coordinate, np.nextafter(coordinate, -np.inf)],
            [0.5, coordinate, coordinate],
            [0.5, coordinate, np.nextafter(coordinate, np.inf)],
        ],
        dtype=np.double,
    )

    np.testing.assert_array_equal(
        mesh.covers(probes),
        [True, True, False],
    )


def test_3d_membership_is_robust_for_an_ill_conditioned_tetrahedron() -> None:
    """Adaptive exact fallback resolves a one-ULP move across a thin face."""
    height = np.ldexp(1.0, -42)
    vertices = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, height],
        ],
        dtype=np.double,
    )
    mesh = TetrahedralMesh(
        vertices=vertices,
        tetrahedra=np.array([[0, 1, 2, 3]], dtype=np.int_),
        boundary_faces=np.array(
            [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
            dtype=np.int_,
        ),
        alpha=1.0,
        region_threshold=0.0,
        region_count=1,
        volume=height / 6.0,
        surface_area=1.0,
    )
    face_height = height / 2.0
    probes = np.array(
        [
            [0.25, 0.25, np.nextafter(face_height, -np.inf)],
            [0.25, 0.25, face_height],
            [0.25, 0.25, np.nextafter(face_height, np.inf)],
        ],
        dtype=np.double,
    )

    np.testing.assert_array_equal(mesh.covers(probes), [True, True, False])


def test_3d_mesh_accepts_an_exactly_nonzero_subnormal_height() -> None:
    """Exact validation does not discard a valid tetrahedron that float det loses."""
    height = np.nextafter(0.0, 1.0)
    vertices = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, height],
        ],
        dtype=np.double,
    )

    mesh = TetrahedralMesh(
        vertices=vertices,
        tetrahedra=np.array([[0, 1, 2, 3]], dtype=np.int_),
        boundary_faces=np.empty((0, 3), dtype=np.int_),
        alpha=1.0,
        region_threshold=0.0,
        region_count=1,
        volume=0.0,
        surface_area=1.0,
    )

    assert not mesh.is_empty


def test_3d_mesh_rejects_an_exactly_planar_tetrahedron() -> None:
    """A pseudoinverse must not turn a zero-volume simplex into solid geometry."""
    vertices = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
        ],
        dtype=np.double,
    )

    with pytest.raises(ValueError, match="nonzero exact signed volume"):
        TetrahedralMesh(
            vertices=vertices,
            tetrahedra=np.array([[0, 1, 2, 3]], dtype=np.int_),
            boundary_faces=np.empty((0, 3), dtype=np.int_),
            alpha=1.0,
            region_threshold=0.0,
            region_count=1,
            volume=0.0,
            surface_area=1.0,
        )


@pytest.mark.parametrize("nonfinite", [np.nan, np.inf, -np.inf])
def test_3d_mesh_rejects_nonfinite_vertices(nonfinite: float) -> None:
    """Invalid mesh state is rejected before exact predicates can raise."""
    vertices = _unit_tetrahedron()
    vertices[3, 2] = nonfinite

    with pytest.raises(ValueError, match="only finite values"):
        TetrahedralMesh(
            vertices=vertices,
            tetrahedra=np.array([[0, 1, 2, 3]], dtype=np.int_),
            boundary_faces=np.empty((0, 3), dtype=np.int_),
            alpha=1.0,
            region_threshold=0.0,
            region_count=1,
            volume=0.0,
            surface_area=1.0,
        )


def test_3d_membership_rejects_invalid_ambiguity_tolerances() -> None:
    """The public fallback-band control accepts only finite nonnegative widths."""
    shape = AlphaShape3D.from_points(_unit_tetrahedron())
    assert shape is not None
    mesh = shape.geometry(shape.critical_radius)
    assert mesh is not None

    with pytest.raises(ValueError, match="finite and nonnegative"):
        mesh.covers(np.zeros((1, 3), dtype=np.double), tolerance=-1.0)
    with pytest.raises(ValueError, match="finite and nonnegative"):
        mesh.covers(np.zeros((1, 3), dtype=np.double), tolerance=np.nan)


def test_3d_membership_treats_nonfinite_queries_as_outside() -> None:
    """Nonfinite probes retain the prior false-membership contract."""
    shape = AlphaShape3D.from_points(_unit_tetrahedron())
    assert shape is not None
    mesh = shape.geometry(shape.critical_radius)
    assert mesh is not None
    probes = np.array(
        [[np.nan, 0.0, 0.0], [0.0, np.inf, 0.0], [0.1, 0.1, 0.1]],
        dtype=np.double,
    )

    np.testing.assert_array_equal(mesh.covers(probes), [False, False, True])


def test_3d_cube_has_six_tetrahedra_and_twelve_boundary_faces() -> None:
    """SciPy's retained cube topology matches the audited MATLAB topology."""
    points = np.array(
        [[x, y, z] for x in (0.0, 1.0) for y in (0.0, 1.0) for z in (0.0, 1.0)],
        dtype=np.double,
    )

    shape = AlphaShape3D.from_points(points)

    assert shape is not None
    mesh = shape.geometry(shape.critical_radius)
    assert mesh is not None
    assert mesh.tetrahedra.shape == (6, 4)
    assert mesh.boundary_faces.shape == (12, 3)
    assert mesh.volume == pytest.approx(1.0)
    assert mesh.surface_area == pytest.approx(6.0)
    assert mesh.covers(points).all()


def test_3d_region_threshold_is_strict_and_preserves_two_regions() -> None:
    """Equal disconnected tetrahedra survive only below their exact volume."""
    first = _unit_tetrahedron()
    second = first + np.array([5.0, 0.0, 0.0], dtype=np.double)
    points = np.vstack((first, second))
    shape = AlphaShape3D.from_points(points)

    assert shape is not None
    retained = shape.geometry(
        UNIT_TETRAHEDRON_RADIUS,
        region_threshold=UNIT_TETRAHEDRON_VOLUME - 1e-12,
    )
    rejected = shape.geometry(
        UNIT_TETRAHEDRON_RADIUS,
        region_threshold=UNIT_TETRAHEDRON_VOLUME,
    )

    assert retained is not None
    assert retained.region_count == EXPECTED_COMPONENTS
    assert retained.volume == pytest.approx(2.0 * UNIT_TETRAHEDRON_VOLUME)
    assert rejected is None


def test_3d_regions_share_connectivity_at_one_vertex() -> None:
    """MATLAB groups tetrahedra that share only a vertex before filtering."""
    first = _unit_tetrahedron()
    second = np.array(
        [[0.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]],
        dtype=np.double,
    )
    points = np.unique(np.vstack((first, second)), axis=0)
    origin = int(np.flatnonzero(np.all(points == 0.0, axis=1))[0])
    positive = np.flatnonzero(np.any(points > 0.0, axis=1))
    negative = np.flatnonzero(np.any(points < 0.0, axis=1))
    simplices = np.array(
        [[origin, *positive.tolist()], [origin, *negative.tolist()]],
        dtype=np.int_,
    )
    shape = AlphaShape3D(
        points=points,
        simplices=simplices,
        circumradii=np.full(2, UNIT_TETRAHEDRON_RADIUS, dtype=np.double),
        simplex_volumes=np.full(2, UNIT_TETRAHEDRON_VOLUME, dtype=np.double),
        spectrum=np.array([UNIT_TETRAHEDRON_RADIUS], dtype=np.double),
        critical_radius=UNIT_TETRAHEDRON_RADIUS,
    )

    mesh = shape.geometry(UNIT_TETRAHEDRON_RADIUS, region_threshold=0.2)

    assert mesh is not None
    assert mesh.region_count == 1
    assert mesh.volume == pytest.approx(2.0 * UNIT_TETRAHEDRON_VOLUME)


def test_3d_radius_is_inclusive_and_retained_mesh_is_immutable() -> None:
    """Radius equality retains tetrahedra and callers cannot mutate mesh arrays."""
    shape = AlphaShape3D.from_points(_unit_tetrahedron())
    assert shape is not None

    inclusive = shape.geometry(shape.critical_radius)
    exclusive = shape.geometry(shape.critical_radius, inclusive=False)

    assert inclusive is not None
    assert exclusive is None
    assert not inclusive.vertices.flags.writeable
    assert not inclusive.tetrahedra.flags.writeable
    assert not inclusive.boundary_faces.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        inclusive.vertices[0, 0] = 1.0


def test_degenerate_3d_point_cloud_has_no_alpha_shape() -> None:
    """Coplanar support produces TRACE3's canonical no-shape result."""
    coplanar = np.array(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 0.0]],
        dtype=np.double,
    )

    assert AlphaShape3D.from_points(coplanar) is None
