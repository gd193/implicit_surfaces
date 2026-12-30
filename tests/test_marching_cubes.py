"""Geometry and certificate contracts through the public adaptive extractor."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from surfaces.meshes import TriMesh
from meshExtractor import (make_certified_affine_marching_cubes, make_certified_dual_contouring,
                           make_certified_marching_cubes, make_hierarchical_marching_cubes,
                           make_marching_cubes)
from surfaces.implicit.lipschitz import lipschitzImplicit

BOUNDS = ((-1., -1., -1.), (1., 1., 1.))


class BoxSigns:
    """Answer the grouped query with the box query of the test surface."""
    def classify_subcubes(self, params, parent_lo, parent_hi, lo, hi):
        return jax.vmap(lambda a, b: self.classify_box(params, a, b))(lo, hi)


def mesh_edges(faces):
    edges = faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    return np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)


@pytest.mark.parametrize("factory", [make_certified_marching_cubes, make_certified_dual_contouring])
def test_certified_root_skips_point_evaluation(factory):
    class Empty(BoxSigns):
        def classify_box(self, params, lower, upper):
            return -1

        def signed_value(self, params, point):
            raise AssertionError("certified box reached point sampler")

    mesh, unresolved = factory(Empty(), BOUNDS, tolerance=.01)(None)
    assert mesh.vertices.shape == mesh.elements.shape == (0, 3)
    assert unresolved.shape == (0, 2, 3)


@pytest.mark.parametrize("factory", [make_certified_marching_cubes, make_certified_dual_contouring])
def test_hidden_component_is_reported_at_the_depth_limit(factory):
    surface = lipschitzImplicit(1., fn=lambda radius, p: jnp.linalg.norm(p) - radius, level_set=0., dim=3)
    mesh, unresolved = factory(surface, BOUNDS, tolerance=4., max_depth=0)(jnp.float32(.1))
    assert not len(mesh.elements)
    np.testing.assert_array_equal(unresolved, [BOUNDS])


def test_methods_require_only_their_own_surface_queries():
    class PointOnly:
        def signed_value(self, radius, p):
            return jnp.linalg.norm(p - jnp.array([.03, -.02, .01])) - radius

    extract = make_marching_cubes(PointOnly(), BOUNDS, resolution=11)
    mesh = extract(jnp.float32(.6))
    assert isinstance(mesh, TriMesh)
    vertices, faces = np.asarray(mesh.vertices), np.asarray(mesh.elements)
    assert np.all(mesh_edges(faces)[1] == 2)
    a, b, c = vertices[faces].transpose(1, 0, 2)
    assert np.all(np.sum(np.cross(b - a, c - a) * a, axis=1) > 0)
    assert np.max(np.abs(np.linalg.norm(vertices - [.03, -.02, .01], axis=1) - .6)) < .02
    assert not len(extract(jnp.float32(5.)).elements)
    with pytest.raises(NotImplementedError, match="PointOnly does not implement classify_box"):
        make_hierarchical_marching_cubes(PointOnly(), BOUNDS, depth=4)
    for factory in (make_certified_marching_cubes, make_certified_dual_contouring):
        with pytest.raises(NotImplementedError, match="PointOnly does not implement classify_box"):
            factory(PointOnly(), BOUNDS, tolerance=.1)
    lipschitz = lipschitzImplicit(1., fn=lambda radius, p: jnp.linalg.norm(p) - radius, level_set=0., dim=3)
    with pytest.raises(NotImplementedError, match="lipschitzImplicit does not implement classify_affine_subcubes"):
        make_certified_affine_marching_cubes(lipschitz, BOUNDS, tolerance=.1)


@pytest.mark.parametrize("dense_levels", [0, 2, 4])
def test_hierarchical_mesh_equals_the_uniform_mesh(dense_levels):
    boxes = []

    class Counted(BentGraph):
        def classify_box(self, params, lo, hi):
            jax.debug.callback(lambda size: boxes.append(float(size)), jnp.max(hi - lo))
            return super().classify_box(params, lo, hi)

    # An off-center box with unequal sides and a surface through its boundary.
    bounds = ((-1., -.7, -.9), (1., .8, 1.1))
    uniform = make_marching_cubes(BentGraph(), bounds, resolution=16)(None)
    mesh = make_hierarchical_marching_cubes(Counted(), bounds, depth=4, dense_levels=dense_levels)(None)
    assert len(mesh.elements)
    np.testing.assert_array_equal(mesh.vertices, uniform.vertices)
    np.testing.assert_array_equal(mesh.elements, uniform.elements)
    jax.effects_barrier()
    assert min(boxes) == pytest.approx(2. / 2**(4 - dense_levels))

    sphere = lipschitzImplicit(1., fn=lambda radius, p: jnp.linalg.norm(p) - radius, level_set=0., dim=3)
    empty = make_hierarchical_marching_cubes(sphere, BOUNDS, depth=4, dense_levels=dense_levels)(jnp.float32(5.))
    assert empty.vertices.shape == empty.elements.shape == (0, 3)


def test_level_set_and_dynamic_parameters_closed_sphere():
    surface = lipschitzImplicit(1., fn=lambda radius, p: jnp.linalg.norm(p) - radius,
                                level_set=.1, dim=3)
    extract = make_certified_marching_cubes(surface, BOUNDS, tolerance=.25, max_depth=4)
    for radius in (.42, .61):
        mesh = extract(jnp.float32(radius)).mesh
        assert isinstance(mesh, TriMesh)
        vertices, faces = np.asarray(mesh.vertices), np.asarray(mesh.elements)
        assert len(faces) > 0
        assert np.max(np.abs(np.linalg.norm(vertices, axis=1) - radius - .1)) < .025
        _, counts = mesh_edges(faces)
        assert np.all(counts == 2)
        a, b, c = vertices[faces].transpose(1, 0, 2)
        assert np.all(np.sum(np.cross(b - a, c - a) * a, axis=1) > 0)


class BentGraph:
    """Exact monotone range. The left half is planar and the right half curves."""
    def height(self, x):
        return .16 + .58 * jnp.maximum(x, 0) ** 2

    def signed_value(self, params, p):
        return p[2] - self.height(p[0])

    def classify_box(self, params, lo, hi):
        return self.signs(lo, hi)

    def classify_subcubes(self, params, parent_lo, parent_hi, lo, hi):
        return self.signs(lo, hi)

    def signs(self, lo, hi):
        return jnp.where(lo[..., 2] > self.height(hi[..., 0]), 1,
                         jnp.where(hi[..., 2] < self.height(lo[..., 0]), -1, 0))


@pytest.mark.parametrize("factory", [make_certified_marching_cubes, make_certified_dual_contouring])
def test_mixed_depth_stitches_shared_edges(factory):
    surface = BentGraph()
    mesh, unresolved = factory(surface, BOUNDS, tolerance=.14, max_depth=5)(None)
    vertices, faces = map(np.asarray, (mesh.vertices, mesh.elements))
    assert not len(unresolved)
    edges, counts = mesh_edges(faces)
    assert max(counts) == 2
    boundary = vertices[edges[counts == 1], :2]
    assert np.all(np.any((boundary[:, 0] == boundary[:, 1]) &
                         (np.abs(boundary[:, 0]) == 1), axis=1))
    lengths = np.linalg.norm(vertices[edges[:, 0]] - vertices[edges[:, 1]], axis=1)
    assert lengths.max() >= (1 if factory is make_certified_marching_cubes else .5) and lengths.min() < .1
    # The triangles cover the whole graph once in projection, including the seam.
    a, b, c = vertices[faces].transpose(1, 0, 2)
    areas = np.cross(b - a, c - a)[:, 2] * .5
    assert np.all(areas > 0)
    np.testing.assert_allclose(areas.sum(), 4., atol=1e-5)
    assert np.max(np.abs(vertices[:, 2] - surface.height(vertices[:, 0]))) < .14


@pytest.mark.parametrize("factory", [make_certified_marching_cubes, make_certified_dual_contouring])
def test_autobound_plane_accepted_at_root(factory):
    pytest.importorskip("jnp_bounds")
    from surfaces.implicit.jnp_bounded import jnpboundedImplicit
    surface = jnpboundedImplicit(autobounds_max_degree=2,
                                 fn=lambda p, x: x[2] + p, level_set=.25, dim=3,
                                 interval_representation="endpoints")
    mesh, unresolved = factory(surface, BOUNDS, tolerance=.01, max_depth=0)(jnp.float32(.125))
    if factory is make_certified_marching_cubes:
        assert mesh.elements.shape == (2, 3) and mesh.vertices.shape == (4, 3)
    triangles = np.asarray(mesh.vertices)[np.asarray(mesh.elements)]
    a, b, c = triangles.transpose(1, 0, 2)
    area = np.cross(b - a, c - a)[:, 2] * .5
    assert np.all(area > 0)
    np.testing.assert_allclose(area.sum(), 4.)
    assert not len(unresolved)
    np.testing.assert_allclose(np.asarray(mesh.vertices)[:, 2], .125)


@pytest.mark.parametrize("degree", [1, 2, 3])
@pytest.mark.parametrize("storage", ["endpoints", "midpoint_radius"])
def test_oblique_cuts_cover_the_plane_at_root(storage, degree):
    pytest.importorskip("jnp_bounds")
    from surfaces.implicit.jnp_bounded import jnpboundedImplicit

    def field(offset, x):
        return x[0] + x[1] + x[2] + offset

    surface = jnpboundedImplicit(degree, fn=field, level_set=.25, dim=3, interval_representation=storage)
    extract = make_certified_affine_marching_cubes(surface, BOUNDS, tolerance=.001, max_depth=0)
    # x+y+z = h cuts a hexagon for |h| < 1 and a triangle for 1 < |h| < 3.
    for h, projected_area in ((.125, 3 - .125**2), (-1.5, 1.5**2 / 2)):
        mesh, unresolved = extract(jnp.float32(.25 - h))
        assert not len(unresolved)
        vertices, faces = map(np.asarray, (mesh.vertices, mesh.elements))
        np.testing.assert_allclose(vertices.sum(axis=1), h, atol=1e-6)
        a, b, c = vertices[faces].transpose(1, 0, 2)
        areas = .5 * np.cross(b - a, c - a)
        assert np.all(areas > 0)
        np.testing.assert_allclose(areas.sum(axis=0), projected_area, atol=1e-6)


def tilted_graph(bend, x):
    return x[2] - .25 * x[0] - .125 * x[1] - bend * (1 - x[0]**2)


@pytest.mark.parametrize("degree", [1, 2, 3])
def test_oblique_cuts_reject_a_bend_between_identical_crossings(degree):
    pytest.importorskip("jnp_bounds")
    from surfaces.implicit.jnp_bounded import jnpboundedImplicit

    surface = jnpboundedImplicit(degree, fn=tilted_graph, level_set=0., dim=3, interval_representation="endpoints")
    extract = make_certified_affine_marching_cubes(surface, BOUNDS, tolerance=.1, max_depth=0)
    # The four crossing points are exact for both fields. The planar mesh
    # misses the second surface by more than the tolerance at its center.
    mesh, unresolved = extract(jnp.float32(.03125))
    assert mesh.elements.shape == (2, 3) and not len(unresolved)
    mesh, unresolved = extract(jnp.float32(.375))
    assert not len(mesh.elements) and not len(mesh.vertices)
    np.testing.assert_array_equal(unresolved, [BOUNDS])


def test_oblique_cuts_refine_and_stitch():
    pytest.importorskip("jnp_bounds")
    from surfaces.implicit.jnp_bounded import jnpboundedImplicit

    bend, level, tolerance = .223, .023, .2
    surface = jnpboundedImplicit(1, fn=tilted_graph, level_set=level, dim=3, interval_representation="endpoints")
    extract = make_certified_affine_marching_cubes(surface, BOUNDS, tolerance=tolerance, max_depth=2)
    mesh, unresolved = extract(jnp.float32(bend))
    assert not len(unresolved)
    vertices, faces = map(np.asarray, (mesh.vertices, mesh.elements))
    edges, counts = mesh_edges(faces)
    assert counts.max() == 2
    boundary = vertices[edges[counts == 1], :2]
    assert np.all(np.any((boundary[:, 0] == boundary[:, 1]) &
                         (np.abs(boundary[:, 0]) == 1), axis=1))
    triangles = vertices[faces]
    a, b, c = triangles.transpose(1, 0, 2)
    areas = np.cross(b - a, c - a)[:, 2] * .5
    assert np.all(areas > 0)
    np.testing.assert_allclose(areas.sum(), 4., atol=1e-5)
    # A depth-two cell spans .5. Some faces must come from coarser leaves.
    spans = np.ptp(triangles[:, :, 0], axis=1)
    assert spans.max() > .5 and spans.min() < .5
    # On a triangle the quadratic interpolation error is bend times the
    # barycentric variance of x, bounded by one quarter of its squared span.
    residuals = tilted_graph(bend, vertices.T) - level
    error = np.max(np.abs(residuals[faces]), axis=1) + bend * spans**2 / 4
    assert np.all(error < tolerance)


@pytest.mark.parametrize("factory", [make_certified_marching_cubes, make_certified_dual_contouring])
def test_tangent_corner_refines_to_depth_limit(factory):
    class Tangency(BoxSigns):
        def signed_value(self, params, p):
            return p.sum() - 3.

        def classify_box(self, params, lower, upper):
            return jnp.where(upper.sum() < 3., -1, 0)

    bounds = ((-1., -.5, 0.), (1., 1., 1.))
    mesh, unresolved = factory(Tangency(), bounds, tolerance=4., max_depth=3)(None)
    assert not len(mesh.elements) and not len(mesh.vertices)
    np.testing.assert_array_equal(unresolved, [[[.75, .8125, .875], [1., 1., 1.]]])


@pytest.mark.parametrize("factory", [
    make_certified_marching_cubes, make_certified_affine_marching_cubes, make_certified_dual_contouring,
])
def test_exclusion_at_limit_keeps_hidden_components(factory):
    pytest.importorskip("jnp_bounds")
    from surfaces.implicit.jnp_bounded import jnpboundedImplicit

    surface = jnpboundedImplicit(1, fn=lambda offset, p: jnp.sum(p**2) + offset,
                                 level_set=0., dim=3, interval_representation="endpoints")
    extract = factory(surface, BOUNDS, tolerance=.1, max_depth=0)
    # Both fields have positive corners and inconclusive root enclosures.
    for offset in (.5, -.5):
        value = jnp.float32(offset)
        assert surface.classify_box(value, *map(jnp.asarray, BOUNDS)) == 0
        mesh, unresolved = extract(value)
        assert not len(mesh.elements)
        if offset > 0:
            assert not len(unresolved)
        else:
            np.testing.assert_array_equal(unresolved, [BOUNDS])


@pytest.mark.parametrize("factory", [make_certified_marching_cubes, make_certified_dual_contouring])
def test_depth_limit_preserves_known_crossings_without_exclusion(factory):
    class ObliquePlane:
        def signed_value(self, params, p):
            return p[0] + p[1]

        def classify_box(self, params, lower, upper):
            return 0

        def classify_subcubes(self, *args):
            raise AssertionError("a known crossing cannot be excluded")

    mesh, unresolved = factory(ObliquePlane(), BOUNDS, tolerance=.1, max_depth=0)(None)
    assert not len(mesh.elements)
    np.testing.assert_array_equal(unresolved, [BOUNDS])
