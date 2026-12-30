"""Adaptive dual-contouring geometry and topology checks."""
import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from meshExtractor import (
    make_certified_curvature_dual_contouring,
    make_certified_dual_contouring,
    make_certified_hermite_dual_contouring,
)
from surfaces.implicit.lipschitz import lipschitzImplicit
from surfaces.meshes import TriMesh


def _mesh_checks(vertices, faces, closed=False):
    vertices, faces = np.asarray(vertices), np.asarray(faces)
    assert np.isfinite(vertices).all() and faces.dtype == np.int32
    assert vertices.ndim == faces.ndim == 2 and vertices.shape[1] == faces.shape[1] == 3
    if len(faces):
        assert faces.min() >= 0 and faces.max() < len(vertices)
        assert np.all(np.linalg.norm(np.cross(vertices[faces[:, 1]]-vertices[faces[:, 0]],
                                              vertices[faces[:, 2]]-vertices[faces[:, 0]]), axis=1) > 1e-10)
        if closed:
            edges = np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
            assert np.all(np.unique(edges, axis=0, return_counts=True)[1] == 2)
    return vertices, faces


@pytest.mark.parametrize("shape", ["sphere", "box"])
def test_public_closed_geometry_dynamic_parameters(shape):
    def field(params, point):
        q = point - params["center"]
        return jnp.linalg.norm(q) - params["radius"] if shape == "sphere" else jnp.max(jnp.abs(q) - params["radius"])
    surface = lipschitzImplicit(1., fn=field, level_set=0., dim=3)
    extract = make_certified_dual_contouring(surface, ((-1., -1.2, -1.4), (1.1, 1.3, 1.2)),
                                   tolerance=.27, max_depth=5)
    retained = []
    for radius in (.41, .57):
        params = {"center": jnp.array([.023, -.031, .017]), "radius": jnp.float32(radius)}
        mesh = extract(params).mesh
        assert isinstance(mesh, TriMesh)
        vertices, faces = mesh.vertices, mesh.elements
        assert isinstance(vertices, jax.Array)
        retained.extend((array, np.asarray(array).copy()) for array in (vertices, faces))
        vertices, faces = _mesh_checks(vertices, faces, closed=True)
        assert len(faces) > 50
        normals = np.cross(vertices[faces[:, 1]]-vertices[faces[:, 0]], vertices[faces[:, 2]]-vertices[faces[:, 0]])
        assert np.all(np.sum(normals * (vertices[faces].mean(1)-np.asarray(params["center"])), axis=1) > 0.)
        residual = np.asarray(jax.vmap(field, (None, 0))(params, jnp.array(vertices)))
        assert np.max(np.abs(residual)) < (.04 if shape == "sphere" else 2e-5)
        if shape == "box":
            corners = np.array(list(itertools.product((-radius, radius), repeat=3))) + np.asarray(params["center"])
            assert np.max(np.min(np.linalg.norm(corners[:, None]-vertices[None], axis=2), axis=1)) < 3e-5
    mesh = extract({"center": jnp.zeros(3), "radius": jnp.float32(5.)}).mesh
    assert mesh.vertices.shape == mesh.elements.shape == (0, 3)
    for array, expected in retained:
        np.testing.assert_array_equal(array, expected)


@pytest.mark.parametrize("axis,normal_kind", [
    (0, "analytic"), (1, "analytic"), (2, "analytic"),
    (1, "zero"), (1, "nonfinite"),
])
def test_plane_winding_with_the_surface_gradient(axis, normal_kind):
    def field(params, point):
        return params[0] * (point[axis] - params[1])
    def gradient(params, point):
        if normal_kind == "zero":
            return jnp.zeros(3)
        if normal_kind == "nonfinite":
            return jnp.full(3, jnp.nan)
        return params[0] * jnp.eye(3)[axis]
    class Plane(lipschitzImplicit):
        spatial_derivative = staticmethod(gradient)

    extract = make_certified_dual_contouring(Plane(1., fn=field, level_set=0., dim=3), ((-1., -2., -3.), (1., 2., 3.)),
                                   tolerance=2., max_depth=2)
    for sign in (-1., 1.):
        mesh = extract(jnp.array([sign, .071])).mesh
        vertices, faces = _mesh_checks(mesh.vertices, mesh.elements)
        assert len(faces)
        np.testing.assert_allclose(vertices[:, axis], .071, atol=2e-6)
        normals = np.cross(vertices[faces[:, 1]]-vertices[faces[:, 0]], vertices[faces[:, 2]]-vertices[faces[:, 0]])
        assert np.all(sign * normals[:, axis] > 0)


def test_grid_corner_ties_share_indices():
    surface = lipschitzImplicit(1., fn=lambda radius, p: jnp.linalg.norm(p) - radius,
                                level_set=0., dim=3)
    extract = make_certified_dual_contouring(surface, ((-1.,) * 3, (1.,) * 3),
                                   tolerance=.22, max_depth=5)
    mesh = extract(jnp.float32(.75)).mesh
    assert len(mesh.elements)
    _mesh_checks(mesh.vertices, mesh.elements, closed=True)


def test_two_contours_in_one_cell_require_subdivision():
    def corner_patches(params, p):
        return jnp.minimum(jnp.linalg.norm(p), jnp.linalg.norm(p - 1)) - .3
    surface = lipschitzImplicit(1., fn=corner_patches, level_set=0., dim=3)

    bounds = ((0.,) * 3, (1.,) * 3)
    coarse = make_certified_dual_contouring(surface, bounds, tolerance=2., max_depth=0)(None)
    assert len(coarse.mesh.elements) == 0
    np.testing.assert_array_equal(coarse.unresolved_boxes, [bounds])
    refined = make_certified_dual_contouring(surface, bounds, tolerance=2., max_depth=1)(None)
    vertices, faces = _mesh_checks(refined.mesh.vertices, refined.mesh.elements)
    assert len(faces)
    assert np.all(np.ptp(vertices[faces], axis=1) < .5)


def _bounded(degree, field, level=0., storage="endpoints"):
    pytest.importorskip("jnp_bounds")
    from surfaces.implicit.jnp_bounded import jnpboundedImplicit

    return jnpboundedImplicit(degree, fn=field, level_set=level, dim=3, interval_representation=storage)


BOUNDS = ((-1.,) * 3, (1.,) * 3)


@pytest.mark.parametrize("degree,factory,storage", [
    (2, make_certified_hermite_dual_contouring, "endpoints"),
    (3, make_certified_curvature_dual_contouring, "midpoint_radius"),
])
def test_verified_sphere(degree, factory, storage):
    surface = _bounded(degree, lambda r, p: jnp.sum(p**2) - r*r, level=.01, storage=storage)
    tolerance = .12
    extract = factory(surface, BOUNDS, tolerance=tolerance, max_depth=4)
    for r in (.6, .48):
        mesh, unresolved = extract(jnp.float32(r))
        assert not len(unresolved) and len(mesh.elements)
        vertices, faces = _mesh_checks(mesh.vertices, mesh.elements, closed=True)
        a, b, c = vertices[faces].transpose(1, 0, 2)
        assert np.all((np.cross(b - a, c - a) * a).sum(1) > 0)
        samples = np.vstack((vertices, (a + b + c) / 3, (a + b) / 2))
        assert np.max(np.abs(np.linalg.norm(samples, axis=1) - np.sqrt(r*r + .01))) < tolerance
    mesh, unresolved = extract(jnp.float32(3.))
    assert not len(mesh.elements) and not len(unresolved)


def test_verification_requires_fixed_derivatives_and_triangle_query():
    def plane(_, p):
        return p[2]
    with pytest.raises(NotImplementedError, match="make_local_jet"):
        make_certified_hermite_dual_contouring(lipschitzImplicit(1., fn=plane, level_set=0., dim=3),
                                               BOUNDS, tolerance=.1)
    class JetOnly(lipschitzImplicit):
        def make_local_jet(self, order):
            raise AssertionError("all required queries must be present before building the jet")

    with pytest.raises(NotImplementedError, match="check_triangle"):
        make_certified_hermite_dual_contouring(JetOnly(1., fn=plane, level_set=0., dim=3), BOUNDS, tolerance=.1)
    with pytest.raises(ValueError, match="order"):
        _bounded(3, plane).make_local_jet(3)
    with pytest.raises(ValueError, match="3D"):
        _bounded(2, plane).check_triangle(None, jnp.zeros((3, 2)), .1)
    with pytest.raises(NotImplementedError, match="degree 2"):
        make_certified_hermite_dual_contouring(_bounded(1, plane), BOUNDS, tolerance=.1)
    with pytest.raises(NotImplementedError, match="degree 3"):
        make_certified_curvature_dual_contouring(_bounded(2, plane), BOUNDS, tolerance=.1)


def test_unverified_faces_are_removed_even_at_depth_limit():
    # The edge samples agree with a plane, but the center rises above tolerance.
    def bent(bend, p):
        return p[2] - bend * (1 - p[0]**2)**2

    extract = make_certified_hermite_dual_contouring(_bounded(2, bent), BOUNDS, tolerance=.25, max_depth=0)
    mesh, unresolved = extract(jnp.float32(0.))
    assert len(mesh.elements) and not len(unresolved)
    mesh, unresolved = extract(jnp.float32(.6))
    assert not len(mesh.elements)
    np.testing.assert_array_equal(unresolved, [BOUNDS])


def test_reverse_coverage_rejects_a_hidden_sheet():
    # All normal offsets of the fitted plane have opposite signs. Two more
    # interior sheets at .55 and .75 are invisible to the corner signs.
    def field(_, p):
        return p[2] * (p[2] - .55) * (p[2] - .75)

    surface = _bounded(3, field)
    triangle = jnp.array([[-1., -1., 0.], [1., -1., 0.], [0., 1., 0.]])
    assert surface.check_triangle(None, triangle, .25)
    mesh, unresolved = make_certified_curvature_dual_contouring(surface, BOUNDS, tolerance=.25, max_depth=0)(None)
    assert not len(mesh.elements)
    np.testing.assert_array_equal(unresolved, [BOUNDS])


def test_curvature_selects_longer_flat_diagonal():
    def graph(sign, p):
        return p[2] - .12 * (p[0] + sign*p[1])**2 - .1

    extract = make_certified_curvature_dual_contouring(_bounded(3, graph), BOUNDS, tolerance=.18, max_depth=2)
    for sign in (1., -1.):
        mesh, unresolved = extract(jnp.float32(sign))
        assert not len(unresolved)
        v, f = np.asarray(mesh.vertices), np.asarray(mesh.elements)
        interior = f[(np.abs(v[f, :2]) < 1).all(axis=(1, 2))]
        assert len(interior) == 2
        ids, counts = np.unique(interior, return_counts=True)
        a, b = v[ids[counts == 2]]
        c, d = v[ids[counts == 1]]
        assert np.linalg.norm(a - b) > np.linalg.norm(c - d)
        assert abs((a - b) @ [1., sign, 0.]) < 1e-5
