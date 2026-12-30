"""Regression tests for implicit surface, ray sampler, and material fixes."""

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from rayMarcher.camera import Camera
from rayMarcher.materials import Material, scatter
from rayMarcher.sampler import generate_antialiased_ray
from sphereWalker import WoSIntegrator
from sphereWalker.types import WalkerTermination as WT
from surfaces.implicit.affine import affineImplicit
from surfaces.implicit.affine_arithmetic import convex_rule, register_activation
from surfaces.implicit.harmonic import poissonSurface
from surfaces.implicit.lipschitz import lipschitzImplicit
from surfaces.implicit.primitives import sphere_sdf
from surfaces.queries import EmptySphereQuery, RayQuery
from surfaces.step_policy import grow_shrink
from utils.sampling_primitives import (
    sample_uniform_ray_bbox_2d,
    sample_uniform_ray_bbox_3d,
)


def test_classify_box_with_nonzero_level_set():
    # f(x) = ||x|| - 1.0, level_set = 0.5 -> surface is at ||x|| = 1.5.
    surface = lipschitzImplicit(lipschitz_bound=1.0, fn=sphere_sdf, level_set=0.5, dim=3)
    params = {"center": jnp.zeros(3, jnp.float32), "radius": jnp.float32(1.0)}

    # ||x|| = 1.1: f = 0.1, f - 0.5 = -0.4 (inside). Half-diag ~0.087 < 0.4 -> -1.
    lo_in = jnp.array([1.05, -0.05, -0.05], jnp.float32)
    hi_in = jnp.array([1.15, 0.05, 0.05], jnp.float32)
    assert int(surface.classify_box(params, lo_in, hi_in)) == -1

    # ||x|| = 2.0: f = 1.0, f - 0.5 = +0.5 (outside). Half-diag ~0.087 < 0.5 -> +1.
    # (Previously subtracted level_set twice -> f - 1.0 = 0.0 -> sign 0!)
    lo_out = jnp.array([1.95, -0.05, -0.05], jnp.float32)
    hi_out = jnp.array([2.05, 0.05, 0.05], jnp.float32)
    assert int(surface.classify_box(params, lo_out, hi_out)) == 1


def test_poisson_surface_harnack_bound_finite_and_zero_on_level_set():
    # Single monopole at origin: f(x) = 1 / ||x||, level_set = 1.0 -> unit sphere.
    surface = poissonSurface(scale=1.0, offset=0.0, level_set=1.0, dim=3)
    params = {"p": jnp.zeros((1, 3), jnp.float32)}

    # Outside level set (f < level_set): ||x|| = 2 -> f = 0.5; must be finite & > 0.
    fn_out, r_out, _ = surface.empty_sphere(params, jnp.array([2.0, 0.0, 0.0], jnp.float32), jnp.float32(10.0))
    assert np.isfinite(fn_out) and float(fn_out) < 0.0
    assert np.isfinite(r_out) and 0.0 < float(r_out) <= 1.0

    # Inside level set (f > level_set): ||x|| = 0.5 -> f = 2.0; bounded by R_sing = 0.5.
    fn_in, r_in, _ = surface.empty_sphere(params, jnp.array([0.5, 0.0, 0.0], jnp.float32), jnp.float32(10.0))
    assert np.isfinite(fn_in) and float(fn_in) > 0.0
    assert np.isfinite(r_in) and 0.0 < float(r_in) <= 0.5

    # On level set (f == level_set): ||x|| = 1 -> radius must be ~0.
    fn_on, r_on, _ = surface.empty_sphere(params, jnp.array([1.0, 0.0, 0.0], jnp.float32), jnp.float32(10.0))
    assert abs(float(fn_on)) < 1e-6
    assert abs(float(r_on)) < 1e-6



def test_poisson_surface_negative_offset_stays_inside_gap():
    # f(x) = 1/||x|| - 100, level_set = 1 -> surface at ||x|| = 1/101.
    surface = poissonSurface(scale=1.0, offset=-100.0, level_set=1.0)
    params = {"p": jnp.zeros((1, 3), jnp.float32)}
    fn_val, r, clear = surface.empty_sphere(params, jnp.array([0.01, 0.0, 0.0], jnp.float32), jnp.float32(10.0))
    gap = 0.01 - 1.0 / 101.0
    assert float(fn_val) < 0.0
    assert 0.0 < float(r) < gap
    assert not bool(clear)


def test_poisson_surface_unreachable_level_set_returns_full_ball():
    # level_set below the ball's lower bound: the whole Harnack ball is empty.
    surface = poissonSurface(scale=1.0, offset=0.0, level_set=0.1, alpha=0.5)
    params = {"p": jnp.zeros((1, 3), jnp.float32)}
    _, r, _ = surface.empty_sphere(params, jnp.array([1.0, 0.0, 0.0], jnp.float32), jnp.float32(1e-3))
    np.testing.assert_allclose(float(r), 0.5, rtol=1e-6)


@pytest.mark.parametrize("start", [[0.5, 0.0, 0.0], [0.0, 0.0, -0.3]])
def test_poisson_surface_multi_step_wos_reaches_level_set(start):
    # Unit sphere around one monopole; u = 1 on the boundary, no source.
    surface = poissonSurface(scale=1.0, offset=0.0, level_set=1.0)
    params = {"p": jnp.zeros((1, 3), jnp.float32)}
    integrator = WoSIntegrator(
        empty_sphere=EmptySphereQuery.from_surface(surface),
        boundary_condition_fn=lambda x: jnp.asarray(1.0, dtype=x.dtype),
        source_term_fn=lambda x: jnp.asarray(0.0, dtype=x.dtype),
        dim=3,
        max_steps=512,
        eps=1e-3,
    )
    details = integrator.integrate_batch(
        params,
        jnp.array([start], jnp.float32),
        jr.PRNGKey(7),
        init_reach=0.05,
        n_samples=64,
        steps_between_refill=32,
        max_active_states=64,
        jit_buck_size=1,
        return_details=True,
    )
    assert int(details.successful_samples[0]) == 64
    assert int(details.termination_counts[0, WT.MAX_STEPS]) == 0
    assert int(details.termination_counts[0, WT.INVALID]) == 0
    assert float(details.nSteps[0]) > 1.0  # genuinely multi-step


@pytest.mark.parametrize("kwargs", [
    {"dim": 2},
    {"scale": 0.0},
    {"scale": -1.0},
    {"alpha": 1.25},
    {"alpha": 0.0},
])
def test_poisson_surface_rejects_invalid_configuration(kwargs):
    args = {"scale": 1.0, "offset": 0.0, "level_set": 1.0}
    args.update(kwargs)
    with pytest.raises(ValueError):
        poissonSurface(**args)


@pytest.mark.parametrize("shrink", [0.0, 1e-4])
def test_classify_box_rejects_corner_clipping_plane(shrink):
    # Plane f(x) = n . (x - x0) with |n| = 1 placed so its distance to the box
    # center equals (or is slightly below) half_diag: it touches/clips a corner.
    lower = jnp.array([-1.0, -1.0, -1.0], jnp.float32)
    upper = jnp.array([1.0, 1.0, 1.0], jnp.float32)
    half_diag = float(jnp.sqrt(3.0))
    n = jnp.ones(3, jnp.float32) / jnp.sqrt(3.0)

    def plane(params, x):
        return jnp.dot(n, x) - params["d"]

    surface = lipschitzImplicit(lipschitz_bound=1.0, fn=plane, level_set=0.0, dim=3)
    params = {"d": jnp.float32(half_diag * (1.0 - shrink))}
    assert int(surface.classify_box(params, lower, upper)) == 0
    # Well clear of the box: certified.
    assert int(surface.classify_box({"d": jnp.float32(2.0 * half_diag)}, lower, upper)) == -1


def test_uniform_ray_bbox_samplers_finite_and_on_box():
    keys = jr.split(jr.PRNGKey(42), 256)
    lo2, hi2 = jnp.array([-1.0, -2.0], jnp.float32), jnp.array([1.5, 0.5], jnp.float32)
    hit2, d2, p2, tmax2 = jax.vmap(sample_uniform_ray_bbox_2d, in_axes=(0, None, None, None))(
        keys, lo2, hi2, jnp.float32
    )
    assert bool(jnp.any(hit2))
    assert bool(jnp.all(jnp.isfinite(d2[hit2])))
    assert bool(jnp.all(jnp.isfinite(p2[hit2])))
    assert bool(jnp.all(tmax2[hit2] >= 0.0))
    np.testing.assert_allclose(jnp.linalg.norm(d2, axis=-1), 1.0, atol=1e-5)

    lo3, hi3 = jnp.array([-1.0, -1.0, -1.0], jnp.float32), jnp.array([1.0, 2.0, 1.5], jnp.float32)
    hit3, d3, p3, tmax3 = jax.vmap(sample_uniform_ray_bbox_3d, in_axes=(0, None, None, None))(
        keys, lo3, hi3, jnp.float32
    )
    assert bool(jnp.any(hit3))
    assert bool(jnp.all(jnp.isfinite(d3[hit3])))
    assert bool(jnp.all(jnp.isfinite(p3[hit3])))
    assert bool(jnp.all(tmax3[hit3] >= 0.0))
    np.testing.assert_allclose(jnp.linalg.norm(d3, axis=-1), 1.0, atol=1e-5)


def test_camera_jit_and_material_zero_ref_idx():
    cam = Camera.setup_Camera(
        image_width=16,
        image_height=16,
        vfov=45.0,
        lookfrom=jnp.array([0.0, 0.0, 3.0], jnp.float32),
        lookat=jnp.zeros(3, jnp.float32),
        vup=jnp.array([0.0, 1.0, 0.0], jnp.float32),
        defocus_angle=0.0,
    )
    # Also callable on an instance because of @staticmethod.
    cam_defocus = cam.setup_Camera(
        image_width=16,
        image_height=16,
        vfov=45.0,
        lookfrom=jnp.array([0.0, 0.0, 3.0], jnp.float32),
        lookat=jnp.zeros(3, jnp.float32),
        vup=jnp.array([0.0, 1.0, 0.0], jnp.float32),
        defocus_angle=2.0,
    )
    gen = jax.jit(generate_antialiased_ray)
    o0, d0 = gen(cam, jnp.int32(4), jnp.int32(5), jr.PRNGKey(0))
    o1, d1 = gen(cam_defocus, jnp.int32(4), jnp.int32(5), jr.PRNGKey(0))
    assert bool(jnp.all(jnp.isfinite(o0))) and bool(jnp.all(jnp.isfinite(d0)))
    assert bool(jnp.all(jnp.isfinite(o1))) and bool(jnp.all(jnp.isfinite(d1)))

    materials = Material(
        type=jnp.array([0, 1], jnp.int32),
        albedo=jnp.ones((2, 3), jnp.float32),
        fuzz=jnp.array([0.0, 0.1], jnp.float32),
        ref_idx=jnp.array([0.0, 0.0], jnp.float32),
    )
    for idx in (0, 1):
        out = scatter(
            materials,
            idx,
            jnp.array([0.0, 0.0, -1.0], jnp.float32),
            jnp.array([0.0, 0.0, 1.0], jnp.float32),
            jr.PRNGKey(idx),
        )
        assert bool(jnp.all(jnp.isfinite(out[0])))


@pytest.mark.parametrize("interval_representation", ["endpoints", "midpoint_radius"])
@pytest.mark.parametrize("degree", [1, 2, 3])
def test_autobound_queries_stop_at_nearest_quadratic_root(interval_representation, degree):
    pytest.importorskip("jnp_bounds")
    from surfaces.implicit.jnp_bounded import jnpboundedImplicit

    # Quadratic coefficient eigenvalues (3, 0, 0). The nearest zero is at |x| = 1.
    surface = jnpboundedImplicit(
        fn=lambda p, x: 3 * x[0] ** 2 - 3,
        dim=3, level_set=0., autobounds_max_degree=degree,
        interval_representation=interval_representation,
    )
    _, radius, _ = jax.jit(surface.empty_sphere)(None, jnp.zeros(3), 2.)
    _, step, clear = jax.jit(surface.ray_step)(None, jnp.zeros(3), jnp.eye(3)[0], 2.)
    assert not bool(clear)
    # Degree one bounds the slope by 6 on both regions of reach 2.
    for distance in (radius, step):
        assert float(distance) <= 1.
        assert float(distance) == pytest.approx(.5 if degree == 1 else 1., abs=1e-4)
    if degree == 1:
        with pytest.raises(ValueError, match="degree 2 or 3"):
            surface.ray_step_with_grad(None, jnp.zeros(3), jnp.eye(3)[0], 2.)


def test_autobound_empty_sphere_nearly_isotropic_quadratic():
    pytest.importorskip("jnp_bounds")
    from surfaces.implicit.jnp_bounded import jnpboundedImplicit

    surface = jnpboundedImplicit(
        fn=lambda p, x: p * x[0]**2 + x[1]**2 + x[2]**2 - 1.,
        dim=3, level_set=0., autobounds_max_degree=2,
        interval_representation="endpoints",
    )
    p = np.float32(1.0003)
    _, radius, _ = jax.jit(surface.empty_sphere)(p, jnp.zeros(3, jnp.float32), 2.)
    nearest_zero = 1 / np.sqrt(float(p))
    assert float(radius) <= nearest_zero
    np.testing.assert_allclose(radius, nearest_zero, rtol=1e-4)


@pytest.mark.parametrize("interval_representation", ["endpoints", "midpoint_radius"])
@pytest.mark.parametrize("affine", [False, True])
def test_autobound_queries_with_lower_degree_enclosures(affine, interval_representation):
    pytest.importorskip("jnp_bounds")
    from surfaces.implicit.jnp_bounded import jnpboundedImplicit

    def field(offset, x):
        return offset + x[0] if affine else offset

    surface = jnpboundedImplicit(
        2, fn=field, dim=2, level_set=0., interval_representation=interval_representation,
    )
    point = jnp.zeros(2, dtype=jnp.float32)
    offset = jnp.float32(.25)
    lower, upper = point - .5, point + .5
    direction = jnp.array([-1., 0.], dtype=point.dtype)
    residual, radius, _ = jax.jit(surface.empty_sphere)(offset, point, .5)
    np.testing.assert_allclose(residual, .25)
    assert float(radius) <= (.25 if affine else .5)
    np.testing.assert_allclose(radius, .25 if affine else .5, rtol=1e-5)

    _, step, exits, grad = jax.jit(surface.ray_step_with_grad)(offset, point, direction, .5)
    assert float(step) <= (.25 if affine else .5)
    np.testing.assert_allclose(step, .25 if affine else .5, rtol=1e-5)
    assert bool(exits) != affine
    np.testing.assert_array_equal(grad, [int(affine), 0])

    field_lower, field_upper = jax.jit(surface.box_bounds)(offset, lower, upper)
    assert field_lower <= (.25 - .5 if affine else .25)
    assert field_upper >= (.25 + .5 if affine else .25)

    signs = jax.jit(surface.classify_subcubes)(
        offset, lower, upper, jnp.stack([lower, point]), jnp.stack([point, upper])
    )
    np.testing.assert_array_equal(signs, [0 if affine else 1, 1])
    for bound in jax.jit(surface.box_grad_bounds)(offset, lower, upper):
        np.testing.assert_array_equal(bound, grad)
    for bound in jax.jit(surface.box_hessian_bounds)(offset, lower, upper):
        np.testing.assert_array_equal(bound, np.zeros((2, 2)))


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_autobound_empty_sphere_constant_enclosure(dim):
    pytest.importorskip("jnp_bounds")
    from surfaces.implicit.jnp_bounded import jnpboundedImplicit

    surface = jnpboundedImplicit(
        fn=lambda p, x: p[0] * x[0]**2 + p[1],
        dim=dim, level_set=1., autobounds_max_degree=2,
        interval_representation="endpoints",
    )
    query = jax.jit(EmptySphereQuery.from_surface(surface, policy=grow_shrink(maximum=4.)).__call__)
    origin = jnp.zeros(dim)
    for offset in (-2., 4.):
        params = jnp.array([0., offset])
        position, reach = origin, 2.
        for expected_radius, expected_reach in [(2., 3.), (3., 4.), (4., 4.)]:
            residual, radius, reach = query(params, position, reach)
            assert float(residual) == offset - 1.
            assert float(radius) == expected_radius
            assert float(reach) == expected_reach
            position = position.at[0].add(radius)

    residual, radius, next_reach = query(jnp.array([0., 1.]), origin, 2.)
    assert float(residual) == 0.
    assert float(radius) == 0.
    assert float(next_reach) == 1.


def _absolute(x):
    return jax.nn.relu(x) + jax.nn.relu(-x)


@pytest.mark.parametrize("arithmetic", ["interval", "affine_fixed", "affine_full"])
def test_affine_arithmetic_encloses_the_field(arithmetic):
    weights = jnp.asarray(np.random.default_rng(3).normal(size=(3, 6)), jnp.float32)
    fields = {
        "relu": lambda p, x: jnp.sum(jax.nn.relu(x @ weights + p)),
        "elu": lambda p, x: jax.nn.elu(x @ weights - p) @ weights[0],
        "softplus": lambda p, x: jax.nn.softplus(4 * (x @ weights)) @ weights[1] + p,
        "sigmoid": lambda p, x: jax.nn.sigmoid(3 * (x @ weights) + p) @ weights[0],
        "abs": lambda p, x: jnp.abs(x @ weights - p) @ weights[2],
        "sin": lambda p, x: jnp.sin(3 * (x @ weights) + p) @ weights[2],
        "branches": lambda p, x: jnp.tanh(x @ weights)[0] * jnp.sin(x[1]) - (x[2] - p)**2 / 2,
        # Each branch has range [0, 1]. Sharing error symbols would cancel them.
        "cancellation": lambda p, x: _absolute(x[0]) - _absolute(x[1]),
    }
    rng = np.random.default_rng(4)
    center = rng.uniform(-1, 1, (64, 3)).astype(np.float32)
    half = rng.uniform(.01, 1, (64, 3)).astype(np.float32)
    points = center[:, None] + half[:, None] * rng.uniform(-1, 1, (64, 512, 3)).astype(np.float32)
    for name, fn in fields.items():
        surface = affineImplicit(fn=fn, level_set=.1, dim=3, arithmetic=arithmetic)
        param = jnp.float32(.3)
        lower, upper = jax.vmap(surface.box_bounds, (None, 0, 0))(param, center - half, center + half)
        values = np.asarray(jax.vmap(jax.vmap(fn, (None, 0)), (None, 0))(param, points))
        assert np.all(lower <= values.min(axis=1) + 1e-5) and np.all(values.max(axis=1) <= upper + 1e-5), name
        subs = center[:, None] + half[:, None] * rng.uniform(-1, .5, (64, 8, 3)).astype(np.float32)
        sizes = .5 * half[:, None]
        signs = np.asarray(jax.vmap(surface.classify_affine_subcubes, (None, 0, 0, 0, 0))(
            param, center - half, center + half, subs, subs + sizes))
        inside = subs[:, :, None] + sizes[:, None] * rng.uniform(0, 1, (64, 8, 64, 3)).astype(np.float32)
        residual = np.asarray(jax.vmap(jax.vmap(jax.vmap(surface.signed_value, (None, 0)), (None, 0)), (None, 0))(
            param, inside))
        assert np.all((signs[..., None] == 0) | (np.sign(residual) == signs[..., None])), name


def test_affine_arithmetic_reference_values_and_unsupported_operations():
    lower, upper = -jnp.ones(2), jnp.ones(2)

    def bounds(fn, arithmetic="affine_full"):
        return affineImplicit(fn=fn, level_set=0., dim=2, arithmetic=arithmetic).box_bounds(None, lower, upper)

    # On [-1, 1], ReLU lies within 1/4 of (x + 1/2) / 2.
    np.testing.assert_allclose(bounds(lambda _, x: jax.nn.relu(x[0])), (-.5, 1.))
    # Affine symbols cancel in differences. Intervals do not.
    np.testing.assert_allclose(bounds(lambda _, x: x[0] - x[0]), (0., 0.))
    np.testing.assert_allclose(bounds(lambda _, x: x[0] - x[0], "interval"), (-2., 2.))
    with pytest.raises(NotImplementedError, match="exp"):
        bounds(lambda _, x: jnp.exp(x[0]))
    # The name alone does not make a function the standard ELU.
    with pytest.raises(NotImplementedError):
        bounds(lambda _, x: jax.nn.elu(x, alpha=2.)[0])


@pytest.mark.parametrize("arithmetic", ["interval", "affine_fixed", "affine_full"])
def test_affine_arithmetic_rays_and_spheres(arithmetic):
    surface = affineImplicit(fn=lambda radius, x: jnp.sum(x**2) - radius**2, level_set=0., dim=3,
                             arithmetic=arithmetic)
    ray, sphere = (jax.jit(query.from_surface(surface).__call__) for query in (RayQuery, EmptySphereQuery))
    position, direction, reach = jnp.array([0., 0., 3.]), jnp.array([0., 0., -1.]), jnp.float32(1.)
    for _ in range(80):
        residual, distance, reach, _ = ray(jnp.float32(1.), position, direction, reach)
        position = position + distance * direction
        assert residual >= 0
    np.testing.assert_allclose(position[2], 1., atol=1e-3)
    residual, radius, _ = sphere(jnp.float32(1.), jnp.array([0., 0., 3.]), jnp.float32(.5))
    assert residual == 8. and radius == .5
    assert sphere(jnp.float32(1.), jnp.array([0., 0., 3.]), jnp.float32(2.5)).radius == 0


def test_registered_activation_bounds_a_user_function():
    @jax.jit
    def softened_square(x):
        return jnp.sqrt(1 + x**2)

    surface = affineImplicit(fn=lambda scale, x: softened_square(scale * x)[0], level_set=0., dim=1,
                             arithmetic="affine_full")
    box = jnp.float32(2.), -jnp.ones(1), jnp.ones(1)
    with pytest.raises(NotImplementedError, match="register_activation"):
        surface.box_bounds(*box)
    register_activation(softened_square, convex_rule(
        softened_square, lambda x: x / jnp.sqrt(1 + x**2), lambda slope: slope / jnp.sqrt(1 - slope**2)))
    np.testing.assert_allclose(jax.jit(surface.box_bounds)(*box), (1., np.sqrt(5.)), rtol=1e-6)
    with pytest.raises(ValueError, match="jax.jit"):
        register_activation(lambda x: jnp.exp(x) + x, None)
