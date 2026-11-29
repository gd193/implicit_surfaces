import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from surfaceSampler.resampling import curvature_weights, resample_indices
from surfaceSampler.sampler import SurfaceSampler
from surfaces.implicit.lipschitz import lipschitzImplicit, sdfImplicit


@pytest.mark.parametrize('dim', [2, 3])
@pytest.mark.parametrize('factor', [-7., 1., 1e20])
def test_curvature_on_rescaled_level_set(dim, factor):
    radius = 2.
    surface = lipschitzImplicit(fn=lambda a, x: a * (jnp.dot(x, x) - 1),
                                dim=dim, level_set=factor * (radius**2 - 1),
                                lipschitz_bound=8 * abs(factor))
    # Exercise multiple bounded batches, with padding at the tail.
    points = jnp.concatenate([radius * jnp.eye(dim), radius * jnp.eye(dim)[:1]])
    weights = curvature_weights(surface, factor, points, 3., batch_size=2)
    np.testing.assert_allclose(weights, 1 + 3 * np.sqrt(dim - 1) / radius, rtol=2e-6)


def test_curvature_in_small_world_units():
    radius = 1e-22
    surface = lipschitzImplicit(fn=lambda _, x: jnp.dot(x, x), dim=2,
                                level_set=0., lipschitz_bound=1.)
    point = jnp.array([[radius, 0.]], dtype=jnp.float32)
    np.testing.assert_allclose(curvature_weights(surface, None, point, radius), [2.])


def test_saddle_and_flat_patch():
    saddle = lambda _, x: x[2] - (x[0]**2 - x[1]**2) / 2
    for fn, curvature in [(saddle, np.sqrt(2)), (lambda _, x: x[2], 0)]:
        surface = lipschitzImplicit(fn=fn, dim=3, level_set=0., lipschitz_bound=3.)
        np.testing.assert_allclose(curvature_weights(surface, None, jnp.zeros((1, 3)), 1),
                                   [1 + curvature], rtol=2e-6)


def test_undefined_curvature():
    surface = lipschitzImplicit(fn=lambda _, x: jnp.dot(x, x), dim=2,
                                level_set=0., lipschitz_bound=4.)
    points = jnp.array([[1., 0.], [2., 0.], [0., 0.]])
    with pytest.raises(ValueError, match='candidate 2'):
        curvature_weights(surface, None, points, 1, batch_size=2)
    np.testing.assert_array_equal(curvature_weights(surface, None, points, 0), np.ones(3))
    for scale in [-1., np.nan, np.inf]:
        with pytest.raises(ValueError, match='length_scale'):
            curvature_weights(surface, None, points, scale)


def test_sample_indices():
    key = jr.key(9)
    weights = jnp.array([0., 1., 3., 0.]) * 1e38
    indices = resample_indices(key, weights, 16384)
    np.testing.assert_array_equal(indices, resample_indices(key, weights, 16384))
    assert np.isin(indices, [1, 2]).all()
    assert abs(np.mean(np.asarray(indices) == 2) - .75) < .02
    for w in [[], [0], [2]]:
        empty = resample_indices(key, w, 0)
        assert empty.shape == (0,) and np.issubdtype(empty.dtype, np.integer)
    for w in [[], [0, 0], [-1], [np.inf], [np.nan], [[1]], [1j]]:
        with pytest.raises(ValueError):
            resample_indices(key, w, 1)
    for count in [1.5, -1, True]:
        with pytest.raises(ValueError, match='num_points'):
            resample_indices(key, [1], count)


def two_circles(_, x):
    small = jnp.linalg.norm(x - jnp.array([-.55, 0.])) - .25
    large = jnp.linalg.norm(x - jnp.array([.45, 0.])) - .5
    return jnp.minimum(small, large)


def test_two_circle_sampling():
    surface = sdfImplicit(fn=two_circles, dim=2)
    bounds = jnp.ones(2)
    cast_key, draw_key = jr.split(jr.key(33))
    sampler = SurfaceSampler.from_surface(surface, epsilon=.001, max_step=1024,
                                          n_compactions=0)
    points = sampler.sample_surface_points(None, cast_key, -bounds, bounds, 2048)
    weights = curvature_weights(surface, None, points, .5)
    indices = resample_indices(draw_key, weights, 8192)
    selected = points[indices]
    small = points[:, 0] < -.2
    assert selected.shape == (8192, 2)
    share = float(jnp.mean(selected[:, 0] < -.2))
    assert abs(float(small.mean()) - 1/3) < .045
    assert abs(share - float(jnp.sum(weights * small) / weights.sum())) < .025
    assert abs(share - 3/7) < .045

    limited = SurfaceSampler.from_surface(surface, max_step=1)
    with pytest.raises(RuntimeError, match='incomplete surface sampling'):
        limited.sample_surface_points(None, cast_key, -bounds, bounds, 16)
