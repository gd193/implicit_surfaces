import jax
import jax.numpy as jnp
import numpy as np

from examples.geometry import BoxWithoutObstacle
from surfaces.implicit.lipschitz import lipschitzImplicit


def test_box_difference_delegates_scaled_level_set_and_step_policy():
    # The plane at x = 0 excludes the left half of the box. Scaling the
    # field changes its residual but must preserve the walk radius.
    obstacle = lipschitzImplicit(10., fn=lambda p, x: 10*x[0] + p, level_set=3., dim=2)
    domain = BoxWithoutObstacle(obstacle)
    params = dict(obstacle=3., box=dict(min_corner=-jnp.ones(2), max_corner=jnp.ones(2)))
    xs = jnp.array([[-.25, 0.], [.02, 0.], [.75, 0.], [1.1, 0.]])
    value, radius, clear = jax.jit(jax.vmap(lambda x: domain.empty_sphere(params, x, jnp.array(.1))))(xs)
    np.testing.assert_allclose(value, jax.vmap(lambda x: domain.signed_value(params, x))(xs), atol=1e-6)
    np.testing.assert_array_equal(value < 0, [False, True, True, False])
    np.testing.assert_allclose(radius, [.25, .02, .25, .1], atol=1e-6)
    np.testing.assert_array_equal(clear, [True, False, True, True])
    assert domain.step_policy is obstacle.step_policy
