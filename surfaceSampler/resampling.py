"""Weighted draws from a pool of completed surface ray hits."""
from functools import partial
import math

import jax
import jax.numpy as jnp

from utils.batch_driver import bounded_map, DEFAULT_MAX_ACTIVE_STATES
from utils.validation import check_int


def resample_indices(key, weights, num_points):
    """Draw indices independently with replacement, in proportion to weights."""
    num_points = check_int('num_points', num_points, minimum=0)
    weights = jnp.asarray(weights)
    if weights.ndim != 1 or jnp.iscomplexobj(weights):
        raise ValueError('weights must be a one-dimensional vector of real numbers')
    if not bool(jnp.all(jnp.isfinite(weights) & (weights >= 0))):
        raise ValueError('weights must be finite and nonnegative')
    if num_points == 0:
        return jnp.empty(0, dtype=jnp.int32)
    if not weights.size or not bool(jnp.any(weights > 0)):
        raise ValueError('positive draws require positive weight mass')

    weights = weights.astype(jnp.result_type(weights, jnp.float32))
    # A reciprocal of the largest finite floats can underflow. Normalize
    # by a power of two near the maximum without forming that reciprocal.
    _, exponent = jnp.frexp(jnp.max(weights))
    cumulative = jnp.cumsum(jnp.ldexp(weights, -exponent))
    draws = jax.random.uniform(key, (num_points,), dtype=weights.dtype)
    return jnp.searchsorted(cumulative / cumulative[-1], draws, side='right')


@partial(jax.jit, static_argnums=0)
def _score_batch(signed_value, params, points, length_scale):
    gradient = jax.grad(signed_value, argnums=1)
    hessian = jax.jacfwd(gradient, argnums=1)

    def score(point):
        g = gradient(params, point)
        h = hessian(params, point)
        # Cancel a common field scale before taking norms (which square entries).
        _, exponent = jnp.frexp(jnp.max(jnp.abs(g)))
        scaled_g = jnp.ldexp(g, -exponent)
        norm = jnp.linalg.norm(scaled_g)
        normal = scaled_g / norm
        tangent = jnp.eye(point.size, dtype=point.dtype) - jnp.outer(normal, normal)
        shape = tangent @ jnp.ldexp(h, -exponent) @ tangent / norm
        _, shape_exponent = jnp.frexp(jnp.max(jnp.abs(shape)))
        curvature = jnp.ldexp(jnp.linalg.norm(jnp.ldexp(shape, -shape_exponent)),
                              shape_exponent)
        weight = 1 + length_scale * curvature
        regular = (norm > 0) & jnp.all(jnp.isfinite(g)) & jnp.all(jnp.isfinite(h))
        return jnp.where(regular, weight, jnp.nan)

    return jax.vmap(score)(points)


def curvature_weights(surface, params, points, length_scale, *,
                      batch_size=DEFAULT_MAX_ACTIVE_STATES):
    """Score (N, dim) points on regular, twice-differentiable level sets.

    Return 1 + length_scale times the Frobenius norm of the shape operator.
    length_scale is measured in world units. A zero scale skips autodiff.
    """
    length_scale = float(length_scale)
    if not math.isfinite(length_scale) or length_scale < 0:
        raise ValueError('length_scale must be finite and nonnegative')
    batch_size = check_int('batch_size', batch_size)
    points = jnp.asarray(points)
    if (surface.dim not in (2, 3) or points.ndim != 2 or
            points.shape[1] != surface.dim or jnp.iscomplexobj(points)):
        raise ValueError('points must be a real (N, dim) array in 2D or 3D')
    points = points.astype(jnp.result_type(points, jnp.float32))
    if length_scale == 0 or not points.shape[0]:
        return jnp.ones(points.shape[0], points.dtype)

    score = partial(_score_batch, surface.signed_value, params, length_scale=length_scale)
    weights = bounded_map(score, points, max_active_states=batch_size)
    invalid = ~jnp.isfinite(weights)
    if bool(jnp.any(invalid)):
        raise ValueError(f'undefined curvature or nonfinite weight at candidate {int(jnp.argmax(invalid))}')
    return weights
