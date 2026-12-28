import jax.numpy as jnp


def spatial_termination_criterion(t_step: jnp.ndarray, fn_val: jnp.ndarray, reach: jnp.ndarray, level_set_threshold: float, epsilon: float) -> jnp.ndarray:
    """Step and reach both below ε. Never holds under a policy that keeps the reach fixed."""
    return jnp.logical_and(t_step < epsilon, reach < epsilon)
spatial_termination_criterion.needs_grad = False


def level_set_termination_criterion(t_step: jnp.ndarray, fn_val: jnp.ndarray, reach: jnp.ndarray, level_set_threshold: float, epsilon: float) -> jnp.ndarray:
    """|f − level_set| < ε. Pure value-based; bound-tightness-independent.
    Stops when the function value at the current position is within ε of the
    level set, without consulting the gradient."""
    return jnp.abs(fn_val - level_set_threshold) < epsilon
level_set_termination_criterion.needs_grad = False


def geometric_termination_criterion(t_step: jnp.ndarray, fn_val: jnp.ndarray, reach: jnp.ndarray, level_set_threshold: float, epsilon: float, *, grad_norm: jnp.ndarray) -> jnp.ndarray:
    """|f − level_set| / |∇f| < ε. First-order Euclidean-distance-to-surface
    estimate (one Newton step). Equivalent to declaring hit when a single
    gradient-step would land on the surface within ε of the current point.
    Tighter than `level_set_termination_criterion` for shallow gradients
    (|∇f| < 1) and stricter for steep ones."""
    return jnp.abs(fn_val - level_set_threshold) / (grad_norm + 1e-12) < epsilon
geometric_termination_criterion.needs_grad = True
