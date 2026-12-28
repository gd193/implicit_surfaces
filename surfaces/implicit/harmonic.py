from typing import Tuple

import jax.numpy as jnp

from surfaces.step_policy import fixed_reach

from .base import ImplicitSurface


class harmonicImplicit(ImplicitSurface):
    r"""
    A jax-based implementation of a harmonic function f, i.e., a function that satisfies Laplace's equation \nabla^2 f = 0.
    Inherits from ImplicitSurface.
    """

    # The radius is set by the field's singularities, not by the reach.
    step_policy = staticmethod(fixed_reach)

    def __init__(self, alpha, **kwargs):
        """
        Initialize the implicit harmonic function defined in jax.

        Args:
            alpha (float): Fraction of the singularity-free radius used as the Harnack ball.
            **kwargs: forwarded to ImplicitSurface (fn, level_set, dim).
        """
        super().__init__(**kwargs)
        self.alpha = alpha

    def c_bound(self, params, x, R) -> jnp.ndarray:
        """
        Lower bound of the harmonic function on the ball B_R(x).

        Args:
            x (jnp.ndarray): Center of the ball.
            R (jnp.ndarray): The ball radius.
        Returns:
            c_bound (jnp.ndarray): A value c with f(y) >= c for all y in B_R(x).
        """
        raise NotImplementedError("C bound computation is implemented for specific harmonic functions.")

    def harnack_bound(self, params, x, f_val, R) -> jnp.ndarray:
        """
        Compute the Harnack bound for the harmonic function at point x.

        Args:
            x (jnp.ndarray): The point at which to compute the Harnack bound.
            f_val (jnp.ndarray): f(x) − level_set.
            R (jnp.ndarray): The query reach.
        Returns:
            harnack_bound (jnp.ndarray): Radius of a ball around x free of the level set.
        """
        raise NotImplementedError("Harnack bound computation is implemented for specific harmonic functions.")


    def empty_sphere(self, params, x, reach) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """Radius from the Harnack bound, which may exceed the reach."""
        residual = self(params, x) - self.level_set
        radius = self.harnack_bound(params, x, residual, reach)
        return residual, radius, radius > reach

    def ray_step(self, params, ray_origin, ray_direction, reach) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """Sphere tracing: the Harnack radius is safe in every direction."""
        return self.empty_sphere(params, ray_origin, reach)


class poissonSurface(harmonicImplicit):
    r"""
    A jax-based implementation of a Poisson surface, i.e. a surface represented as level set of a field defined as sum of monopoles.
    f(x) = c + \sum_i a * (1 / ||x - p_i||)
    where p_i are the monopole positions,
    a > 0 is the common monopole strength and
    c is a constant offset.

    The 1/r kernel is harmonic only in 3D, so `dim` must be 3. The empty
    sphere follows the Harnack tracing bound of Gillespie et al. 2024
    (§2 Eq. 7, Algorithm 1).
    """
    def __init__(self, scale: float, offset: float, level_set: float = 1.0, alpha: float = 1.0, dim: int = 3):
        """
        Initialize the Poisson surface.
        Args:
            scale (float): Monopole strength a > 0.
            offset (float): Constant offset c.
            level_set (float): The level set value for the implicit surface.
            alpha (float): Fraction in (0, 1] of the distance to the nearest
                monopole used as the Harnack ball radius.
            dim (int): Spatial dimension; must be 3.
        """
        if dim != 3:
            raise ValueError(f"poissonSurface requires dim=3 (1/r is harmonic only in 3D), got dim={dim}")
        if not scale > 0:
            raise ValueError(f"poissonSurface requires scale > 0, got scale={scale}")
        if not 0.0 < alpha <= 1.0:
            raise ValueError(f"poissonSurface requires 0 < alpha <= 1, got alpha={alpha}")
        super().__init__(fn=self.monopole_field, level_set=level_set, alpha=alpha, dim=dim)
        self.a = scale
        self.c = offset


    def monopole_field(self, params, x):
        p = params['p']
        d = jnp.linalg.norm(x - p, axis=-1)
        return jnp.sum(self.a * (1. / (d + 1e-9)), axis=-1) + self.c


    def c_bound(self, params, x, R):
        """Exact lower bound of f on B_R(x) for 0 < R <= min_i ||x - p_i||.

        Each monopole a / ||y - p_i|| is minimized on the ball at distance
        ||x - p_i|| + R, which is strictly tighter than the offset alone.
        """
        d = jnp.linalg.norm(x[None, :] - params['p'], axis=-1)
        return self.c + jnp.sum(self.a / (d + R + 1e-9), axis=-1)


    def harnack_bound(self, params, x, f_val, R) -> jnp.ndarray:
        """
        Harnack-safe radius around x (Gillespie et al. 2024, Algorithm 1 lines 9–13).

        Args:
            x (jnp.ndarray): The point at which to compute the Harnack bound.
            f_val (jnp.ndarray): f(x) − level_set.
            R (jnp.ndarray): Query reach, unused because the Harnack ball
                is set by the singularity distance.

        Returns:
            harnack_bound (jnp.ndarray): Radius of a ball around x free of the level set.
        """
        R_sing = jnp.min(jnp.linalg.norm(x[None, :] - params['p'], axis=-1))
        R_ball = self.alpha * R_sing
        c = self.c_bound(params, x, R_ball)
        f_raw = f_val + self.level_set
        # The level set cannot enter the ball when it lies at or below the lower bound.
        unreachable = self.level_set <= c
        denom = jnp.where(self.level_set > c, self.level_set - c, 1.0)
        a = jnp.maximum((f_raw - c) / denom, 0.0)
        rho = 0.5 * R_ball * jnp.abs(a + 2.0 - jnp.sqrt(a * a + 8.0 * a))
        return jnp.where(unreachable, R_ball, rho)
