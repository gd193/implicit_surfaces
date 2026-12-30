"""Shared surface queries, capability checks and traversal policies.

A traversal query returns (residual, distance, clear) for a given reach. The
reach is the world-space distance the query looks ahead. `distance` is safe to
advance, whatever the policy does. `clear` only steers the policy. It says that
the bound held over the whole reach, so looking further may pay off. Residuals are
f - level_set, on either side of the surface, and ray directions must be unit
length. A zero distance can mean an undecided bound, not a hit. The policy
(see `surfaces.step_policy`) turns the answer into the reach of the next query.
"""
from typing import Any, Callable, NamedTuple

import jax
import jax.numpy as jnp


def optional_query(method):
    """Mark a base stub so consumers can check support without tracing a call."""
    method.is_query_stub = True
    return method


def require_queries(surface, *names):
    """Reject missing queries and inherited stubs, allowing concrete defaults."""
    for name in names:
        query = getattr(type(surface), name, None)
        if not callable(query) or getattr(query, "is_query_stub", False):
            raise NotImplementedError(f"{type(surface).__name__} does not implement {name}")


class RayStep(NamedTuple):
    residual: jax.Array
    distance: jax.Array
    next_reach: jax.Array
    gradient: jax.Array | None = None


class EmptySphere(NamedTuple):
    residual: jax.Array
    radius: jax.Array
    next_reach: jax.Array


class StarRadius(NamedTuple):
    radius: jax.Array
    status: jax.Array  # utils.types.Termination: EXIT means a valid radius


class SurfaceHit(NamedTuple):
    distance: jax.Array
    position: jax.Array
    normal: jax.Array  # meaningful only for HIT
    status: jax.Array  # HIT, EXIT (clear segment), or explicit failure


class LocalJet(NamedTuple):
    """Signed field value and spatial derivatives at one point."""
    residual: jax.Array
    gradient: jax.Array
    hessian: jax.Array | None


class RayQuery:
    """A surface's `ray_step` and the policy that picks the next reach."""
    def __init__(self, step: Callable, policy: Callable, *,
                 step_with_grad: Callable | None = None, needs_grad: bool = False):
        if needs_grad and step_with_grad is None:
            raise ValueError("gradient termination requires step_with_grad")
        self.step = step_with_grad if needs_grad else step
        self.policy = policy
        self.needs_grad = needs_grad

    @classmethod
    def from_surface(cls, surface, *, policy: Callable | None = None, needs_grad: bool = False):
        """Use the surface's own `step_policy` unless one is given."""
        return cls(surface.ray_step, surface.step_policy if policy is None else policy,
                   step_with_grad=getattr(surface, 'ray_step_with_grad', None), needs_grad=needs_grad)

    def __call__(self, params: Any, position, direction, reach) -> RayStep:
        values = self.step(params, position, direction, reach)
        residual, distance, clear = (jnp.asarray(v).squeeze() for v in values[:3])
        gradient = values[3] if self.needs_grad else None
        return RayStep(residual, distance, self.policy(reach, distance, clear), gradient)


class EmptySphereQuery:
    """A surface's `empty_sphere` and the policy that picks the next reach."""
    def __init__(self, sphere: Callable, policy: Callable):
        self.sphere = sphere
        self.policy = policy

    @classmethod
    def from_surface(cls, surface, *, policy: Callable | None = None):
        """Use the surface's own `step_policy` unless one is given."""
        return cls(surface.empty_sphere, surface.step_policy if policy is None else policy)

    def __call__(self, params: Any, position, reach) -> EmptySphere:
        residual, radius, clear = self.sphere(params, position, reach)
        return EmptySphere(residual, radius, self.policy(reach, radius, clear))
