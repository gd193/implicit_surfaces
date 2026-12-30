from functools import partial
from typing import Literal

import jax

# Force fp32 matmuls. JAX/XLA's default precision lets large fp32 matmuls
# (batch ≥ 2) be promoted to TF32 (19-bit mantissa, ~1e-3 relative error)
# on Ampere+ GPUs. jnp_bounds always contracts at full precision, but plain
# evaluations of the field must agree with the values its bounds are built on.
jax.config.update("jax_default_matmul_precision", "highest")
import jax.numpy as jnp
from jnp_bounds import interval_arithmetic
from jnp_bounds.autobounds import taylor_bounds
from jnp_bounds.mixed_polynomials_arithmetic import center_jet
from jnp_bounds.runtime.ranges import triangle_range, value_range
from jnp_bounds.runtime.roots import clear_radius, first_exit
from jnp_bounds.types import Interval, MidpointRadius, MixedIntervalPolynomial

from surfaces.queries import LocalJet
from surfaces.step_policy import grow_shrink

from .base import ImplicitSurface


def _interval_sign(lower, upper, level):
    """Three-valued sign of an interval: -1 below the level, +1 above, 0 straddling."""
    return jnp.where(upper < level, jnp.int8(-1), jnp.where(lower > level, jnp.int8(1), jnp.int8(0)))


class jnpboundedImplicit(ImplicitSurface):
    """
    Implicit surface whose queries are bounded by Taylor enclosures from jnp_bounds.

    The field may be any JAX function built from primitives that jnp_bounds supports.
    Rays bound the field along the line, so every degree gives a one-dimensional
    enclosure. Spheres and boxes bound it on a box around the query. Safe distances
    and signs hold for the stored coefficients. Rounding in the field value at the
    query point is not covered, so a residual near zero needs a hit tolerance.
    Queries run native kernels and cannot be differentiated.
    """

    step_policy = staticmethod(grow_shrink())

    def __init__(
        self,
        autobounds_max_degree: int,
        precision_mode: str | None = None,
        *,
        interval_representation: Literal["endpoints", "midpoint_radius"],
        **kwargs,
    ):
        """
        Args:
            autobounds_max_degree: Enclosure degree, 1 to 3. Degree one bounds the
                slope, degree two the curvature and degree three the third derivative.
            fn (Callable): Field `fn(params, x)` with one scalar value.
            level_set (float): The level set value for the implicit surface.
            interval_representation: Required storage choice for Taylor enclosures and
                range-query boxes, either `"endpoints"` or `"midpoint_radius"`.
        """
        super().__init__(**kwargs)
        self.autobounds_max_degree = autobounds_max_degree
        self._interval_type = Interval if interval_representation == "endpoints" else MidpointRadius
        self._bounds = partial(
            taylor_bounds,
            max_degree=autobounds_max_degree,
            composition_algorithm="specialized",
            interval_representation=interval_representation,
            precision_mode=precision_mode,
        )
        self._field_bounds = self._bounds(self._scalar_field)
        self._ray_bounds = self._bounds(
            lambda params, origin, direction, t: self._scalar_field(params, origin + t[0] * direction)
        )
        self._derivative_bounds = {}
        self._patch_bounds = self._bounds(self._patch_field)

    def _scalar_field(self, params, x):
        return jnp.asarray(self.fn(params, x)).reshape(())

    def _box_range(self, bounds, params, lower, upper, sub_lower=None, sub_upper=None):
        """Bound on a box, or on boxes inside it stacked on the leading axis."""
        center = 0.5 * (lower + upper)
        box = interval_arithmetic.from_endpoints(lower, upper, like=self._interval_type)
        enclosure = bounds(params, center, x_trust_region=box).polynomial_enclosure
        if sub_lower is not None:
            box = interval_arithmetic.from_endpoints(sub_lower.T, sub_upper.T, like=self._interval_type)
            center = center[:, None]
        # Subtracting the center rounds outward.
        offsets = interval_arithmetic.subtract(box, center)
        return interval_arithmetic.endpoints(value_range(enclosure, offsets))

    def _derivative_range(self, params, lower, upper, axes):
        """Bound one partial derivative. The enclosure of the field does not bound it."""
        if axes not in self._derivative_bounds:
            field = self._scalar_field
            for axis in axes:
                field = self._partial(field, axis)
            self._derivative_bounds[axes] = self._bounds(field)
        return self._box_range(self._derivative_bounds[axes], params, lower, upper)

    def _partial(self, field, axis):
        def derivative(params, x):
            direction = jnp.asarray([int(i == axis) for i in range(self.dim)], x.dtype)
            return jax.jvp(lambda y: field(params, y), (x,), (direction,))[1]

        return derivative

    def ray_step(self, params, ray_origin, ray_direction, reach):
        """Advance to the first possible crossing within the reach."""
        reach = jnp.asarray(reach, ray_origin.dtype)
        enclosure = self._ray_bounds(
            params, ray_origin, ray_direction, jnp.zeros(1, ray_origin.dtype), z_region=(0.0, reach)
        ).polynomial_enclosure
        step, clear = first_exit(enclosure, reach, level=self.level_set)
        return center_jet(enclosure).value - self.level_set, step, clear

    def ray_step_with_grad(self, params, ray_origin, ray_direction, reach):
        if self.autobounds_max_degree == 1:
            raise ValueError("Gradient-based termination requires Taylor degree 2 or 3")
        return super().ray_step_with_grad(params, ray_origin, ray_direction, reach)

    def box_bounds(self, params, lower, upper):
        return self._box_range(self._field_bounds, params, lower, upper)

    def classify_box(self, params, lower, upper):
        """Sign over the box itself, tighter than the default circumscribed sphere."""
        return _interval_sign(*self.box_bounds(params, lower, upper), self.level_set)

    def classify_subcubes(self, params, parent_lower, parent_upper, sub_lowers, sub_uppers):
        """Classify N boxes inside the parent from one enclosure of the parent."""
        bounds = self._box_range(
            self._field_bounds, params, parent_lower, parent_upper, sub_lowers, sub_uppers
        )
        return _interval_sign(*bounds, self.level_set)

    def classify_affine_subcubes(self, params, parent_lower, parent_upper, sub_lowers, sub_uppers):
        """Use the tangent plane at the center, shifted by the range of the higher orders.

        A degree-one enclosure is itself an affine family.
        """
        if self.autobounds_max_degree == 1:
            return self.classify_subcubes(params, parent_lower, parent_upper, sub_lowers, sub_uppers)
        center = 0.5 * (parent_lower + parent_upper)
        parent = interval_arithmetic.from_endpoints(parent_lower, parent_upper, like=self._interval_type)
        subs = interval_arithmetic.from_endpoints(sub_lowers.T, sub_uppers.T, like=self._interval_type)
        enclosure = self._field_bounds(params, center, x_trust_region=parent).polynomial_enclosure
        fixed, rows = enclosure.real_coeffs, 1 + enclosure.dim
        slopes = interval_arithmetic.from_point(fixed[1:rows], like=self._interval_type)
        plane = MixedIntervalPolynomial(fixed[:1], slopes, dim=enclosure.dim)
        higher = MixedIntervalPolynomial(fixed.at[:rows].set(0), enclosure.interval_coeffs, dim=enclosure.dim)
        shift = value_range(higher, interval_arithmetic.subtract(parent, center))
        signs = value_range(plane, interval_arithmetic.subtract(subs, center[:, None]))
        return _interval_sign(*interval_arithmetic.endpoints(interval_arithmetic.add(signs, shift)),
                              self.level_set)

    def box_grad_bounds(self, params, lower, upper):
        """Bound the gradient function independently over the box."""
        bounds = [self._derivative_range(params, lower, upper, (i,)) for i in range(self.dim)]
        return tuple(jnp.stack(side) for side in zip(*bounds, strict=True))

    def box_hessian_bounds(self, params, lower, upper):
        """Bound the Hessian function independently over the box."""
        axes = range(self.dim)
        bounds = {
            (i, j): self._derivative_range(params, lower, upper, (i, j))
            for i in axes
            for j in axes[i:]
        }
        return tuple(
            jnp.stack([jnp.stack([bounds[min(i, j), max(i, j)][side] for j in axes]) for i in axes])
            for side in (0, 1)
        )

    def empty_sphere(self, params, x, reach):
        """Radius around `x`, at most the reach, that the enclosure proves empty."""
        reach = jnp.asarray(reach, x.dtype)
        enclosure = self._field_bounds(params, x, z_region=(-reach, reach)).polynomial_enclosure
        radius, clear = clear_radius(enclosure, reach, level=self.level_set)
        return center_jet(enclosure).value - self.level_set, radius, clear

    def make_local_jet(self, order):
        """Return a point query for the signed residual and fixed spatial derivatives."""
        if order not in (1, 2):
            raise ValueError("Local jet order must be 1 or 2")
        if self.autobounds_max_degree <= order:
            raise NotImplementedError(f"Order {order} requires Taylor degree {order + 1} or higher")

        def query(params, point):
            enclosure = self._field_bounds(params, point, z_region=(0., 0.)).polynomial_enclosure
            jet = center_jet(enclosure)
            return LocalJet(jet.value - self.level_set, jet.gradient, jet.hessian if order == 2 else None)

        return query

    # Triangles. Chart offsets start at the centroid.
    def _patch_field(self, params, center, edges, uv):
        return self._scalar_field(params, center + uv[0] * edges[0] + uv[1] * edges[1])

    def check_triangle(self, params, vertices, epsilon):
        """Opposite signs on both offset triangles bracket a zero on every normal."""
        if self.dim != 3 or vertices.shape != (3, 3):
            raise ValueError("check_triangle requires three vertices in 3D")
        center = jnp.mean(vertices, axis=0)
        edges = vertices[1:] - vertices[0]
        normal = jnp.cross(edges[0], edges[1])
        normal = normal / jnp.linalg.norm(normal)
        third, two_thirds = (jnp.nextafter(jnp.asarray(v, center.dtype), jnp.inf) for v in (1 / 3, 2 / 3))
        corners = jnp.stack((jnp.stack((-third, two_thirds, -third)), jnp.stack((-third, -third, two_thirds))))
        low, high = jnp.full(2, -third), jnp.full(2, two_thirds)

        def sign(offset):
            enclosure = self._patch_bounds(params, center + offset * normal, edges, jnp.zeros(2, center.dtype),
                                           z_region=(low, high)).polynomial_enclosure
            return _interval_sign(*interval_arithmetic.endpoints(triangle_range(enclosure, corners)), self.level_set)

        epsilon = jnp.asarray(epsilon, center.dtype)
        return sign(epsilon) * sign(-epsilon) == -1
