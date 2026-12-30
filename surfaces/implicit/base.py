import jax
import jax.numpy as jnp
from typing import Any, Callable, Tuple
import abc

from surfaces.queries import optional_query

from .primitives import safe_norm


class ImplicitSurface(abc.ABC):
    """Geometry queries on a level set.

    `ray_step` and `empty_sphere` answer for the reach they are given. Subclasses
    name the default rule for the next reach as `step_policy`, one of
    `surfaces.step_policy`, which marchers and walkers apply between queries.
    """

    step_policy: Callable

    def __init__(self, fn: Callable[[Any, jnp.ndarray], jnp.ndarray], level_set: float, dim: int):
        self.fn = fn
        self.level_set = level_set
        self.dim = dim


    def __call__(self, params: Any, x: jnp.ndarray) -> jnp.ndarray:
        """Raw fn-eval at `x` (NOT shifted by level_set). Use `signed_value`
        for level-set-aware comparisons.
        """
        return self.fn(params, x).squeeze()


    def signed_value(self, params: Any, x: jnp.ndarray) -> jnp.ndarray:
        """f(x) − level_set, the residual consumed by integrators."""
        return self.fn(params, x).squeeze() - self.level_set
    
    
    def inward_direction(self, params, position, direction, normal) -> jnp.ndarray:
        """Fold a uniform unit direction into the local inward angular region.

        Default: smooth-boundary hemisphere. Nonsmooth surfaces must override
        this operation; the integrator still owns the random sphere sample.
        """
        return jnp.where(jnp.dot(direction, normal) > 0, -direction, direction)

    @optional_query
    def star_radius(
        self, params, position, radius_cap, *, on_boundary=False, normal=None
    ):
        """Safe star radius for the interior of this Neumann surface.

        Optional capability; implementations must handle boundary-centered queries.
        Returns StarRadius with EXIT on success, INVALID/MAX_STEPS on failure.
        """
        raise NotImplementedError(f"{type(self).__name__} does not support star radii")

    @optional_query
    def intersect_ray(
        self, params, origin, direction, max_distance, *, on_boundary=False
    ):
        """First hit on a bounded unit ray, excluding its starting contact.

        Returns SurfaceHit. EXIT proves the segment is clear; incomplete queries
        must not return EXIT. Normals point outward from the enclosed domain.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not support bounded intersections"
        )


    @abc.abstractmethod
    def empty_sphere(self, params: Any, x: jnp.ndarray, reach: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """
        Radius of a provably empty sphere around x.
        args:
            params: The parameters of the implicit surface function.
            x (jnp.ndarray)(dim,): Center of the sphere
            reach (jnp.ndarray)(,): Radius within which the field is bounded
        Returns:
            residual (jnp.ndarray)(,): f(x) − level_set
            radius (jnp.ndarray)(,): radius of the empty sphere. Zero means undecided.
            clear (jnp.ndarray)(,): bool. True iff the bound rules out a surface within the reach.
        """
        raise NotImplementedError("This method should be implemented by subclasses.")
    
    def classify_box(self, params: Any, lower: jnp.ndarray, upper: jnp.ndarray) -> jnp.ndarray:
        """
        Three-valued sign of (f - level_set) over the axis-aligned box [lower, upper].
        Returns int8 in {-1, 0, +1}: -1 strictly below, +1 strictly above, 0 unknown.

        Default: reduce to empty_sphere over the circumscribed sphere of the box. Conservative,
        but correct. Subclasses with a tighter native AABB bound should override.
        """
        center = 0.5 * (lower + upper)
        half_diag = 0.5 * jnp.linalg.norm(upper - lower)
        # Backends such as jnpbounded clamp the radius to the reach, so query a
        # reach slightly larger than the circumscribed sphere. The radius must then
        # strictly exceed half_diag with a margin, so a plane clipping a corner
        # cannot be falsely certified.
        margin = 1e-6
        fn_val, radius, _ = self.empty_sphere(params, center, half_diag * (1.0 + 2.0 * margin))
        sign = jnp.sign(fn_val).astype(jnp.int8)
        classified = radius > half_diag * (1.0 + margin)
        return jnp.where(classified, sign, jnp.int8(0))


    @optional_query
    def box_bounds(self, params: Any, lower: jnp.ndarray, upper: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray]:
        """
        Provably-valid (lo, hi) interval of f over the axis-aligned box [lower, upper].
        Strictly more informative than classify_box; not every surface family supports it.
        Default: NotImplementedError; surfaces with native interval bounds override.
        """
        raise NotImplementedError(f"{type(self).__name__} does not implement box_bounds.")


    def classify_subcubes(self,
                          params: Any,
                          parent_lower: jnp.ndarray,
                          parent_upper: jnp.ndarray,
                          sub_lowers: jnp.ndarray,
                          sub_uppers: jnp.ndarray) -> jnp.ndarray:
        """
        Classify N axis-aligned sub-boxes inside the parent box [parent_lower, parent_upper].

        Args:
            parent_lower, parent_upper:    (3,) parent AABB
            sub_lowers, sub_uppers:        (N, 3) sub-box AABBs (must lie inside parent)

        Returns:
            (N,) int8 in {-1, 0, +1} — same convention as classify_box.

        Default: independent classify_box on each sub-box (N forward passes).
        Surfaces backed by a local model (e.g. autobound polynomial) should override and
        compute one parent-level model, then evaluate it over each sub-box. That collapses
        N forward passes to one.
        """
        return jax.vmap(lambda lo, hi: self.classify_box(params, lo, hi))(sub_lowers, sub_uppers)

    @optional_query
    def classify_affine_subcubes(self, params, parent_lower, parent_upper, sub_lowers, sub_uppers):
        """
        `classify_subcubes` with signs shared by one family of affine functions.

        Optional capability. At every point of the parent box, some member of the
        family equals f. A nonzero sign holds for every member over that sub-box.
        """
        raise NotImplementedError(f"{type(self).__name__} does not support affine box signs")


    @optional_query
    def make_local_jet(self, order):
        """Build a (params, point) -> LocalJet query, checking support up front.

        Order 1 supplies the signed residual and gradient, with Hessian None.
        Order 2 also supplies the spatial Hessian. Neither assumes a zero residual.
        """
        raise NotImplementedError(f"{type(self).__name__} does not implement make_local_jet")

    @optional_query
    def check_triangle(self, params, vertices, epsilon):
        """True proves a zero within epsilon along every triangle normal segment.

        The triangle has three 3D vertices. False means undecided. This checks
        distance from the triangle to the surface only, without counting roots.
        """
        raise NotImplementedError(f"{type(self).__name__} does not implement check_triangle")

    @abc.abstractmethod
    def ray_step(self, params: jnp.ndarray, ray_origin: jnp.ndarray,
                 ray_direction: jnp.ndarray, reach: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """
        Safe step from the current position along the ray.
        args:
            params: The parameters of the implicit surface function.
            ray_origin (jnp.ndarray)(dim,): The current position on the ray
            ray_direction (jnp.ndarray)(dim,): Unit direction
            reach (jnp.ndarray)(,): Length of the segment on which the field is bounded
        Returns:
            residual (jnp.ndarray)(,): f(ray_origin) − level_set
            distance (jnp.ndarray)(,): distance to advance without passing a surface
            clear (jnp.ndarray)(,): bool. True iff the bound rules out a surface within the reach.
        """
        raise NotImplementedError("This method should be implemented by subclasses.")

    def ray_step_with_grad(self, params: Any, ray_origin: jnp.ndarray,
                           ray_direction: jnp.ndarray, reach: jnp.ndarray) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """
        Same as `ray_step` but also returns ∇f(ray_origin) — shape (dim,).
        Default: call `ray_step`, then `jax.grad(self.__call__)`. Subclasses with a
        cheaper grad path override this to avoid the extra autograd pass.
        `RayQuery` picks this method at construction only when the chosen termination criterion declares `needs_grad = True`.
        """
        residual, distance, clear = self.ray_step(params, ray_origin, ray_direction, reach)
        grad = self.spatial_derivative(params, ray_origin)
        return residual, distance, clear, grad

    def parameter_derivative(self, params: Any, x: jnp.ndarray) -> jnp.ndarray:
        """
        Compute the derivative of the implicit surface function with respect to its parameters at point x.
        """
        return jax.grad(self.__call__, argnums=0)(params, x)


    def spatial_derivative(self, params: Any, x: jnp.ndarray) -> jnp.ndarray:
        """
        Compute the spatial derivative of the implicit surface function at point x.
        """
        return jax.grad(self.__call__, argnums=1)(params, x)
    

    def normal_at(self, params: Any, x: jnp.ndarray) -> jnp.ndarray:
        """
        Compute the normal vector at point x on the implicit surface.
        """
        grad = self.spatial_derivative(params, x)
        norm = safe_norm(grad, ord=2)
        return grad / norm
    

    def normal_surface_velocity(self, params: Any, x: jnp.ndarray) -> jnp.ndarray:
        """
        Compute the normal surface velocity at point x on the implicit surface gamma(t, x).
        V_n(x) = - (del_gamma/del_t) / || del_gamma/del_x ||
        """
        spatial_grad = self.spatial_derivative(params, x)
        parameter_grad = self.parameter_derivative(params, x)
        return jax.tree.map(lambda del_gamma_del_t: (-1.0) * del_gamma_del_t / safe_norm(spatial_grad, ord=2), parameter_grad)


    def surface_velocity_normal(self, params: Any, x: jnp.ndarray, normal: jnp.ndarray) -> Any:
        """normal_surface_velocity with the call signature shared with explicit
        surfaces. `normal` is unused on implicit surfaces (the implicit form
        uses ∇f directly).
        """
        return self.normal_surface_velocity(params, x)


    def dirichlet_boundary_differential(self, params: jnp.ndarray,  x: jnp.ndarray, g: Callable[[jnp.ndarray], jnp.ndarray]) -> jnp.ndarray:
        """
        Compute the differential of the Dirichlet boundary condition g at point x.
        
        Args:
            params (jnp.ndarray): The parameters of the implicit surface function.
            x (jnp.ndarray): The point at which to compute the differential.
            g (Callable): The Dirichlet boundary condition function.
        Returns:
            differential (jnp.ndarray): The differential of g at point x.
        """
        V_n = self.normal_surface_velocity(params, x)
        normal_vec = self.normal_at(params, x)
        del_g_del_n = jax.jvp(g, (x,), (normal_vec,))[1] # del g / del n normal derivative of g
        return jax.tree.map(lambda V_n_i: del_g_del_n * V_n_i, V_n)
