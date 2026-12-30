"""Implicit surfaces bounded by affine or interval arithmetic.

The baseline of Sharp and Jacobson, "Spelunking the Deep" (2022), for Taylor
enclosures. The bounds do not account for floating-point rounding.
"""
from typing import Literal

import jax.numpy as jnp

from surfaces.step_policy import grow_shrink

from .affine_arithmetic import Affine, propagate
from .base import ImplicitSurface


class affineImplicit(ImplicitSurface):
    """
    Implicit surface whose queries are bounded by affine arithmetic.

    The queries follow the paper: a range bound either proves one sign over the
    whole region or decides nothing. `surfaces.implicit.affine_arithmetic` bounds
    the field and raises NotImplementedError for an operation without a rule.
    Its `register_activation` adds activations.
    """

    step_policy = staticmethod(grow_shrink())  # growth 1.5 and shrinkage 0.5, as in the paper

    def __init__(self, *, arithmetic: Literal["interval", "affine_fixed", "affine_full"], **kwargs):
        """
        Args:
            arithmetic: `"affine_full"` keeps the error of every nonlinearity as a
                symbol, which the paper uses for spatial queries. `"affine_fixed"`
                keeps only the symbols of the input region, which it uses for rays.
                `"interval"` keeps none.
        """
        super().__init__(**kwargs)
        if arithmetic not in ("interval", "affine_fixed", "affine_full"):
            raise ValueError('arithmetic must be "interval", "affine_fixed" or "affine_full"')
        self.arithmetic = arithmetic

    def _bound(self, params, center, vectors):
        """Affine form of f - level_set over center + sum_i symbol_i * vectors[i]."""
        terms, error = vectors, jnp.zeros_like(center)
        if self.arithmetic == "interval":
            terms, error = vectors[:0], jnp.sum(jnp.abs(vectors), axis=0)
        return propagate(self.signed_value, params, Affine(center, terms, error),
                         keep_errors=self.arithmetic == "affine_full")

    @staticmethod
    def _sign(value, radius):
        return jnp.where(jnp.abs(value) > radius, jnp.sign(value), 0).astype(jnp.int8)

    def box_bounds(self, params, lower, upper):
        """Bounds of f over the box, from its own affine form."""
        center = 0.5 * (lower + upper)
        form = self._bound(params, center, jnp.diag(upper - center))
        return form.base - form.radius + self.level_set, form.base + form.radius + self.level_set

    def classify_box(self, params, lower, upper):
        center = 0.5 * (lower + upper)
        form = self._bound(params, center, jnp.diag(upper - center))
        return self._sign(form.base, form.radius)

    def classify_affine_subcubes(self, params, parent_lower, parent_upper, sub_lowers, sub_uppers):
        """Restrict the coordinate symbols of the parent's affine form to each sub-box."""
        center = 0.5 * (parent_lower + parent_upper)
        half = parent_upper - center
        form = self._bound(params, center, jnp.diag(half))
        kept = 0 if self.arithmetic == "interval" else self.dim
        slopes = jnp.zeros(self.dim).at[:kept].set(form.terms[:kept])
        rest = jnp.sum(jnp.abs(form.terms[kept:])) + form.error
        middle = (0.5 * (sub_lowers + sub_uppers) - center) / half
        extent = 0.5 * (sub_uppers - sub_lowers) / half
        return self._sign(form.base + middle @ slopes, extent @ jnp.abs(slopes) + rest)

    def ray_step(self, params, ray_origin, ray_direction, reach):
        """The segment if its bound proves one sign, and otherwise nothing."""
        half = 0.5 * reach * ray_direction
        form = self._bound(params, ray_origin + half, half[None])
        clear = jnp.abs(form.base) > form.radius
        # The paper steps 0.98 of the reach to absorb rounding.
        return self.signed_value(params, ray_origin), jnp.where(clear, 0.98 * reach, 0), clear

    def empty_sphere(self, params, x, reach):
        """The ball inscribed in a box if the box has one sign, and otherwise nothing."""
        form = self._bound(params, x, reach * jnp.eye(self.dim, dtype=x.dtype))
        clear = jnp.abs(form.base) > form.radius
        return self.signed_value(params, x), jnp.where(clear, reach, 0), clear
