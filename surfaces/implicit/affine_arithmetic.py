"""Affine arithmetic on JAX functions, with one linear rule per activation.

Implements the range analysis of Sharp and Jacobson, "Spelunking the Deep"
(2022). As published, the bounds hold in exact arithmetic and do not account
for floating-point rounding.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.extend.core import ClosedJaxpr, Literal


class Affine(NamedTuple):
    """base + sum_i symbol_i * terms[i] ± error, with every symbol in [-1, 1]."""
    base: jax.Array
    terms: jax.Array  # (number of symbols, *base.shape)
    error: jax.Array  # nonnegative, independent for each entry

    @property
    def radius(self):
        return jnp.sum(jnp.abs(self.terms), axis=0) + self.error


def _pad(terms, count):
    return jnp.pad(terms, [(0, count - len(terms))] + [(0, 0)] * (terms.ndim - 1))


# Rules by the name of the traced operation, each with the function it bounds.
_RULES = {}


def _operation(eqn):
    """Name of an equation, and its body if it is a call."""
    call = eqn.params.get("jaxpr", eqn.params.get("call_jaxpr"))
    if call is None:
        return eqn.primitive.name, None
    return eqn.params.get("name", eqn.primitive.name), call if hasattr(call, "jaxpr") else ClosedJaxpr(call, [])


def register_activation(f, rule):
    """Bound the elementwise function f by a line wherever a field uses it.

    rule(lower, upper) returns (slope, low, high), elementwise, such that
    low <= f(x) - slope * x <= high for every x in [lower, upper]. Any slope is
    valid and good ones make high - low small. `line_rule` and `convex_rule`
    build rules from a slope and its critical points.

    f must trace to one operation, like the functions of jax.nn. Wrap others in
    jax.jit and use the wrapped function in the field.
    """
    equations = jax.make_jaxpr(f)(jnp.zeros(())).eqns
    if len(equations) != 1:
        raise ValueError("f must trace to one operation. Wrap it in jax.jit")
    _RULES.setdefault(_operation(equations[0])[0], []).append((f, rule))


def line_rule(f, slope, critical):
    """Rule with the given slope(lower, upper).

    critical(slope, lower, upper) lists every point where f' can equal the slope.
    Points outside the range are clipped to it.
    """
    def rule(lower, upper):
        s = slope(lower, upper)
        points = jnp.stack([lower, upper, *(jnp.clip(p, lower, upper) for p in critical(s, lower, upper))])
        residuals = f(points) - s * points
        return s, residuals.min(axis=0), residuals.max(axis=0)
    return rule


def secant(f, derivative):
    """Slope between the ends of the range, which is optimal for convex f."""
    def slope(lower, upper):
        width = upper - lower
        return jnp.where(width > 0, (f(upper) - f(lower)) / jnp.where(width > 0, width, 1), derivative(lower))
    return slope


def convex_rule(f, derivative, inverse):
    """Optimal rule for convex f. inverse(slope) is where the derivative equals slope."""
    chord = secant(f, derivative)
    return line_rule(f, lambda lower, upper: jnp.clip(chord(lower, upper), derivative(lower), derivative(upper)),
                     lambda slope, lower, upper: [inverse(slope)])


def _logit(y):
    return jnp.log(y) - jnp.log1p(-y)


def _sigmoid_points(slope, lower, upper):
    root = jnp.sqrt(1 - 4 * slope)
    return [_logit((1 + root) / 2), -_logit((1 + root) / 2)]


def _tanh_points(slope, lower, upper):
    point = jnp.arctanh(jnp.sqrt(1 - slope))
    return [point, -point]


def _sin_slope(lower, upper):
    """The middle of the derivative's range, as in the paper's implementation."""
    def contains(phase):
        return jnp.ceil((lower - phase) / (2 * jnp.pi)) * 2 * jnp.pi + phase <= upper
    ends = jnp.cos(lower), jnp.cos(upper)
    return (jnp.where(contains(0.), 1, jnp.maximum(*ends)) + jnp.where(contains(jnp.pi), -1, jnp.minimum(*ends))) / 2


def _sin_points(slope, lower, upper):
    """The first and last critical points of each family in the range."""
    angle, turn = jnp.arccos(jnp.clip(slope, -1, 1)), 2 * jnp.pi
    return [side((end - phase) / turn) * turn + phase for phase in (angle, -angle)
            for side, end in ((jnp.ceil, lower), (jnp.floor, upper))]


def _clipped_secant(f, derivative, steepest):
    chord = secant(f, derivative)
    return lambda lower, upper: jnp.clip(chord(lower, upper), 0, steepest)


_square = convex_rule(jnp.square, lambda x: 2 * x, lambda slope: slope / 2)
for _f, _rule in (
    (jax.nn.relu, convex_rule(jax.nn.relu, lambda x: (x > 0).astype(x.dtype), jnp.zeros_like)),
    (jax.nn.elu, convex_rule(jax.nn.elu, lambda x: jnp.exp(jnp.minimum(x, 0)), jnp.log)),
    (jax.nn.softplus, convex_rule(jax.nn.softplus, jax.nn.sigmoid, _logit)),
    (jnp.abs, convex_rule(jnp.abs, jnp.sign, jnp.zeros_like)),
    (jnp.square, _square),
    (lambda x: x**2, _square),
    (jax.nn.sigmoid, line_rule(jax.nn.sigmoid, _clipped_secant(
        jax.nn.sigmoid, lambda x: jax.nn.sigmoid(x) * jax.nn.sigmoid(-x), .25), _sigmoid_points)),
    (jnp.tanh, line_rule(jnp.tanh, _clipped_secant(jnp.tanh, lambda x: 1 - jnp.tanh(x)**2, 1), _tanh_points)),
    (jnp.sin, line_rule(jnp.sin, _sin_slope, _sin_points)),
):
    register_activation(_f, _rule)


def _find_rule(name, apply, inputs):
    """Match by values as well, since a name does not fix parameters or user functions."""
    position = [i for i, v in enumerate(inputs) if isinstance(v, Affine)]
    if name not in _RULES or len(position) != 1 or any(isinstance(v, jax.core.Tracer) for v in inputs):
        return None
    base = inputs[position[0]].base
    with jax.ensure_compile_time_eval():
        probe = jnp.linspace(-4, 4, base.size + 8, dtype=base.dtype)
        probes = [probe[start:start + base.size].reshape(base.shape) for start in range(9)]
        values = [apply(*(p if isinstance(v, Affine) else v for v in inputs)) for p in probes]
        for f, rule in _RULES[name]:
            if all(len(out) == 1 and out[0].shape == base.shape and jnp.allclose(out[0], f(p), equal_nan=True)
                   for out, p in zip(values, probes)):
                return rule
    return None


# Linear in the first operand, with nonnegative weights.
_RESHAPING = {"reshape", "squeeze", "broadcast_in_dim", "transpose", "slice", "dynamic_slice", "gather",
              "convert_element_type", "copy", "reduce_sum"}


class _Propagation:
    """One forward pass of affine arithmetic through a traced function."""

    def __init__(self, symbols, keep_errors):
        self.symbols = symbols  # symbols are numbered globally, so branches never share one
        self.keep_errors = keep_errors

    def with_error(self, x, error):
        """Add an independent error, as new symbols or in the error term."""
        if not self.keep_errors:
            return x._replace(error=x.error + error)
        fresh = jnp.diag(error.reshape(-1)).reshape(error.size, *error.shape)
        terms = jnp.concatenate((_pad(x.terms, self.symbols), fresh))
        self.symbols += error.size
        return x._replace(terms=terms)

    def nonlinear(self, rule, x):
        slope, low, high = rule(x.base - x.radius, x.base + x.radius)
        line = Affine(slope * x.base + (low + high) / 2, slope * x.terms, jnp.abs(slope) * x.error)
        return self.with_error(line, (high - low) / 2)

    def multiply(self, x, y):
        rows = max(len(x.terms), len(y.terms))
        product = Affine(x.base * y.base, x.base * _pad(y.terms, rows) + y.base * _pad(x.terms, rows),
                         jnp.abs(x.base) * y.error + jnp.abs(y.base) * x.error)
        return self.with_error(product, x.radius * y.radius)

    def linear(self, x, apply, magnitude=None):
        return Affine(apply(x.base), jax.vmap(apply)(x.terms), (magnitude or apply)(x.error))

    def equation(self, eqn, inputs):
        def apply(*values):
            if call is not None:
                return self.run(call.jaxpr, call.consts, values)
            out = eqn.primitive.bind(*values, **eqn.params)
            return list(out) if eqn.primitive.multiple_results else [out]

        name, call = _operation(eqn)
        affine = [isinstance(v, Affine) for v in inputs]
        if not any(affine):
            return apply(*inputs)
        rule = _find_rule(name, apply, inputs)
        if rule is not None:
            return [self.nonlinear(rule, inputs[affine.index(True)])]
        if call is not None:
            return apply(*inputs)

        def bind(*values):
            return apply(*values)[0]
        shape = eqn.outvars[0].aval.shape
        first, *rest = inputs
        if name in _RESHAPING and affine[0] and not any(affine[1:]):
            return [self.linear(first, lambda v: bind(v, *rest))]
        if name == "neg":
            return [Affine(-first.base, -first.terms, first.error)]
        if name == "dot_general" and sum(affine) == 1:
            i = affine.index(True)
            weight = inputs[1 - i]

            def contract(v, w):
                return bind(v, w) if i == 0 else bind(w, v)
            return [self.linear(inputs[i], lambda v: contract(v, weight), lambda v: contract(v, jnp.abs(weight)))]
        if name in ("add", "sub", "mul", "div") and all(v.base.shape == shape for v in inputs if isinstance(v, Affine)):
            if all(affine) and name == "mul":
                return [self.multiply(*inputs)]
            if name == "mul" or (name == "div" and affine == [True, False]):
                x = inputs[affine.index(True)]
                factor = inputs[affine.index(False)]
                factor = factor if name == "mul" else 1 / factor
                return [Affine(x.base * factor, x.terms * factor, x.error * jnp.abs(factor))]
            if name in ("add", "sub"):
                x, y = (v if isinstance(v, Affine) else
                        Affine(v, jnp.zeros((0, *shape)), jnp.zeros(shape)) for v in inputs)
                rows, sign = max(len(x.terms), len(y.terms)), 1 if name == "add" else -1
                return [Affine(x.base + sign * y.base, _pad(x.terms, rows) + sign * _pad(y.terms, rows),
                               x.error + y.error)]
        raise NotImplementedError(f"affine arithmetic has no rule for {name}. "
                                  "Add activations with register_activation.")

    def run(self, jaxpr, consts, args):
        values = dict(zip([*jaxpr.constvars, *jaxpr.invars], [*consts, *args], strict=True))

        def read(v):
            return v.val if isinstance(v, Literal) else values[v]
        for eqn in jaxpr.eqns:
            values.update(zip(eqn.outvars, self.equation(eqn, [read(v) for v in eqn.invars]), strict=True))
        return [read(v) for v in jaxpr.outvars]


def propagate(fn, params, x, *, keep_errors):
    """Affine form of fn(params, x) for an affine x and ordinary params.

    keep_errors adds the error of every nonlinearity as new symbols after those
    of x. Otherwise it joins the error term.
    """
    closed = jax.make_jaxpr(fn)(params, x.base)
    out, = _Propagation(len(x.terms), keep_errors).run(closed.jaxpr, closed.consts, [*jax.tree.leaves(params), x])
    if not isinstance(out, Affine):  # fn does not depend on x
        out = Affine(out, jnp.zeros((0, *out.shape)), jnp.zeros(out.shape))
    return out._replace(terms=_pad(out.terms, max(len(x.terms), len(out.terms))))
