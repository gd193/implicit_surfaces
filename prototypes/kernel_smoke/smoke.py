"""Run the smoke scene with the separate first-ball integral and paired continuations."""
import argparse

import jax
import jax.numpy as jnp

from examples.fluids.d3.grid import sample_vector_grid
from examples.fluids.d3.vorticity.smoke import add_options, run_scene
from prototypes.kernel_smoke.dirichlet import make_dirichlet_gradient_solve


def sample_vector_grid_nested(field, x, lower, spacing):
    """Clamped trilinear sampling with seven nested vector interpolations."""
    index = (x-jnp.asarray(lower, x.dtype))/jnp.asarray(spacing, x.dtype)
    base = jnp.floor(index).astype(jnp.int32)
    fraction = index-base.astype(index.dtype)
    low = [jnp.clip(base[a], 0, field.shape[a]-1) for a in range(3)]
    high = [jnp.clip(base[a]+1, 0, field.shape[a]-1) for a in range(3)]
    flat = field.reshape((-1, field.shape[-1]))

    def at(i, j, k):
        return flat.at[(i*field.shape[1]+j)*field.shape[2]+k].get(
            mode='promise_in_bounds', wrap_negative_indices=False)

    def mix(a, b, t):
        return (1-t)*a+t*b

    def along_z(i, j):
        return mix(at(i, j, low[2]), at(i, j, high[2]), fraction[2])

    def along_y(i):
        return mix(along_z(i, low[1]), along_z(i, high[1]), fraction[1])

    return mix(along_y(low[0]), along_y(high[0]), fraction[0])


@jax.jit
def prepare_local_source(params):
    """Break aligned grid pitches for local gathers; retain clamped values.

    Edge replication preserves the existing interpolant, including exterior
    queries. Only the local integral uses this layout; walker fields stay dense.
    Four extra rows/columns give cheaper generated address arithmetic on the
    profiled 64 cubed scene; this is a layout choice, not extra fluid cells.
    """
    field = jnp.pad(params['omega'], ((0, 0), (0, 4), (0, 4), (0, 0)), mode='edge')
    return dict(params, omega=field)


def make_kernel_gradient(empty_sphere, boundary, lower, spacing, *, eps, max_steps, truncate,
                         paired, gradient_source_samples, control_fn):
    if not (paired and truncate) or control_fn is not None:
        raise ValueError("kernel smoke requires paired, truncated walks without a control variate")
    lower, spacing = tuple(lower), tuple(spacing)

    def source(params, x):
        return sample_vector_grid(params["omega"], x, lower, spacing)

    def local_source(params, x):
        return sample_vector_grid_nested(params["omega"], x, lower, spacing)

    def cuda(params, points, radii, key, *, pairs):
        from prototypes.kernel_smoke.warp_local import grid_local_gradient
        return grid_local_gradient(params["omega"], points, radii, key, lower=lower,
                                   spacing=spacing, pairs=pairs, draws=gradient_source_samples)

    return make_dirichlet_gradient_solve(
        empty_sphere, boundary, source, dim=3, eps=eps, max_steps=max_steps,
        source_takes_params=True, gradient_source_samples=gradient_source_samples,
        prepare_local_source=prepare_local_source, local_source=local_source,
        local_gradient_cuda=cuda if jax.default_backend() == "gpu" else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    add_options(parser)
    run_scene(parser.parse_args(), parser, make_gradient=make_kernel_gradient, name_suffix="kernel_smoke")
