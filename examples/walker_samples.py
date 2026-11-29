"""Shared double-precision sampling for scalar benchmark fields."""
import time

import jax
import jax.numpy as jnp
import numpy as np


def sample_scalar(solver, params, points, walks, key, **boundary_options):
    """Return scalar means, termination counts and elapsed time for completed walks."""
    if not len(points):
        raise ValueError("The grid has no interior points")
    start = time.perf_counter()
    diagnostics = solver.integrate_batch(
        params,
        jnp.asarray(points, jnp.float64),
        key,
        1.0,
        walks,
        **boundary_options,
        steps_between_refill=32,
        max_active_states=32768,
        jit_buck_size=128,
        return_details=True,
    )
    sums = np.asarray(jax.block_until_ready(diagnostics.contribution_sum))[:, 0]
    counts = np.asarray(diagnostics.termination_counts).sum(axis=0)
    if not np.all(np.asarray(diagnostics.complete)):
        raise RuntimeError(
            f"Incomplete walks; termination counts={counts.tolist()}"
        )
    return sums / walks, counts, time.perf_counter() - start
