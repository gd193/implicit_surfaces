"""Clamped trilinear interpolation for grid-backed fields."""
from itertools import product

import jax.numpy as jnp


def sample_vector_grid(field, x, lower, spacing):
    """Sample all channels with the same cell-centered, clamped interpolant."""
    index = (x-jnp.asarray(lower, x.dtype))/jnp.asarray(spacing, x.dtype)
    base = jnp.floor(index).astype(jnp.int32)
    fraction = index-base.astype(index.dtype)
    flat = field.reshape((-1, field.shape[-1]))
    total = jnp.zeros(field.shape[-1], field.dtype)
    # Scalar flat indices fuse into the gathers. Building separate N-by-3
    # corner index arrays through map_coordinates adds kernels to every walk.
    for a, b, c in product((0, 1), repeat=3):
        i = jnp.clip(base[0]+a, 0, field.shape[0]-1)
        j = jnp.clip(base[1]+b, 0, field.shape[1]-1)
        k = jnp.clip(base[2]+c, 0, field.shape[2]-1)
        weight = ((fraction[0] if a else 1-fraction[0])
                  *(fraction[1] if b else 1-fraction[1])
                  *(fraction[2] if c else 1-fraction[2]))
        total = total+weight*flat[(i*field.shape[1]+j)*field.shape[2]+k]
    return total
