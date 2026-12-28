"""Rules for the next query reach, `policy(reach, distance, clear) -> next reach`.

Surfaces only bound the field within the reach they are given. A policy decides
how far the next query looks, so a poor choice costs steps but never safety.
"""
import math

import jax.numpy as jnp


def fixed_reach(reach, distance, clear):
    """Keep the reach, for distances that are exact or do not depend on it."""
    return reach


def grow_shrink(grow=1.5, shrink=0.5, *, minimum=5e-7, maximum=math.inf):
    """Grow after a clear reach and shrink after a possible crossing.

    Suits local bounds, which tighten as the reach shrinks. An undecided query
    makes no progress, so the shrinking also resolves stalls.
    """
    if not (grow >= 1 and 0 < shrink < 1 and 0 < minimum <= maximum):
        raise ValueError("grow_shrink needs grow >= 1, 0 < shrink < 1 and 0 < minimum <= maximum")

    def policy(reach, distance, clear):
        return jnp.clip(reach * jnp.where(clear, grow, shrink), minimum, maximum)

    return policy
