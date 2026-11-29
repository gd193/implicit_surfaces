"""Poisson equation on a 2D annulus with a reflecting outer boundary."""
import numpy as np

from examples.wost.radial import run


def truth(r, a, b):
    """Radial solution of -Δu = 1 with u(a) = 0 and u'(b) = 0."""
    return (a*a - r*r)/4 + (b*b/2)*np.log(r/a)


if __name__ == "__main__":
    run(2, "annulus", "2D annulus with a reflecting outer boundary", truth)
