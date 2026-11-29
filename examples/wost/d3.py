"""Poisson equation on a 3D spherical shell with a reflecting outer boundary."""
from examples.wost.radial import run


def truth(r, a, b):
    """Radial solution of -Δu = 1 with u(a) = 0 and u'(b) = 0."""
    return (a*a - r*r)/6 + (b**3/3)*(1/a - 1/r)


if __name__ == "__main__":
    run(3, "shell", "3D spherical shell with a reflecting outer boundary", truth)
