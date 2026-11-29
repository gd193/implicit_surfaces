"""Sample the circumference of a circle or a custom implicit curve."""
from functools import partial

from examples.geometry import sphere
from examples.sampling.common import run


if __name__ == "__main__":
    run(2, "circle", partial(sphere, dim=2, radius=0.7))
