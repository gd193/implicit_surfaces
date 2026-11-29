"""Sample a torus or a custom implicit surface."""
from examples.geometry import torus
from examples.sampling.common import run


if __name__ == "__main__":
    run(3, "torus", torus)
