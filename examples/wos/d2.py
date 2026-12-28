"""Run a 2D Walk on Spheres example with python -m examples.wos.d2."""
import argparse

from examples import geometry, walker_problem
from utils.factories import add_factory, check_surface, factory_value, geometry_name

import jax
import jax.numpy as jnp
import numpy as np

from examples.wos.common import compare_panels, grid2d, plot, plot_bc, solve
from surfaces.implicit.lipschitz import sdfImplicit
from surfaces.implicit.primitives import bbox_sdf, sphere_sdf, star2d_sdf


def scene_poisson_square(args):
    box_params = {"min_corner": -jnp.ones(2), "max_corner": jnp.ones(2)}
    square, params = check_surface(factory_value(args, "surface", lambda: (sdfImplicit(fn=bbox_sdf, dim=2), box_params)),
                                   2, "signed_value", "empty_sphere", "step_policy")
    g = lambda x: jnp.asarray(0., x.dtype)
    f = lambda x: jnp.asarray(1., x.dtype)

    if args.surface:
        return walker_problem.solve_problem(2, geometry_name(args, "surface", "poisson"), 128, 256,
                                            mixed=False, surface=(square, params), boundary=g, source=f,
                                            lower=(-1.05,)*2, upper=(1.05,)*2)

    def series(x, y, terms=40):
        u = (1. - x ** 2) / 2.
        for k in range(1, 2 * terms, 2):
            u -= (16. / np.pi ** 3 * np.sin(k * np.pi * (1. + x) / 2.) / (k ** 3 * np.sinh(k * np.pi))
                  * (np.sinh(k * np.pi * (1. + y) / 2.) + np.sinh(k * np.pi * (1. - y) / 2.)))
        return u

    n, lo, hi = 128, (-1.05, -1.05), (1.05, 1.05)
    points, (X, Y) = grid2d(lo, hi, n)
    u, seconds = solve(square, g, points, source=f, params=params, n_walks=256)
    p = np.asarray(points, np.float64)
    panels, _ = compare_panels("poisson_2d_square", u, series(p[:, 0], p[:, 1]), n,
                               "exact (Fourier series)", cmap="inferno")
    extent = (lo[0], hi[0], lo[1], hi[1])
    outline = (X, Y, np.maximum(np.abs(X), np.abs(Y)) - 1.)
    plot("poisson_2d_square", panels, extent, f"Poisson -Δu = 1, square, 256 walks/pt, {seconds:.2f}s", outline)
    plot_bc("poisson_2d_square", bbox_sdf, g, extent, params=params, source=f,
            info=["Poisson: -Δu = f in [-1, 1]²", "f = 1 (uniform heating)",
                  "Dirichlet: u = g = 0 on the walls"])


def scene_mixed_star(args):
    from boundaryConditions import (
        BoundaryConditions,
        BoundaryKind,
        FunctionBoundaryData,
        VoxelTreePartition,
    )

    star_params = {"center": jnp.zeros(2), "radius": jnp.asarray(0.95), "m": jnp.asarray(2.6)}
    star, params = check_surface(factory_value(args, "surface", lambda: (sdfImplicit(fn=star2d_sdf, dim=2), star_params)),
                                 2, "signed_value", "empty_sphere", "step_policy")
    lo, hi, cells = (-1., -1.), (1., 1.), 256
    c = (np.arange(cells) + .5) / cells * 2. - 1.
    CX, CY = np.meshgrid(c, c, indexing="ij")
    angle = np.degrees(np.arctan2(CY, CX)) - 90. + 36.
    labels = (np.floor(np.mod(angle, 360.) / 72.)).astype(np.int32)
    partition = VoxelTreePartition.from_grid(labels, lo, hi)
    values = {"v": jnp.array([1., -1., .5, -.5, 0.])}
    data = FunctionBoundaryData([BoundaryKind.DIRICHLET] * 5, lambda p, r, x, n: p["v"][r])
    g = BoundaryConditions(partition, data).dirichlet_fn(None, values)

    if args.surface:
        return walker_problem.solve_problem(2, geometry_name(args, "surface", "mixed_regions"), 160, 512,
                                            mixed=False, surface=(star, params), boundary=g,
                                            source=lambda x: jnp.zeros((), x.dtype), lower=(-1.02,)*2, upper=(1.02,)*2)
    n = 160
    points, (X, Y) = grid2d((-1.02, -1.02), (1.02, 1.02), n)
    u, seconds = solve(star, g, points, params=params, n_walks=512)
    sdf = np.asarray(jax.vmap(lambda q: star2d_sdf(params, q))(points)).reshape(n, n)
    extent = (-1.02, 1.02, -1.02, 1.02)
    plot("mixed_regions_star", [
        {"title": "WoS estimate", "image": u.reshape(n, n), "cmap": "coolwarm"},
    ], extent, f"Star, per-arm Dirichlet values, 512 walks/pt, {seconds:.2f}s", (X, Y, sdf))
    tips = [(0.6 * np.cos(np.radians(90 + 72 * k)), 0.6 * np.sin(np.radians(90 + 72 * k))) for k in range(5)]
    plot_bc("mixed_regions_star", star2d_sdf, g, extent, params=params, cmap="coolwarm",
            labels=[(tip, f"region {k}\ng = {v:g}") for k, (tip, v) in
                    enumerate(zip(tips, np.asarray(values["v"]).tolist()))],
            info=["Laplace: -Δu = 0 in a 5-point star", "Dirichlet: u = g, constant per arm",
                  "regions: VoxelTreePartition (sectors)", "values: FunctionBoundaryData gather"])


def scene_two_wires(args):
    R, rw, I, mu0 = 4., 1., 1., 1.
    a1, a2 = np.array([-2., 0.]), np.array([2., 0.])
    j = I / (np.pi * rw ** 2)
    domain, params = check_surface(factory_value(args, "surface", lambda: geometry.sphere(2, R)),
                                   2, "signed_value", "empty_sphere", "step_policy")
    g = lambda x: jnp.asarray(0., x.dtype)

    def source(x):
        in1 = jnp.linalg.norm(x - a1) <= rw
        in2 = jnp.linalg.norm(x - a2) <= rw
        return jnp.where(in1, mu0 * j, jnp.where(in2, -mu0 * j, 0.)).astype(x.dtype)

    if args.surface:
        return walker_problem.solve_problem(2, geometry_name(args, "surface", "two_wires"), 96, 8192,
                                            mixed=False, surface=(domain, params), boundary=g, source=source,
                                            lower=(-1.02*R,)*2, upper=(1.02*R,)*2, eps=1e-2)

    def wire(r):
        return np.where(r >= rw, -np.log(r) / (2 * np.pi),
                        -np.log(rw) / (2 * np.pi) + (1. - r ** 2 / rw ** 2) / (4 * np.pi))

    def exact_A(p):
        d = lambda a: np.linalg.norm(p - a, axis=1)
        image = lambda a: R ** 2 * a / np.dot(a, a)
        return mu0 * I * (wire(d(a1)) - wire(d(a2))
                          + (np.log(d(image(a1))) - np.log(d(image(a2)))) / (2 * np.pi))

    n, half = 96, 1.02 * R
    lo, hi = (-half, -half), (half, half)
    points, (X, Y) = grid2d(lo, hi, n)
    A, seconds = solve(domain, g, points, source=source, params=params, n_walks=8192, eps=1e-2)
    exact = exact_A(np.asarray(points, np.float64))
    dy, dx = np.gradient(exact.reshape(n, n), Y[:, 0], X[0])
    panels, _ = compare_panels("two_wires", A, exact, n, "exact A_z, field lines of B", cmap="RdBu_r",
                               exact_extra={"streams": (X, Y, dy, -dx)})
    extent = (lo[0], hi[0], lo[1], hi[1])
    wires = (X, Y, np.minimum(np.hypot(X - a1[0], Y), np.hypot(X - a2[0], Y)) - rw)
    plot("two_wires", panels, extent, f"Two wires, grounded disk R={R:g}, 8192 walks/pt, {seconds:.2f}s", wires)
    plot_bc("two_wires", sphere_sdf, g, extent, params=params, source=source,
            labels=[(tuple(a1 + [0., 1.6]), "+I"), (tuple(a2 + [0., 1.6]), "-I")],
            info=[f"Magnetostatics: -ΔA_z = μ0 j in a disk of radius {R:g}",
                  f"j = ±I / (π rw²) in wires of radius {rw:g} at x = ±2",
                  "Dirichlet: A_z = g = 0 on the circle (grounded)"])


SCENES = {
    "poisson_square": scene_poisson_square,
    "mixed_star": scene_mixed_star,
    "two_wires": scene_two_wires,
}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    scenes = parser.add_subparsers(dest="experiment", required=True)
    custom = scenes.add_parser("custom", help="solve a user-defined Poisson problem")
    walker_problem.add_options(custom, mixed=False)
    for name in SCENES:
        add_factory(scenes.add_parser(name), "surface")
    args = parser.parse_args(argv)
    try:
        if args.experiment == "custom":
            return walker_problem.run(2, args)
        SCENES[args.experiment](args)
    except (ValueError, ImportError, AttributeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
