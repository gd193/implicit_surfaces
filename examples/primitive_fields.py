"""Generate scalar Poisson fields on balls, boxes and capsules."""
import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from examples.primitive_figure import render_fields
from examples.geometry import sphere
from examples.walker_samples import sample_scalar
from examples.wost import d2, d3
from sphereWalker import WoSIntegrator, WoStIntegrator
from surfaces.implicit.lipschitz import sdfImplicit
from surfaces.implicit.primitives import bbox_sdf, capsule_sdf

RESULTS = Path(__file__).resolve().parents[1] / "assets/example_results"
PRIMITIVES = ("ball", "box", "capsule")


def geometry(name, dim, scale):
    if name == "ball":
        return sphere(dim, scale)
    if name == "box":
        half = jnp.full(dim, .8 * scale)
        return sdfImplicit(fn=bbox_sdf, dim=dim), dict(min_corner=-half, max_corner=half)
    endpoint = jnp.array([.72, .25, .2][:dim]) * scale
    return sdfImplicit(fn=capsule_sdf, dim=dim), dict(a=-endpoint, b=endpoint, radius=.42 * scale)


def generate(method, dim, name, n, walks, seed, output):
    mixed = method == "wost"
    scale = .3 if mixed else .8
    surface, params = geometry(name, dim, scale)
    axis = (np.arange(n) + .5) * (2 / n) - 1
    points = np.stack(np.meshgrid(*[axis] * dim, indexing="ij"), -1)
    flat = jnp.asarray(points.reshape(-1, dim))
    sdf = np.asarray(jax.vmap(surface.signed_value, in_axes=(None, 0))(params, flat)).reshape(points.shape[:-1])
    radii = np.linalg.norm(points, axis=-1)
    eps = 2e-4
    args = (surface.empty_sphere, lambda x: jnp.zeros((), x.dtype), lambda x: jnp.ones((), x.dtype), dim)
    outer_params = None
    if mixed:
        outer, outer_params = sphere(dim, 1.)
        solver = WoStIntegrator(*args, neumann_surface=outer, eps=eps, max_steps=3000)
        mask = (sdf > 0) & (radii < 1.)
    else:
        solver = WoSIntegrator(*args, eps=eps, max_steps=3000)
        mask = sdf < 0
    print(f"{method} {dim}D {name}: {mask.sum():,} points x {walks:,} walks", flush=True)
    options = {"neumann_params": outer_params} if mixed else {}
    samples, counts, seconds = sample_scalar(solver, params, points[mask], walks, jax.random.PRNGKey(seed), **options)
    if not np.isfinite(samples).all() or np.min(samples) < 0:
        raise ValueError("Invalid estimate for positive Poisson source")
    field = np.full(mask.shape, np.nan)
    field[mask] = samples
    data = dict(axis=axis, values=field, mask=mask, primitive_sdf=sdf)
    stats = dict(solver=method, dimension=dim, primitive=name,
                 primitive_parameters={k: np.asarray(v).tolist() for k, v in params.items()},
                 source=1, dirichlet_value=0, boundary_epsilon=eps, max_steps=3000,
                 seed=seed, points_per_axis=n, interior_points=int(mask.sum()), walks_per_point=walks,
                 dirichlet_hits=int(counts[1]), device=jax.devices()[0].device_kind,
                 seconds_including_compilation=seconds)
    if mixed:
        stats.update(reflecting_ball_radius=1., outward_flux=0)
    if name == "ball":
        r = radii[mask]
        reference = (d2 if dim == 2 else d3).truth(r, scale, 1.) if mixed else (scale**2 - r**2) / (2*dim)
        data["reference"] = np.full(mask.shape, np.nan)
        data["reference"][mask] = reference
        stats["rmse"] = float(np.sqrt(np.mean((samples-reference)**2)))
    dest = output / method / f"{dim}d" / name
    dest.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(dest / "solution.npz", **data)
    (dest / "metrics.json").write_text(json.dumps(stats, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("solver", choices=("wos", "wost"))
    parser.add_argument("dim", type=int, choices=(2, 3))
    parser.add_argument("--grid", type=int, help="cell centers per axis (1024 in 2D, 128 in 3D)")
    parser.add_argument("--walks", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=20261019)
    parser.add_argument("--output", type=Path, default=RESULTS)
    args = parser.parse_args()
    grid = args.grid if args.grid is not None else {2: 1024, 3: 128}[args.dim]
    if grid < 3 or args.walks < 1:
        parser.error("grid must be at least 3 and walks must be positive")
    with jax.enable_x64():
        for name in PRIMITIVES:
            generate(args.solver, args.dim, name, grid, args.walks, args.seed, args.output)
    render_fields(args.output / args.solver / f"{args.dim}d", args.solver, args.dim, PRIMITIVES)


if __name__ == "__main__":
    main()
