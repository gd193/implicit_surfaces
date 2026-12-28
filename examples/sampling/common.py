"""Cast random rays and save the sampled level set as coordinates and a plot."""
import argparse
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pyvista as pv
from vtkmodules.vtkRenderingAnnotation import vtkCubeAxesActor
from examples.visualization import xy_view
from examples.vtk_scene import Scene

from surfaceSampler.resampling import curvature_weights, resample_indices
from surfaceSampler.sampler import SurfaceSampler
from utils.factories import add_factory, check_surface, factory_value, geometry_name
from utils.types import Termination


def run(dim, preset, default_surface):
    parser = argparse.ArgumentParser(description=f"Sample a {dim}D implicit surface (default: {preset}).")
    add_factory(parser, "surface")
    parser.add_argument("--points", type=int, help="number of sampled points (default: 10000 unless --rays is given)")
    parser.add_argument("--rays", type=int, help="ray count, or maximum rays when used with --points")
    parser.add_argument("--curvature-length-scale", type=float, metavar="L",
                        help="cast all --rays, then draw --points with replacement using curvature scale L in world units")
    parser.add_argument("--lower", type=float, nargs=dim, default=[-1.] * dim)
    parser.add_argument("--upper", type=float, nargs=dim, default=[1.] * dim)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epsilon", type=float, default=1e-3, help="hit tolerance in field units")
    parser.add_argument("--max-steps", type=int, default=2048)
    parser.add_argument("--max-hits", type=int, default=16, help="hit slots per ray")
    parser.add_argument("--hit-advance", type=float,
                        help="minimum advance in world units inside the hit band (default: epsilon / surface Lipschitz bound)")
    parser.add_argument("--out", type=Path, help="output directory for points.npy and points.png")
    args = parser.parse_args()
    resampling = args.curvature_length_scale is not None
    if resampling:
        if args.rays is None or args.points is None:
            parser.error("--curvature-length-scale requires both --rays and --points")
        if not math.isfinite(args.curvature_length_scale) or args.curvature_length_scale < 0:
            parser.error("--curvature-length-scale must be finite and nonnegative")
    if args.points is None and args.rays is None:
        args.points = 10_000
    if args.points is not None and args.points < 1:
        parser.error("--points must be positive")
    if args.rays is not None and args.rays < 1:
        parser.error("--rays must be positive")
    if args.hit_advance is not None and not (math.isfinite(args.hit_advance) and args.hit_advance > 0):
        parser.error("--hit-advance must be finite and positive")

    def advance(params, position, direction, query, epsilon):
        return args.hit_advance

    surface, params = check_surface(factory_value(args, "surface", default_surface), dim, "ray_step", "step_policy")
    if args.hit_advance is None and getattr(surface, "lipschitz_bound", None) is None:
        parser.error("supply --hit-advance for a surface without a Lipschitz bound")
    sampler = SurfaceSampler.from_surface(
        surface, epsilon=args.epsilon, max_step=args.max_steps, max_hits=args.max_hits,
        continuation=advance if args.hit_advance is not None else None,
    )
    lower = jnp.asarray(args.lower, dtype=jnp.float32)
    upper = jnp.asarray(args.upper, dtype=jnp.float32)
    # Bound the search even when the box contains no surface.
    ray_budget = args.rays or max(2048, 100 * args.points)
    # Only direct collection can stop or trim a batch once it has enough hits.
    target_hits = None if resampling else args.points
    batch_size = min(args.points, 10_000) if args.points else ray_budget
    if resampling:
        batch_size = min(ray_budget, 10_000)
    key = jax.random.key(args.seed)
    selection_rng = np.random.default_rng(int(args.seed) % (1 << 64))
    batches = []
    count = 0
    rays_cast = 0
    while rays_cast < ray_budget:
        num_rays = min(batch_size, ray_budget - rays_cast)
        key, batch_key = jax.random.split(key)
        samples = sampler.sample_surface_points(params, batch_key, lower, upper,
                                                num_rays, return_details=True)
        failed = np.asarray(samples.rays.status)[~np.asarray(samples.rays.complete)]
        if failed.size:
            reasons = ", ".join(f"{Termination(int(code)).name}={n}"
                                for code, n in zip(*np.unique(failed, return_counts=True)))
            parser.exit(1, f"Incomplete surface sampling ({reasons}). Check the ray budgets and surface queries.\n")

        batch = np.asarray(samples.points)
        rays_cast += num_rays
        if target_hits and len(batch) > target_hits - count:
            indices = selection_rng.choice(len(batch), size=target_hits - count, replace=False)
            batch = batch[indices]
        batches.append(batch)
        count += len(batch)
        if count == target_hits:
            break

    if target_hits and count < target_hits:
        parser.exit(1, f"Collected {count} of {args.points} points from {rays_cast} rays. "
                       "Check the sampling box or increase --rays.\n")
    points = np.concatenate(batches)
    if resampling:
        if count == 0:
            parser.exit(1, f"No candidate hits from {rays_cast} rays. Check the sampling box or increase --rays.\n")
        try:
            weights = curvature_weights(surface, params, points, args.curvature_length_scale)
        except ValueError as exc:
            parser.exit(1, f"Cannot resample surface hits: {exc}\n")
        indices = resample_indices(key, weights, args.points)
        points = points[np.asarray(indices)]
    out = args.out or Path("outputs/sampling") / f"d{dim}" / geometry_name(args, "surface", preset)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "points.npy", points)
    bounds = np.column_stack((args.lower, args.upper)).ravel().tolist()
    xyz = points
    if dim == 2:
        xyz = np.column_stack((points, np.zeros(len(points))))
        bounds.extend((0., 0.))
    with Scene(size=(900, 900)) as p:
        if len(xyz):
            actor = p.add_mesh(pv.PolyData(xyz), color="steelblue")
            actor.GetProperty().SetPointSize(3)
            actor.GetProperty().RenderPointsAsSpheresOn()
        axes = vtkCubeAxesActor()
        axes.SetBounds(*bounds)
        axes.SetCamera(p.camera)
        axes.SetZAxisVisibility(dim == 3)
        axes.SetFlyModeToOuterEdges()
        for axis in range(3):
            axes.GetTitleTextProperty(axis).SetColor(0, 0, 0)
            axes.GetLabelTextProperty(axis).SetColor(0, 0, 0)
        for prop in (axes.GetXAxesLinesProperty(), axes.GetYAxesLinesProperty(), axes.GetZAxesLinesProperty()):
            prop.SetColor(0, 0, 0)
        p.renderer.AddActor(axes)
        if dim == 2:
            xy_view(p)
        else:
            p.set_camera((1, 1, 1), (0, 0, 0), (0, 0, 1))
        p.renderer.ResetCamera(bounds)
        p.screenshot(out / "points.png")
    print(f"{len(points)} points from {rays_cast} rays saved to {out}")
