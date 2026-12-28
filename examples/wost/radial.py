"""Compare a central slice and radial profile of a WoSt solve to a radial solution."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

import jax
import jax.numpy as jnp
import numpy as np
from scipy.stats import t as student_t
from examples.wost.figure import render_comparison

from examples.walker_samples import sample_scalar
from examples import walker_problem
from sphereWalker import WoStIntegrator
from surfaces.queries import EmptySphereQuery
from examples.geometry import sphere


def run(dim, name, description, truth):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "assets/example_results/wost" / name
    )
    parser.add_argument("--grid", type=int, default=384)
    parser.add_argument("--map-walks", type=int, default=4096)
    parser.add_argument("--profile-points", type=int, default=65)
    parser.add_argument("--batches", type=int, default=64)
    parser.add_argument("--batch-walks", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=20261019)
    scenes = parser.add_subparsers(dest="experiment")
    custom = scenes.add_parser("custom", help="solve a user-defined mixed-boundary problem")
    walker_problem.add_options(custom, mixed=True)
    args = parser.parse_args()
    if args.experiment == "custom":
        try:
            return walker_problem.run(dim, args, mixed=True)
        except (ValueError, ImportError, AttributeError) as exc:
            parser.error(str(exc))
    if (
        min(args.grid, args.profile_points, args.batches) < 2
        or min(args.map_walks, args.batch_walks) < 1
    ):
        parser.error(
            "grid, profile-points, batches must be >=2; walk counts must be positive"
        )
    args.output.mkdir(parents=True, exist_ok=True)
    with jax.enable_x64():
        _compare(dim, name, truth, args)


def _compare(dim, name, truth, args):
    dtype = jnp.float64
    a, b, eps = 0.3, 1.0, 2e-4
    inner, params = sphere(dim, a)
    outer, neumann = sphere(dim, b)
    solver = WoStIntegrator(
        EmptySphereQuery.from_surface(inner),
        lambda x: jnp.zeros((), x.dtype),
        lambda x: jnp.ones((), x.dtype),
        dim,
        neumann_surface=outer,
        eps=eps,
        max_steps=3000,
    )

    map_key, profile_key = jax.random.split(jax.random.PRNGKey(args.seed))
    edges = np.linspace(-b, b, args.grid + 1)
    centers = (edges[1:] + edges[:-1]) / 2
    X, Y = np.meshgrid(centers, centers)
    radii = np.hypot(X, Y)
    mask = (radii > a) & (radii < b)
    print(f"Solving {dim}D field slice: {mask.sum()} points x {args.map_walks} walks", flush=True)
    slice_points = np.zeros((int(mask.sum()), dim))
    slice_points[:, :2] = np.column_stack((X[mask], Y[mask]))
    values, map_counts, map_seconds = sample_scalar(
        solver, params, slice_points, args.map_walks, map_key, neumann_params=neumann
    )
    estimate = np.full(X.shape, np.nan)
    estimate[mask] = values
    exact_map = np.full(X.shape, np.nan)
    exact_map[mask] = truth(radii[mask], a, b)
    error = estimate - exact_map

    r = np.linspace(a, b, args.profile_points)
    profile_positions = np.zeros((len(r) * args.batches, dim))
    profile_positions[:, 0] = np.repeat(r, args.batches)
    print(
        f"Solving radial profile: {len(r)} radii x {args.batches} independent batches x {args.batch_walks} walks",
        flush=True,
    )
    batches, profile_counts, profile_seconds = sample_scalar(
        solver, params, profile_positions, args.batch_walks, profile_key, neumann_params=neumann
    )
    batches = batches.reshape(len(r), args.batches)
    mean = batches.mean(axis=1)
    se = batches.std(axis=1, ddof=1) / np.sqrt(args.batches)
    half_ci = student_t.ppf(0.975, args.batches - 1) * se
    exact_profile = truth(r, a, b)
    delta = mean - exact_profile
    nonzero = se > 0
    standardized = delta[nonzero] / se[nonzero]
    family_threshold = student_t.ppf(1 - 0.05 / (2 * max(1, nonzero.sum())), args.batches - 1)
    stats = {
        "dimension": dim,
        "pde": "-Delta u=1; u(a)=0; outward du/dn(b)=0",
        "inner_radius": a,
        "outer_radius": b,
        "epsilon": eps,
        "dtype": np.dtype(dtype).name,
        "devices": [str(d) for d in jax.devices()],
        "seed": args.seed,
        "grid": args.grid,
        "map_points": int(mask.sum()),
        "map_walks_per_point": args.map_walks,
        "profile_points": len(r),
        "independent_batches_per_radius": args.batches,
        "walks_per_batch": args.batch_walks,
        "map_rmse": float(np.sqrt(np.mean(error[mask] ** 2))),
        "map_max_absolute_error": float(np.max(np.abs(error[mask]))),
        "profile_rmse": float(np.sqrt(np.mean(delta**2))),
        "profile_max_absolute_error": float(np.max(np.abs(delta))),
        "profile_pointwise_95_percent_coverage": int(
            np.sum(np.abs(delta) <= half_ci + 1e-12)
        ),
        "max_absolute_standardized_profile_error": float(np.max(np.abs(standardized))) if standardized.size else None,
        "simultaneous_95_percent_bonferroni_threshold": float(family_threshold),
        "profile_within_simultaneous_sampling_intervals": bool(
            np.all(np.abs(delta) <= family_threshold * se + 1e-12)
        ),
        "termination_order": ["active", "dirichlet_hit", "max_steps", "invalid"],
        "map_termination_counts": map_counts.tolist(),
        "profile_termination_counts": profile_counts.tolist(),
        "map_seconds_including_compilation": map_seconds,
        "profile_seconds_including_compilation": profile_seconds,
        "uncertainty": "Student-t 95% pointwise CIs across independent batch means; excludes epsilon/floating-point bias",
    }
    data = dict(
        X=X,
        Y=Y,
        mask=mask,
        estimate=estimate,
        truth=exact_map,
        error=error,
        profile_r=r,
        profile_batches=batches,
        profile_mean=mean,
        profile_truth=exact_profile,
        profile_se=se,
        profile_ci95=half_ci,
    )
    np.savez_compressed(args.output / f"{name}_data.npz", **data)
    (args.output / "metrics.json").write_text(json.dumps(stats, indent=2) + "\n")

    render_comparison(args.output / f"{name}_comparison", data, stats, truth)
    print(json.dumps(stats, indent=2), flush=True)
    print(f"Figure: {args.output / f'{name}_comparison.png'}", flush=True)
