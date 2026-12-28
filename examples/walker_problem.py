"""A scalar or vector Poisson problem on user-supplied walker surfaces."""
import jax.numpy as jnp
import numpy as np

from examples.wos.common import plot, solve_grid, volume_slice
from utils.factories import add_factory, check_surface, factory_value, geometry_name


def add_options(parser, mixed):
    add_factory(parser, "scene")
    add_factory(parser, "surface")
    if mixed:
        add_factory(parser, "neumann")
    parser.add_argument("--grid", type=int, default=32, help="points per axis")
    parser.add_argument("--walks", type=int, default=256, help="walks per point")
    parser.add_argument("--name", help="output directory name")


def run(dim, args, *, mixed=False):
    if args.grid < 2 or args.walks < 1:
        raise ValueError("grid must be >= 2 and walks positive")
    roles = ("surface", "neumann") if mixed else ("surface",)
    if args.scene or args.scene_kwargs is not None:
        if any(getattr(args, role) or getattr(args, role + "_kwargs") is not None for role in roles):
            raise ValueError("the scene factory supplies its boundary surfaces")
        problem = factory_value(args, "scene")
    else:
        problem = {role: factory_value(args, role) for role in roles}
    name = f"wost_{dim}d" if mixed else f"wos_{dim}d"
    for role in (*roles, "scene"):
        name = geometry_name(args, role, name)
    solve_problem(dim, args.name or name, args.grid, args.walks, mixed=mixed, **problem)


def solve_problem(dim, name, n, walks, *, surface, mixed, neumann=None, lower=None, upper=None,
                  boundary=lambda x: jnp.zeros((), x.dtype), source=lambda x: jnp.ones((), x.dtype),
                  inside=None, eps=1e-3, max_steps=3000, seed=0):
    """By default WoS solves inside the surface; WoSt solves outside it and inside neumann."""
    domain, params = check_surface(surface, dim, "signed_value", "empty_sphere", "step_policy")
    if mixed != (neumann is not None):
        raise ValueError("a Walk on Stars scene requires a reflecting surface; use WoS for Dirichlet only")
    if mixed:
        outer, outer_params = check_surface(neumann, dim, "signed_value", "empty_sphere", "step_policy", "star_radius",
                                            "intersect_ray", "normal_at", "inward_direction")
        if inside is None:
            inside = lambda x: (domain.signed_value(params, x) > 0) & (outer.signed_value(outer_params, x) < 0)
    lower = np.full(dim, -1.) if lower is None else np.asarray(lower)
    upper = np.full(dim, 1.) if upper is None else np.asarray(upper)
    if lower.shape != (dim,) or upper.shape != (dim,) or not np.all(upper > lower):
        raise ValueError(f"grid bounds must be ordered {dim}D corners")
    values = solve_grid(name, domain, boundary, lower, upper, n, source=source, params=params,
                        n_walks=walks, inside=inside, neumann=neumann, eps=eps, max_steps=max_steps, seed=seed)
    display = np.linalg.norm(values, axis=-1) if values.ndim > dim else values
    section = display.T if dim == 2 else volume_slice(display, 2, n // 2)
    title = "Field" if dim == 2 else f"Slice at z = {np.linspace(lower[2], upper[2], n)[n // 2]:.3g}"
    plot(name, [dict(title=title, image=section)], (lower[0], upper[0], lower[1], upper[1]),
         f"{name}, {walks} walks per point")
