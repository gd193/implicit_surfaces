"""Run a 3D Walk on Spheres example with python -m examples.wos.d3."""
import argparse

from examples import walker_problem
from utils.factories import add_factory, check_surface, factory_value, geometry_name

import jax
import jax.numpy as jnp
import numpy as np

from examples import geometry
from examples.wos import common
from examples.wos.common import load_volume, plot, report, solve_grid, volume_slice


@jax.grad
def harmonic_gradient(x):
    return x[0]**3 - 3*x[0]*x[1]**2 + x[2]**3 - 1.5*x[2]*(x[0]**2 + x[1]**2)


def _stages(name: str, solve_only: bool, render_only: bool) -> tuple[bool, bool]:
    if solve_only:
        return True, False
    if render_only:
        return False, True
    return not (common.out_dir(name) / "volume.npz").exists(), True


def _run_vector_volume(name, surface, params, g, lo, hi, *, title, info, slices,
                       cut_normal, cut_camera, solve_now, render_now, n=97, **solve_kwargs):
    """Shared pipeline for 3D vector scenes with harmonic data g (so u = g)."""
    if solve_now:
        solve_grid(name, surface, g, lo, hi, n, params=params, **solve_kwargs)
    if not render_now:
        return

    data = load_volume(name)
    u, mid = data["values"], n // 2
    axes = [np.linspace(lo[i], hi[i], n) for i in range(3)]
    points = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    exact = np.asarray(jax.vmap(g)(jnp.asarray(points, jnp.float32))).reshape(u.shape)
    err, (max_err, _) = report(name, u, np.where(np.isnan(u), np.nan, exact))

    panels = []
    for axis, label in slices:
        i, j = [k for k in range(3) if k != axis]
        s, e = volume_slice(u, axis, mid), volume_slice(err, axis, mid)
        panels += [
            {"title": f"slice {label}", "image": np.linalg.norm(s, axis=-1),
             "quiver": (s[..., i], s[..., j]), "cmap": "plasma"},
            {"title": f"|error|  (max {np.nanmax(e):.3f})", "image": e, "cmap": "magma"},
        ]
    plot(name, panels, (lo[0], hi[0], lo[1], hi[1]),
         f"{title}: color norm(u), arrows in-plane u, {int(data['n_walks'])} walks/pt, "
         f"solve {float(data['seconds']):.1f}s, volume max error {max_err:.3f}", name_suffix="slices")

    from examples.wos import render_volume as rv
    rv.bc_overview(name, surface, params, g, lo, hi, cmap="plasma", info=info, normal=cut_normal)
    grid, _ = rv.load(name)
    smooth, _ = rv.load(name, sigma=1.)
    rv.vector_views(name, grid, smooth, title, normal=cut_normal, cut_camera=cut_camera)


def scene_torus(args):
    name = geometry_name(args, "surface", "torus")
    n, lo, hi = 97, (-1., -1., -1.), (1., 1., 1.)
    surface, params = check_surface(factory_value(args, "surface", geometry.torus), 3, "signed_value", "empty_sphere", "step_policy")
    g = lambda x: jnp.cos(3. * jnp.arctan2(x[1], x[0]))
    solve_now, render_now = _stages(name, args.solve, args.render)
    if solve_now:
        solve_grid(name, surface, g, lo, hi, n, params=params, n_walks=256)
    if not render_now:
        return
    data = load_volume(name)
    u, mid = data["values"], n // 2
    plot(name, [
        {"title": "slice z = 0  (x, y)", "image": volume_slice(u, 2, mid), "cmap": "coolwarm", "clim": (-1., 1.)},
        {"title": "slice y = 0  (x, z)", "image": volume_slice(u, 1, mid), "cmap": "coolwarm", "clim": (-1., 1.)},
    ], (lo[0], hi[0], lo[1], hi[1]),
        f"{name}, g = cos(3φ), {int(data['n_walks'])} walks/pt, solve {float(data['seconds']):.1f}s",
        name_suffix="slices")

    from examples.wos import render_volume as rv
    rv.bc_overview(name, surface, params, g, lo, hi, cmap="coolwarm", clim=(-1., 1.),
                   info=[f"Laplace on {args.surface or 'the torus'}",
                         "Dirichlet: u = g on the surface", "g = cos(3 phi), phi = atan2(y, x)"],
                   normal=(0., 0., 1.))
    grid, _ = rv.load(name)
    smooth, _ = rv.load(name, sigma=1.)
    rv.scalar_views(name, grid, smooth, f"{name}, g = cos(3 phi)", normal=(0., 0., 1.),
                    levels=[-.75, -.5, -.25, .25, .5, .75], clim=(-1., 1.),
                    cut_camera=(2.3, -2.7, 1.3), iso_camera=(1.8, -2.2, 2.4))


def scene_saturn(args):
    name = geometry_name(args, "surface", "saturn")
    surface, params = check_surface(factory_value(args, "surface", geometry.saturn), 3, "signed_value", "empty_sphere", "step_policy")
    g = harmonic_gradient
    solve_now, render_now = _stages(name, args.solve, args.render)
    _run_vector_volume(
        name, surface, params, g, (-.95,) * 3, (.95,) * 3, title=args.surface or "Saturn",
        slices=[(0, "x = 0  (y, z)"), (1, "y = 0  (x, z)")],
        cut_normal=(1., 0., 0.), cut_camera=(2.8, -1.8, 1.4),
        info=[f"Vector Laplace on {args.surface or 'Saturn'}",
              "Dirichlet: u = g on the surface (arrows)",
              "g = grad h, h = x^3 - 3xy^2 + z^3 - 1.5 z (x^2 + y^2)"],
        solve_now=solve_now, render_now=render_now, n_walks=256, max_steps=5000,
    )


def scene_twisted_torus(args):
    name = geometry_name(args, "surface", "twisted_torus")
    surface, params = check_surface(
        factory_value(args, "surface", lambda: geometry.twisted_torus(interval_representation="endpoints")),
        3, "signed_value", "empty_sphere", "step_policy",
    )
    g = harmonic_gradient
    solve_now, render_now = _stages(name, args.solve, args.render)
    _run_vector_volume(
        name, surface, params, g, (-1.,) * 3, (1.,) * 3, title=args.surface or "Neural twisted torus (twist 10)",
        slices=[(2, "z = 0  (x, y)"), (1, "y = 0  (x, z)")],
        cut_normal=(0., 0., 1.), cut_camera=(2.3, -2.7, 1.6),
        info=[f"Vector Laplace on {args.surface or 'the neural twisted torus'}",
              "Dirichlet: u = g on the zero level set (arrows)",
              "g = grad h, h = x^3 - 3xy^2 + z^3 - 1.5 z (x^2 + y^2)"],
        solve_now=solve_now, render_now=render_now, n_walks=128, max_steps=2000,
    )


SCENES = {
    "torus": scene_torus,
    "saturn": scene_saturn,
    "twisted_torus": scene_twisted_torus,
}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    scenes = parser.add_subparsers(dest="experiment", required=True)
    custom = scenes.add_parser("custom", help="solve a user-defined Poisson problem")
    walker_problem.add_options(custom, mixed=False)
    for name in SCENES:
        preset = scenes.add_parser(name)
        add_factory(preset, "surface")
        stage = preset.add_mutually_exclusive_group()
        stage.add_argument("--solve", action="store_true", help="solve volume only")
        stage.add_argument("--render", action="store_true", help="render saved volume only")
    args = parser.parse_args(argv)
    try:
        if args.experiment == "custom":
            return walker_problem.run(3, args)
        SCENES[args.experiment](args)
    except (ValueError, ImportError, AttributeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
