"""Shared helpers for the WoS examples: grids, inside masks, solving, plots.

Conventions: fields are negative inside the domain; the integrator solves
Laplace / Poisson with  -Δu = f  and Dirichlet data g. Grid points outside the
domain are not solved (walks started there do not terminate) and show as NaN.
"""
import sys
import time
from textwrap import fill
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import jax
import jax.numpy as jnp
from examples import visualization as vis
from examples.vtk_scene import Scene
import numpy as np

from sphereWalker import WoSIntegrator, WoStIntegrator
from surfaces.queries import EmptySphereQuery

OUT = ROOT / "outputs" / "renders" / "wos"


def out_dir(example):
    """outputs/renders/wos/<example>/: every output of one example lives here."""
    path = OUT / example
    path.mkdir(parents=True, exist_ok=True)
    return path


def grid2d(lower, upper, n):
    """(n*n, 2) points of an n x n grid; reshape values to (n, n) as an image."""
    xs = np.linspace(lower[0], upper[0], n)
    ys = np.linspace(lower[1], upper[1], n)
    X, Y = np.meshgrid(xs, ys)  # image[row=y, col=x]
    return jnp.asarray(np.stack([X.ravel(), Y.ravel()], 1), jnp.float32), (X, Y)


def solve(surface, g, points, *, source=None, params=None, n_walks=256, eps=1e-3,
          max_steps=1000, seed=0, neumann=None, inside=None):
    """WoS estimate at every grid point inside the surface, NaN outside.

    Returns (values, seconds): values is (N,) for scalar g, (N, m) for vector g.
    """
    if inside is None:
        inside = lambda x: surface.signed_value(params, x) < 0
    mask = np.asarray(jax.vmap(inside)(points))
    if mask.shape != (len(points),) or mask.dtype != np.bool_:
        raise ValueError("inside(x) must return one boolean per point")
    pts = points[mask]
    if not len(pts):
        raise ValueError("no solve points inside the domain; check the grid extent and resolution")
    source_fn = source if source is not None else lambda x: jnp.asarray(0., x.dtype)
    inputs = (EmptySphereQuery.from_surface(surface), g, source_fn, points.shape[1])
    batch_options = {}
    if neumann is None:
        solver = WoSIntegrator(*inputs, eps=eps, max_steps=max_steps)
    else:
        outer, outer_params = neumann
        solver = WoStIntegrator(*inputs, neumann_surface=outer, eps=eps, max_steps=max_steps)
        batch_options["neumann_params"] = outer_params
    options = dict(init_reach=.5, n_samples=n_walks, steps_between_refill=16,
                   max_active_states=min(pts.shape[0] * n_walks, 1 << 20), jit_buck_size=1024)
    start = time.perf_counter()
    w = solver.integrate_batch(params, pts, jax.random.PRNGKey(seed), **options, **batch_options).w
    w = np.asarray(jax.block_until_ready(w))
    seconds = time.perf_counter() - start
    w = w[:, 0] if w.shape[1] == 1 else w
    values = np.full((points.shape[0],) + w.shape[1:], np.nan, np.float32)
    values[mask] = w
    return values, seconds


def report(name, est, exact):
    """Print and return the max / mean absolute error over solved points."""
    err = np.abs(est - exact)
    if err.ndim > 1:
        err = np.linalg.norm(err, axis=-1)
    stats = float(np.nanmax(err)), float(np.nanmean(err))
    print(f"{name}: max error {stats[0]:.4f}, mean error {stats[1]:.4f}")
    return err, stats


def plot(name, panels, extent, title, outline=None, name_suffix=None):
    """Save a row of panels to outputs/renders/wos/<name>/<name_suffix or name>.png.

    panels: dicts with 'title', 'image' (n x n, NaN outside) and optional
    'cmap', 'clim' (vmin, vmax), 'quiver' (U, V), 'streams' (X, Y, U, V).
    outline: (X, Y, field) drawn as the zero contour on every panel.
    """
    path = out_dir(name) / f"{name_suffix or name}.png"
    with Scene((1, len(panels)), (560 * len(panels), 520)) as p:
        for i, panel in enumerate(panels):
            p.subplot(0, i)
            label = panel["title"]
            vis.add_field(p, panel["image"], extent, label, cmap=panel.get("cmap", "viridis"),
                          clim=panel.get("clim"))
            if "quiver" in panel:
                u, v = panel["quiver"]
                grid = vis.image_grid(u.shape, extent)
                step = max(1, min(u.shape) // 20)
                points = grid.points.reshape(*u.shape, 3)[::step, ::step].reshape(-1, 3)
                vec = np.stack([u, v], -1)[::step, ::step].reshape(-1, 2)
                vis.add_arrows(p, points, vec, grid.length * .035, color="white")
            if "streams" in panel:
                _, _, u, v = panel["streams"]
                vis.add_streamlines(p, u, v, extent)
            if outline is not None:
                x, y, field = outline
                edge = vis.contour(field, (x.min(), x.max(), y.min(), y.max()))
                if edge.n_points:
                    p.add_mesh(edge, color="black")
            if i == 0:
                p.add_text(fill(title, 58), font_size=10, color="black")
            vis.xy_view(p)
        p.screenshot(path)
    print(f"saved {path.relative_to(ROOT)}")
    return path


def solve_grid(name, surface, g, lower, upper, n, *, params=None, **solve_kwargs):
    """Save a regular scalar or vector field, with spatial axes in coordinate order."""
    dimension = len(lower)
    shape = (n,) * dimension
    axes = [np.linspace(lo, hi, n) for lo, hi in zip(lower, upper)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, dimension)
    points = jnp.asarray(grid, jnp.float32)
    values, seconds = solve(surface, g, points, params=params, **solve_kwargs)
    values = values.reshape(shape + values.shape[1:])
    field = np.asarray(jax.vmap(lambda x: surface.signed_value(params, x))(points)).reshape(shape)
    path = volume_path(name)
    np.savez_compressed(path, values=values, sdf=field, lower=np.asarray(lower, np.float32),
                        upper=np.asarray(upper, np.float32), seconds=seconds,
                        n_walks=solve_kwargs.get("n_walks", 256))
    print(f"solved {name}: grid {shape}, {seconds:.1f}s -> {path.relative_to(ROOT)}")
    return values


def volume_path(name):
    return out_dir(name) / "volume.npz"


def volume_slice(array, axis, index):
    """2D image [row, col] of a volume array indexed [ix, iy, iz, ...] on the
    plane array[axis] = index: columns follow the first remaining axis, rows
    the second (so x-y, x-z and y-z slices display the usual way)."""
    return np.swapaxes(np.take(array, index, axis=axis), 0, 1)


def load_volume(name):
    return np.load(volume_path(name))


def plot_bc(name, field, g, extent, *, params=None, source=None, info=(), labels=(), n=600,
            cmap="viridis"):
    """Boundary-condition overview of a 2D example: outputs/renders/wos/<name>/bc.png.

    Shows the domain {field < 0}, its boundary colored by scalar g (or arrows
    colored by norm(g) for vector g), the source f as background when given,
    optional text labels [(xy, text)], and an info box (PDE, data).
    """
    xs, ys = np.linspace(extent[0], extent[1], n), np.linspace(extent[2], extent[3], n)
    X, Y = np.meshgrid(xs, ys)
    pts = jnp.asarray(np.stack([X.ravel(), Y.ravel()], 1), jnp.float32)
    sdf = np.asarray(jax.vmap(lambda x: field(params, x))(pts)).reshape(n, n)
    edge = vis.contour(sdf, extent)
    path = out_dir(name) / "bc.png"
    with Scene(size=(1000, 850)) as p:
        if source is not None:
            f = np.where(sdf < 0, np.asarray(jax.vmap(source)(pts)).reshape(n, n), np.nan)
            lim = float(np.nanmax(np.abs(f))) or 1.
            vis.add_field(p, f, extent, "source f", cmap="RdBu_r", clim=(-lim, lim))
        else:
            domain = vis.image_grid(sdf.shape, extent)
            domain["sdf"] = sdf.ravel()
            interior = domain.clip_scalar(scalars="sdf", value=0.)
            if interior.n_cells:
                p.add_mesh(interior, color="#ececec", lighting=False)
        if edge.n_points:
            values = np.asarray(jax.vmap(g)(jnp.asarray(edge.points[:, :2], jnp.float32)))
            if values.ndim == 1 and np.ptp(values) > 1e-9:
                edge["Dirichlet data g"] = values
                p.add_mesh(edge, scalars="Dirichlet data g", cmap=cmap, line_width=5,
                           scalar_bar_args={"color": "black"})
            else:
                p.add_mesh(edge, color="black", line_width=3)
                if values.ndim == 1:
                    info = [*info, f"g = {values[0]:g} on the boundary"]
                else:
                    step = max(1, edge.n_points // 40)
                    vis.add_arrows(p, edge.points[::step], values[::step], edge.length * .07, cmap=cmap)
        from vtkmodules.vtkRenderingCore import vtkBillboardTextActor3D
        for (x, y), text in labels:
            actor = vtkBillboardTextActor3D()
            actor.SetInput(text)
            actor.SetPosition(x, y, .001)
            actor.GetTextProperty().SetColor(0, 0, 0)
            actor.GetTextProperty().SetBackgroundColor(1, 1, 1)
            actor.GetTextProperty().SetBackgroundOpacity(.9)
            p.renderer.AddActor(actor)
        p.add_text("\n".join([f"{name}: boundary conditions", *info]), font_size=11, color="black")
        vis.xy_view(p)
        p.renderer.ResetCamera((*extent, 0., 0.))
        p.screenshot(path)
    print(f"saved {path.relative_to(ROOT)}")


def compare_panels(name, u, exact, n, exact_title, cmap="viridis", exact_extra=None):
    """Estimate / exact / |error| panels for an n x n grid, plus the max error.

    Scalar u: images, estimate on the exact color range. Vector u (N, 2):
    norm images with in-plane arrows. exact is masked to the solved points;
    exact_extra adds keys (e.g. 'streams') to the exact panel.
    """
    exact = np.where(np.isnan(u), np.nan, exact)
    err, (max_err, _) = report(name, u, exact)
    square = lambda a: a.reshape(n, n)
    if u.ndim == 1:
        est_panel = {"title": "WoS estimate", "image": square(u), "cmap": cmap,
                     "clim": (np.nanmin(exact), np.nanmax(exact))}
        exact_panel = {"title": exact_title, "image": square(exact), "cmap": cmap}
    else:
        arrows = lambda a: (square(a[:, 0]), square(a[:, 1]))
        est_panel = {"title": "WoS estimate: norm(u), arrows u",
                     "image": square(np.linalg.norm(u, axis=1)), "quiver": arrows(u), "cmap": cmap}
        exact_panel = {"title": exact_title, "image": square(np.linalg.norm(exact, axis=1)),
                       "quiver": arrows(exact), "cmap": cmap}
    exact_panel.update(exact_extra or {})
    error_panel = {"title": f"|error|  (max {max_err:.3f})", "image": square(err), "cmap": "magma"}
    return [est_panel, exact_panel, error_panel], max_err
