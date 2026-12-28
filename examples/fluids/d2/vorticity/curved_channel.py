"""Driven cavity mixing through Dirichlet circle-wave walls and Neumann ends.

  python -m examples.fluids.d2.vorticity curved-channel [--solve | --render]

The top/bottom wave streamfunctions are +Q/2 and -Q/2. Their difference
sets throughflow; the bounding box has homogeneous Neumann streamfunction.
The baseline is a cached harmonic WoSt gradient solve. Subsequent solves use
zero wall data and the evolving vorticity source. Alternating localized body
forcing drives vortices at the cavity mouths; dye enters only from the inlet.
No prescribed inlet velocity,
no viscosity, and no approximate no-slip wall-vorticity source are used.
"""
import json
import time
from pathlib import Path

from examples import visualization as vis
from examples.vtk_scene import Scene

from utils.factories import add_factory, check_surface, factory_value, geometry_name
from examples.wos.common import out_dir
from examples.fluids.d2.vorticity.channel import make_transport

# isort: split

import jax
import jax.numpy as jnp
import pyvista as pv
import numpy as np
from scipy.ndimage import distance_transform_edt

from sphereWalker import WoStGradientIntegrator, WoStIntegrator
from surfaces.implicit.lipschitz import lipschitzImplicit, sdfImplicit
from surfaces.implicit.primitives import bbox_sdf, circle_wave2d_sdf
from surfaces.queries import EmptySphereQuery

RADIUS, THICKNESS, TOP = .2, .8, .55
OPEN = np.pi * 5. / 6. * THICKNESS
PERIOD = 4. * RADIUS * np.sin(OPEN)
LO, HI = (0., -.8), (6 * PERIOD, .8)


def bottom_wall(params, x):
    return circle_wave2d_sdf(params, jnp.stack([x[0] - PERIOD / 2, -x[1]]))


def walls(params, x):
    return jnp.maximum(circle_wave2d_sdf(params, x), bottom_wall(params, x))


def psi_boundary(params, x, flux):
    """Only wave walls terminate walks; box edges never supply Dirichlet data."""
    top = jnp.abs(circle_wave2d_sdf(params, x))
    bottom = jnp.abs(bottom_wall(params, x))
    return jnp.where(top < bottom, flux / 2, -flux / 2)


def pilot_psi(params, x, flux):
    """Cheap pointwise control variate, not an assumed harmonic solution."""
    top = jnp.maximum(-circle_wave2d_sdf(params, x), 0)
    bottom = jnp.maximum(-bottom_wall(params, x), 0)
    return flux * (bottom / jnp.maximum(top + bottom, 1e-8) - .5)


def cavity_forcing_modes(X: np.ndarray, Y: np.ndarray, fluid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Spatial sine/cosine modes of an externally applied vorticity forcing.

    Gaussian rotors straddle the cavity mouths. Neighboring rotors reverse at
    different times, disrupting closed steady streamlines. This is curl(body
    force), not wall motion or a modification of the solved velocity.
    """
    cosine, sine = np.zeros_like(X), np.zeros_like(X)
    for side, centers in ((1, (np.arange(6)+.5)*PERIOD), (-1, np.arange(1, 6)*PERIOD)):
        for index, center in enumerate(centers):
            core = np.exp(-((X-center)**2 + (Y-side*.32)**2)/(2*.13**2))
            phase = index*np.pi*.65 + (0 if side == 1 else np.pi)
            cosine += np.cos(phase)*core
            sine += np.sin(phase)*core
    # No forcing in solids or on the open-end columns.
    cosine, sine = cosine*fluid, sine*fluid
    cosine[:, [0, -1]], sine[:, [0, -1]] = 0, 0
    return cosine, sine


def checked_solve(solver, params, points, walks, seed):
    details = solver.integrate_batch(
        params, points, jax.random.PRNGKey(seed), 1., walks,
        neumann_params=params["box"], return_details=True,
        # Walks average ~12 steps here; refill blocks of ~half that measured fastest.
        steps_between_refill=8, max_active_states=65536, jit_buck_size=256,
    )
    counts = np.asarray(details.termination_counts).sum(0)
    if not bool(jnp.all(details.complete)):
        raise RuntimeError(f"Incomplete walks: {counts}")
    value = np.asarray(details.contribution_sum[:, 0] / walks)
    if not np.isfinite(value).all():
        raise RuntimeError("Nonfinite WoSt result")
    return value, counts


def checked_gradient(solver, params, points, walks, seed):
    grad, counts = checked_solve(solver, params, points, walks, seed)
    return np.stack([grad[:, 1], -grad[:, 0]], -1), counts


def solve(args, output, wall_surface, wall_params, ends, *, boundary, control, forcing_modes, cavity):
    """Evolve a channel bounded by Dirichlet walls and the Neumann grid box."""
    lo, hi = np.asarray(ends["min_corner"]), np.asarray(ends["max_corner"])
    wall_field = lambda x: wall_surface.signed_value(wall_params, x)
    empty_sphere = EmptySphereQuery(lambda p, x, reach: wall_surface.empty_sphere(p["wall"], x, reach),
                                    wall_surface.step_policy)
    geometry = {"wall": wall_params, "box": ends}
    xs, ys = np.linspace(lo[0], hi[0], args.nx), np.linspace(lo[1], hi[1], args.ny)
    X, Y = np.meshgrid(xs, ys)
    points = jnp.asarray(np.stack([X.ravel(), Y.ravel()], -1), jnp.float32)
    dx, dy = xs[1] - xs[0], ys[1] - ys[0]
    cell = max(dx, dy)

    def wall_query(x):
        residual, clearance, _ = wall_surface.empty_sphere(wall_params, x, jnp.asarray(2 * cell, x.dtype))
        return residual, clearance

    residuals, clearances = jax.jit(jax.vmap(wall_query))(points)
    wall_sdf = np.asarray(residuals).reshape(X.shape)
    clearance = np.asarray(clearances).reshape(X.shape)
    fluid = wall_sdf < 0
    # Gradient starts need an interior ball. Extend one grid cell to curved walls.
    solve_mask = fluid & (clearance > cell) & (np.abs(wall_sdf) > args.eps)
    solve_mask[:, [0, -1]] = False
    if not solve_mask.any():
        raise ValueError("Grid has no interior solve points")
    near = distance_transform_edt(~solve_mask, return_distances=False, return_indices=True)
    normal_fn = lambda x: wall_surface.normal_at(wall_params, x)
    normals = np.asarray(jax.jit(jax.vmap(normal_fn))(points)).reshape(args.ny, args.nx, 2)
    normal = np.where((fluid & (clearance < cell))[..., None], normals, 0.)
    wall_weight = np.clip(1 - clearance / cell, 0, 1)[..., None]

    def reconstruct(values):
        velocity = np.zeros((args.ny, args.nx, 2), np.float32)
        velocity[solve_mask] = values
        velocity = velocity[near[0], near[1]]
        # Tangent extension in the unresolved wall band; tangential slip is retained.
        velocity -= wall_weight * np.sum(velocity * normal, axis=-1, keepdims=True) * normal
        # Neumann psi at both ends gives zero transverse velocity. u_x is extrapolated.
        velocity[:, 0] = velocity[:, 1]
        velocity[:, -1] = velocity[:, -2]
        velocity[:, [0, -1], 1] = 0
        velocity[~fluid] = 0
        return velocity

    neumann = sdfImplicit(fn=bbox_sdf, dim=2)
    positions = points[np.asarray(solve_mask).ravel()]
    # First balls near the Neumann ends are capped by the end distance, so their
    # (d/R)-weighted offset variance is largest there. Pilot only those columns.
    columns = np.arange(args.nx)
    pilot_mask = solve_mask & ((columns <= args.pilot_columns)
                               | (columns >= args.nx - 1 - args.pilot_columns))[None]
    pilot_positions = points[pilot_mask.ravel()]
    zero = lambda x: jnp.asarray(0., x.dtype)
    baseline_solver = WoStGradientIntegrator(
        empty_sphere, boundary, zero, 2,
        neumann_surface=neumann, control_fn=control,
        eps=args.eps, max_steps=4000,
    )
    start = time.perf_counter()
    dynamic_walks = (args.steps*(len(positions)*args.walks + len(pilot_positions)*args.pilot_walks)
                     if args.forcing_strength else 0)
    walk_budget = len(positions)*args.baseline_walks + dynamic_walks
    print(f"Backend: {jax.default_backend()} ({jax.devices()[0]}); "
          f"requested walk budget: {walk_budget:,}. Full defaults are intended for GPU execution.", flush=True)
    baseline_values, base_counts = checked_gradient(
        baseline_solver, geometry, positions, args.baseline_walks, args.seed)
    baseline = reconstruct(baseline_values)
    fluxes = np.trapezoid(np.where(fluid, baseline[..., 0], 0), ys, axis=0)
    print(f"Baseline: flux mean={fluxes.mean():.4f}, target={args.flux:.4f}, "
          f"range=[{fluxes.min():.4f}, {fluxes.max():.4f}], "
          f"{time.perf_counter()-start:.1f}s", flush=True)

    solid = jnp.asarray(~fluid)
    fluid_fn = lambda x: wall_field(x) < 0
    sample, advect = make_transport(points, solid, jnp.zeros(args.ny), lo, hi,
                                    args.nx, args.ny, args.dt, fluid_fn=fluid_fn, inflow_only=True)
    source = lambda params, x: sample(params["omega"], x)
    solver = WoStGradientIntegrator(
        empty_sphere, zero, source, 2, neumann_surface=neumann,
        source_takes_params=True, eps=args.eps, max_steps=4000,
        control_fn=lambda params, x: sample(params["pilot"], x), control_takes_params=True,
    )
    pilot_solver = WoStIntegrator(
        empty_sphere, zero, source, 2, neumann_surface=neumann,
        source_takes_params=True, eps=args.eps, max_steps=4000,
    )
    pilot = np.zeros((args.ny, args.nx), np.float32)
    omega = jnp.zeros((args.ny, args.nx), jnp.float32)
    dye = jnp.zeros((2, args.ny, args.nx), jnp.float32)
    force_cos, force_sin = (jnp.asarray(mode, jnp.float32) for mode in forcing_modes(X, Y, fluid))
    incoming_flux = np.cumsum(np.maximum(baseline[:, 0, 0], 0) * dy)
    if incoming_flux[-1] <= 0:
        raise RuntimeError("No positive inflow for the requested wall flux")
    inlet_y = np.interp([.30, .65], incoming_flux/incoming_flux[-1], ys)
    dyes_in = [jnp.asarray(np.exp(-.5*((ys-y)/.05)**2) * fluid[:, 0], jnp.float32) for y in inlet_y]
    dye = dye.at[:, :, 0].set(jnp.stack(dyes_in)*(baseline[:, 0, 0] > 0)[None])
    dye_advects = [make_transport(points, solid, inlet, lo, hi, args.nx, args.ny,
                                  args.dt, fluid_fn=fluid_fn, inflow_only=True)[1] for inlet in dyes_in]
    counts = base_counts.astype(np.int64)
    frames_omega, frames_dye, frames_velocity, times, cfles, circulation = [], [], [], [], [], []
    simulation_start = time.perf_counter()
    for step in range(args.steps+1):
        if step == 0 or args.forcing_strength == 0:
            # Zero initial/source vorticity gives exactly zero perturbation.
            values, count = np.zeros_like(baseline_values), np.zeros_like(base_counts)
        else:
            pilot_count = np.zeros_like(base_counts)
            if args.pilot_walks and len(pilot_positions):
                # Independent stream from the same omega; fixed before the gradient
                # solve, so the control stays zero-mean. Elsewhere the pilot is 0.
                scalar, pilot_count = checked_solve(
                    pilot_solver, {**geometry, "omega": omega}, pilot_positions,
                    args.pilot_walks, args.seed+args.steps+1+step)
                pilot[pilot_mask] = scalar
            values, count = checked_gradient(
                solver, {**geometry, "omega": omega, "pilot": jnp.asarray(pilot)},
                positions, args.walks, args.seed+1+step)
            count = count + pilot_count
        velocity = reconstruct(baseline_values + values)
        if step % args.save_every == 0 or step == args.steps:
            frames_omega.append(np.asarray(omega))
            frames_dye.append(np.asarray(dye))
            frames_velocity.append(velocity)
            times.append(step*args.dt)
        cfles.append(float(np.max(np.abs(velocity[..., 0])*args.dt/dx + np.abs(velocity[..., 1])*args.dt/dy)))
        circulation.append(float(np.sum(np.asarray(omega))*dx*dy))
        counts += count
        if step % 20 == 0:
            print(f"step {step}/{args.steps}, t={step*args.dt:.2f}, "
                  f"peak |omega|={float(jnp.max(jnp.abs(omega))):.3f}, "
                  f"CFL={cfles[-1]:.2f}, elapsed={time.perf_counter()-simulation_start:.1f}s", flush=True)
        if step < args.steps:
            omega = advect(omega, jnp.asarray(velocity))
            phase = 2*np.pi*(step+.5)*args.dt/args.forcing_period
            omega += args.dt*args.forcing_strength*(np.cos(phase)*force_cos - np.sin(phase)*force_sin)
            dye = jnp.stack([fn(field, jnp.asarray(velocity)) for fn, field in zip(dye_advects, dye)])
            # Prescribe clean fluid on any right-edge backflow; otherwise let material leave.
            incoming = jnp.asarray(velocity[:, -1, 0] < 0)
            omega = omega.at[:, -1].set(jnp.where(incoming, 0., omega[:, -1]))
            dye = dye.at[:, :, -1].set(jnp.where(incoming[None], 0., dye[:, :, -1]))
            if not bool(jnp.all(jnp.isfinite(omega))) or not bool(jnp.all(jnp.isfinite(dye))):
                raise RuntimeError("Nonfinite transported field")
    np.savez_compressed(output / "volume.npz", omega=frames_omega, dye=frames_dye,
                        velocity=frames_velocity, times=times, xs=xs, ys=ys, sdf=wall_sdf,
                        baseline=baseline, baseline_flux=fluxes, circulation=circulation, cfl=cfles)
    deep_cavity = fluid & cavity(X, Y)
    total_dye = np.asarray(frames_dye).sum(axis=1)
    stats = {"config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
             "backend": jax.default_backend(), "device": str(jax.devices()[0]),
             "dye_inlet_y": inlet_y.tolist(), "fluid_grid_points": int(fluid.sum()), "gradient_points": int(solve_mask.sum()),
             "pilot_points": int(pilot_mask.sum()),
             "termination_counts": counts.tolist(),
             "baseline_flux_mean": float(fluxes.mean()),
             "baseline_flux_relative_rmse": float(np.sqrt(np.mean((fluxes-args.flux)**2))/args.flux),
             "max_cfl": max(cfles), "seconds": time.perf_counter()-start,
             "max_solid_vorticity": float(np.max(np.abs(np.asarray(frames_omega)[:, ~fluid]), initial=0.)),
             "max_solid_dye": float(np.max(np.abs(np.asarray(frames_dye)[:, :, ~fluid]), initial=0.)),
             "final_deep_cavity_mean_dye": float(total_dye[-1, deep_cavity].mean()) if deep_cavity.any() else None,
             "final_deep_cavity_fraction_above_0.05": float(np.mean(total_dye[-1, deep_cavity] > .05)) if deep_cavity.any() else None,
             "approximations": "Externally forced inviscid slip-wall model; cached noisy harmonic background; "
             "one-cell velocity extension/projection; bilinear RK2 transport with clipped wall "
             "backtraces; independent scalar pilot in end columns; numerical diffusion and "
             "Monte Carlo divergence noise remain."}
    (output / "metrics.json").write_text(json.dumps(stats, indent=2)+"\n")
    print(json.dumps(stats, indent=2), flush=True)


def dye_rgb(dye):
    """Cyan and coral passive tracers on a dark background; density mapped consistently."""
    a, b = 1-np.exp(-3*dye[0]), 1-np.exp(-3*dye[1])
    background = np.array([.035, .055, .09])
    cyan, coral = np.array([.10, .85, .95]), np.array([1., .30, .45])
    rgb = background + a[..., None]*(cyan-background) + b[..., None]*(coral-background)
    return np.clip(rgb, 0, 1)


def render(output):
    from utils.video import video_writer

    data = np.load(output / "volume.npz")
    config = json.loads((output / "metrics.json").read_text())["config"]
    scene_title = config.get("scene") or "Circle-wave channel"
    driven = config.get("forcing_strength", 0) > 0
    xs, ys, sdf = data["xs"], data["ys"], data["sdf"]
    omega, dye, times = data["omega"], data["dye"], data["times"]
    extent = (xs[0], xs[-1], ys[0], ys[-1])
    solid = sdf >= 0
    wall_grid = vis.image_grid(sdf.shape, extent)
    wall_grid["sdf"] = sdf.ravel()
    edge = wall_grid.contour([0.], scalars="sdf")
    solid_region = wall_grid.clip_scalar(scalars="sdf", value=0., invert=False)
    # Draw the solid and then its outline just in front of the field plane.
    offset = 1e-5 * wall_grid.length
    solid_region.translate((0., 0., offset), inplace=True)
    edge.translate((0., 0., 2 * offset), inplace=True)
    lim = max(float(np.max(np.abs(omega))), 1e-6)

    def colors(i):
        return (255 * dye_rgb(dye[i])).astype(np.uint8)

    def decorate(p):
        if solid_region.n_cells:
            p.add_mesh(solid_region, color="#d7dbe0", lighting=False)
        if edge.n_points:
            p.add_mesh(edge, color="#687689")
        for x in (xs[0], xs[-1]):
            p.add_mesh(pv.Line((x, ys[0], 3 * offset), (x, ys[-1], 3 * offset)), color="#efae45", line_width=3)
        vis.xy_view(p)

    label = "Driven cavity mixing" if driven else "Unforced throughflow"
    with Scene((4, 1), (1200, 1200)) as p:
        for row, i in enumerate(np.linspace(0, len(times)-1, 4).astype(int)):
            p.subplot(row, 0)
            vis.add_field(p, colors(i), extent, "dye", rgb=True)
            decorate(p)
            p.add_text(f"{label}, t = {times[i]:.2f}  |  Dirichlet walls, Neumann ends (gold)",
                       font_size=10, color="black")
        p.screenshot(output / "snapshots.png")

    with Scene((2, 1), (1120, 720)) as p:
        rgb = vis.add_field(p, colors(0), extent, "dye", rgb=True)
        decorate(p)
        p.subplot(1, 0)
        vort = vis.add_field(p, np.where(solid, np.nan, omega[0]).astype(float), extent,
                             "vorticity", cmap="RdBu_r", clim=(-lim, lim))
        decorate(p)
        p.subplot(0, 0)
        with (video_writer(output / "fluid.mp4", p.window_size, 24) as write_frame,
              video_writer(output / "fluid.gif", (560, 360), 12) as write_gif):
            for i, t in enumerate(times):
                rgb[:] = colors(i).reshape(-1, 3)
                vort[:] = np.where(solid, np.nan, omega[i]).ravel()
                p.add_text(f"{scene_title}, {label}, t = {t:.2f}  |  cyan / coral passive dye",
                           name="time", font_size=11, color="black")
                frame = p.screenshot()
                write_frame(frame)
                if i % 2 == 0:
                    write_gif(frame[::2, ::2])

    base = np.where(solid[..., None], np.nan, data["baseline"])
    with Scene((1, 2), (1440, 500)) as p:
        vis.add_field(p, np.linalg.norm(base, axis=-1), extent, "harmonic throughflow speed")
        vis.add_streamlines(p, base[..., 0], base[..., 1], extent)
        decorate(p)
        p.subplot(0, 1)
        from examples.charts import chart_xy, series
        chart = chart_xy(p.renderer, "x", "flow rate")
        chart.SetTitle("Flux diagnostic")
        series(chart, xs, data["baseline_flux"], "steelblue", 2, label="Integrated grid velocity")
        line = series(chart, xs, np.full_like(xs, config["flux"]), "orange", 2,
                      label="Wall streamfunction difference")
        line.GetPen().SetLineType(line.GetPen().DASH_LINE)
        chart.SetShowLegend(True)
        p.screenshot(output / "baseline.png")


def add_options(parser):
    add_factory(parser, "scene")
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--solve", action="store_true", help="solve and render")
    stage.add_argument("--render", action="store_true", help="render saved arrays only")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--nx", type=int, default=173)
    parser.add_argument("--ny", type=int, default=67)
    parser.add_argument("--steps", type=int, default=900)
    parser.add_argument("--dt", type=float, default=.012)
    parser.add_argument("--walks", type=int, default=512)
    parser.add_argument("--baseline-walks", type=int, default=32768)
    parser.add_argument("--pilot-walks", type=int, default=64, help="independent scalar walks for the control; 0 disables")
    parser.add_argument("--pilot-columns", type=int, default=3, help="solved columns per end that get a pilot control")
    parser.add_argument("--flux", type=float, default=.35)
    parser.add_argument("--forcing-strength", type=float, default=40., help="vorticity injection per unit time; 0 disables stirring")
    parser.add_argument("--forcing-period", type=float, default=3.6)
    parser.add_argument("--eps", type=float, default=1e-4)
    parser.add_argument("--save-every", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20261020)


def circle_wave(flux):
    surface = lipschitzImplicit(lipschitz_bound=1., fn=walls, level_set=0., dim=2)
    wave = dict(center=jnp.array([0., TOP]), thickness=THICKNESS, radius=RADIUS)
    return dict(wall_surface=surface, wall_params=wave,
                ends=dict(min_corner=jnp.array(LO), max_corner=jnp.array(HI)),
                boundary=lambda x: psi_boundary(wave, x, flux), control=lambda x: pilot_psi(wave, x, flux),
                forcing_modes=cavity_forcing_modes,
                cavity=lambda x, y: (np.abs(y) > .4) & (x > PERIOD/4) & (x < HI[0]-PERIOD/4))


def run_scene(args, parser):
    if min(args.nx, args.ny) < 9 or min(args.steps, args.walks, args.baseline_walks, args.save_every) < 1:
        parser.error("grid dimensions must be >=9 and step/sample counts positive")
    if not all(np.isfinite(v) and v > 0 for v in (args.dt, args.flux, args.eps, args.forcing_period)):
        parser.error("dt, flux, eps and forcing-period must be finite and positive")
    if not np.isfinite(args.forcing_strength) or args.forcing_strength < 0:
        parser.error("forcing-strength must be finite and nonnegative")
    if args.pilot_walks < 0 or args.pilot_columns < 0:
        parser.error("pilot-walks and pilot-columns must be nonnegative")
    output = args.output or out_dir(geometry_name(args, "scene", "fluid_circle_wave"))
    output.mkdir(parents=True, exist_ok=True)
    if not args.render:
        problem = factory_value(args, "scene", circle_wave, flux=args.flux)
        check_surface((problem["wall_surface"], problem["wall_params"]), 2, "signed_value", "empty_sphere", "step_policy", "normal_at")
        solve(args, output, **problem)
    render(output)
    print(f"Saved {output}")
