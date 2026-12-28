"""Shared 2D Monte Carlo fluid (vorticity / stream function, after Rioux-Lavoie
et al. 2022) for the fluid examples: an inflow profile (Jet)
enters at the left edge x = lo[0].

Each step solves -Lap psi = omega with the example's Dirichlet psi (constant on
every wall, so walls are streamlines) and gets u = (d psi/dy, -d psi/dx) at
every grid point from WoSGradientIntegrator. omega lives on the grid, enters
the walk as the source term through params (no retrace per step), and is
advected semi-Lagrangian (RK2 backtrace). The inlet column keeps the inflow
vorticity; grid points outside the domain stay at 0.

no_slip=True adds a wall vorticity source (Chorin-style vortex sheet): in a
band of `wall_cells` cells along the walls, omega += -alpha u_t / band each
step, with u_t the smoothed tangential slip. wall optionally supplies a (surface, params) pair for the
no-slip walls (default: the whole domain boundary; leave out inlet/outlet). It cancels slip, so walls shed
vorticity, which the inviscid model alone never does.

Outputs in outputs/renders/wos/<name>/: volume.npz (omega and norm(u) per step),
bc.png, frame.png and a 20 s fluid.mp4 (600 steps at 30 fps).
"""
from pathlib import Path
import tempfile
import time
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.ndimage import map_coordinates

from examples.wos.common import load_volume, out_dir, plot_bc, volume_path
from sphereWalker import WoSGradientIntegrator
from surfaces.queries import EmptySphereQuery
from examples.geometry import (
    BoxWithoutObstacle, armadillo_outline, crescent_field, jet_star, primitive, split_ring, staggered_crescents,
)
from utils.factories import check_surface, factory_value, geometry_name


class Jet(NamedTuple):
    """Inflow u_x(y) = U + J sech^2(y / delta) for |y| <= halfwidth."""
    U: float = .3
    J: float = 1.2
    delta: float = .07
    halfwidth: float = 1.

    def psi(self, y):
        """Stream function of the inflow, constant beyond the inlet walls."""
        y = jnp.clip(y, -self.halfwidth, self.halfwidth)
        return self.U * y + self.J * self.delta * jnp.tanh(y / self.delta)

    def omega(self, y):
        s = 1. / jnp.cosh(y / self.delta)
        return jnp.where(jnp.abs(y) <= self.halfwidth,
                         2. * self.J / self.delta * s * s * jnp.tanh(y / self.delta), 0.)


    label = "inlet: jet u_x = U + J sech^2(y/d)"


def make_transport(points, solid, inlet, lo, hi, nx, ny, dt, *, fluid_fn=None, inflow_only=False):
    """(sample, advect) on an (ny, nx) grid. sample: bilinear lookup clamped at
    the edges. advect: semi-Lagrangian step with an RK2 backtrace; the inlet
    column is reset to `inlet` (it lies on the domain edge, so after masking).
    With inflow_only=True, prescribe inlet data only where the left velocity
    points into the domain. Outflow and stagnation retain the transported field.
    Optional fluid_fn(x) clips a segment with a solid endpoint to its last fluid
    point by bisection. This is a grid transport guard, not a certified ray query:
    a thin obstacle between two fluid endpoints can still be missed.
    """
    def sample(grid, x):
        col = (x[0] - lo[0]) / (hi[0] - lo[0]) * (nx - 1)
        row = (x[1] - lo[1]) / (hi[1] - lo[1]) * (ny - 1)
        return map_coordinates(grid, [row, col], order=1, mode="nearest")

    @jax.jit
    def advect(omega, vel):
        def clip_segment(start, end):
            if fluid_fn is None:
                return end

            def bisect(_, bracket):
                low, high = bracket
                middle = .5*(low+high)
                inside = fluid_fn(start + middle*(end-start))
                return jnp.where(inside, middle, low), jnp.where(inside, high, middle)

            low, _ = jax.lax.fori_loop(0, 12, bisect, (0., 1.))
            fraction = jnp.where(fluid_fn(end), 1., low)
            return start + fraction*(end-start)

        def back(x):
            u = jnp.stack([sample(vel[..., 0], x), sample(vel[..., 1], x)])
            raw_mid = x - .5 * dt * u
            mid = clip_segment(x, raw_mid)
            foot = x - dt * jnp.stack([sample(vel[..., 0], mid), sample(vel[..., 1], mid)])
            foot = clip_segment(mid, foot)
            if fluid_fn is not None:
                foot = jnp.where(fluid_fn(raw_mid), foot, mid)
            return foot
        new = jax.vmap(lambda x: sample(omega, back(x)))(points).reshape(ny, nx)
        new = jnp.where(solid, 0., new)
        incoming = (vel[:, 0, 0] > 0) if inflow_only else jnp.ones(ny, dtype=bool)
        left = jnp.where(incoming, inlet, new[:, 0])
        return new.at[:, 0].set(jnp.where(solid[:, 0], 0., left))

    return sample, advect


def open_boundaries(vel, inlet_velocity, solid):
    """Fill the unsolved inlet and outlet columns of an (ny, nx, 2) velocity
    grid: the known inflow at x = lo[0], zero-gradient outflow at x = hi[0]."""
    vel = vel.at[:, 0].set(jnp.where(solid[:, 0, None], 0., inlet_velocity))
    return vel.at[:, -1].set(jnp.where(solid[:, -1, None], 0., vel[:, -2]))


def run(name, surface, geometry, psi_boundary, inflow, lo, hi, *, nx, ny, title, info, stages,
        steps=600, dt=.012, n_walks=64, eps=1e-3, no_slip=False, wall=None, wall_cells=3,
        alpha=.5, max_active_states=1 << 20, n_compactions=0, init_reach=.5, paired=False,
        initial_jet_front=None):
    """surface supplies signed_value, empty_sphere and step_policy for the fluid domain.
    psi_boundary(x): Dirichlet psi, use inflow.psi(y) on the inlet and outlet.
    initial_jet_front limits the initial vorticity to x <= initial_jet_front.
    """
    if initial_jet_front is not None and not lo[0] <= initial_jet_front < hi[0]:
        raise ValueError("initial_jet_front must lie in the channel before the outlet")
    domain = surface.signed_value
    xs, ys = np.linspace(lo[0], hi[0], nx), np.linspace(lo[1], hi[1], ny)
    X, Y = np.meshgrid(xs, ys)  # image[row=y, col=x]
    points = jnp.asarray(np.stack([X.ravel(), Y.ravel()], 1), jnp.float32)
    sdf = np.asarray(jax.vmap(lambda p: domain(geometry, p))(points)).reshape(ny, nx)
    fluid = sdf <= 0
    solid = jnp.asarray(~fluid)
    if no_slip:
        cell = (hi[0] - lo[0]) / (nx - 1)
        band = wall_cells * cell
        wall_surface, wall_params = (surface, geometry) if wall is None else wall

        def distance(p):
            return wall_surface.empty_sphere(wall_params, p, jnp.asarray(band, p.dtype))[1]
        in_band = fluid & (np.asarray(jax.vmap(distance)(points)).reshape(ny, nx) < band)
        # Tangent t = (n_y, -n_x) of the inward normal n = -grad sdf: walls below
        # the fluid get omega < 0 for flow in +x, as in a no-slip boundary layer.
        normal = -np.asarray(jax.vmap(lambda p: wall_surface.normal_at(wall_params, p))(points)).reshape(ny, nx, 2)
        tangent = np.stack([normal[..., 1], -normal[..., 0]], -1)
        tangent = np.where(np.isfinite(tangent), tangent, 0.)
    solve_mask = sdf.ravel() < -2 * eps  # gradient walks must start off the boundary
    inlet = inflow.omega(jnp.asarray(ys))
    # On x = lo[0] psi = inflow.psi(y), so u = d psi/dy; v = -d psi/dx is taken as 0.
    inlet_velocity = jnp.stack([jax.vmap(jax.grad(inflow.psi))(jnp.asarray(ys)),
                                jnp.zeros(ny)], -1)
    sample, advect = make_transport(points, solid, inlet, lo, hi, nx, ny, dt)

    def simulate():
        solver = WoSGradientIntegrator(
            EmptySphereQuery(lambda p, x, reach: surface.empty_sphere(p["geometry"], x, reach),
                             surface.step_policy), psi_boundary,
            lambda p, x: sample(p["omega"], x), dim=2, eps=eps, max_steps=4000,
            source_takes_params=True, paired=paired, control_fn=lambda x: inflow.psi(x[1]))
        pts = points[solve_mask]
        if not len(pts):
            raise ValueError("Grid has no interior solve points")
        options = dict(init_reach=init_reach, n_samples=n_walks, steps_between_refill=16,
                       max_active_states=min(pts.shape[0] * n_walks, max_active_states), jit_buck_size=1024,
                       n_compactions=n_compactions, compaction_mode="geometric")
        omega = jnp.where(solid, 0., inlet[:, None])
        if initial_jet_front is not None:
            omega = jnp.where(points[:, 0].reshape(ny, nx) <= initial_jet_front, omega, 0.)
        omegas, speeds = [], []
        start = time.perf_counter()
        for step in range(steps):
            solution = solver.integrate_batch({"geometry": geometry, "omega": omega}, pts,
                                              jax.random.PRNGKey(step), **options)
            grad = solution.w[:, 0]
            vel = np.zeros((ny * nx, 2), np.float32)
            vel[solve_mask] = np.stack([grad[:, 1], -grad[:, 0]], 1)
            vel = open_boundaries(jnp.asarray(vel.reshape(ny, nx, 2)), inlet_velocity, solid)
            omegas.append(np.asarray(omega, np.float16))
            speeds.append(np.asarray(jnp.linalg.norm(vel, axis=-1), np.float16))
            omega = advect(omega, vel)
            if no_slip:
                from scipy.ndimage import gaussian_filter
                slip = gaussian_filter(np.sum(np.asarray(vel) * tangent, -1), 2.)
                omega = omega - jnp.asarray(np.where(in_band, alpha * slip / band, 0.), omega.dtype)
            if step % 50 == 0:
                print(f"step {step}/{steps}  {time.perf_counter() - start:.0f}s  "
                      f"mean walk steps {float(solution.nSteps.mean()):.1f}")
        seconds = time.perf_counter() - start
        path = volume_path(name)
        with tempfile.TemporaryDirectory(dir=path.parent) as directory:
            temporary = Path(directory) / path.name
            np.savez_compressed(temporary, omega=np.stack(omegas), speed=np.stack(speeds),
                                seconds=seconds, n_walks=n_walks, dt=dt,
                                initial_jet_front=np.nan if initial_jet_front is None else initial_jet_front)
            temporary.replace(path)
        print(f"saved {path}  ({seconds:.0f}s)")

    def render():
        from utils.video import video_writer
        from examples import visualization as vis
        from examples.vtk_scene import Scene
        from scipy.ndimage import gaussian_filter

        data = load_volume(name)
        omega = data["omega"].astype(np.float32)
        # Per-point gradient noise grows like 1/distance near walls; smooth for display.
        speed = gaussian_filter(data["speed"].astype(np.float32), (0, 1.5, 1.5))
        mask = ~fluid
        # Fixed over the video: 99th percentile of the fluid values.
        lim = float(np.percentile(np.abs(omega[:, fluid]), 99))
        top = float(np.percentile(speed[:, fluid], 99))
        extent = (lo[0], hi[0], lo[1], hi[1])
        path = out_dir(name)
        edge = vis.contour(sdf, extent)
        height = 2 * (int(900 * (hi[1]-lo[1]) / (hi[0]-lo[0])) + 120)
        with Scene((2, 1), (1000, height)) as p:
            arrays = []
            for row, (field, cmap, clim, label) in enumerate([
                (omega, "RdBu_r", (-lim, lim), "vorticity"),
                (speed, "magma", (0., top), "speed norm(u), smoothed 1.5 cells"),
            ]):
                p.subplot(row, 0)
                arrays.append(vis.add_field(p, np.where(mask, np.nan, field[0]), extent,
                                            label, cmap=cmap, clim=clim))
                if edge.n_points:
                    p.add_mesh(edge, color="black")
                vis.xy_view(p)
            p.subplot(0, 0)
            with video_writer(path / "fluid.mp4", p.window_size, 30) as write_frame:
                for i in range(len(omega)):
                    for array, field in zip(arrays, (omega, speed)):
                        array[:] = np.where(mask, np.nan, field[i]).ravel()
                    p.add_text(f"{title}, {int(data['n_walks'])} walks/pt/step, t = {i * float(data['dt']):.2f}",
                               name="time", font_size=11, color="black")
                    still = path / "frame.png" if i == len(omega) * 2 // 3 else None
                    write_frame(p.screenshot(still))
        print(f"saved {path / 'frame.png'} and fluid.mp4 ({len(omega)} frames)")

        plot_bc(name, domain, psi_boundary, extent, params=geometry, cmap="coolwarm",
                info=["Euler, vorticity form: omega_t + u . grad omega = 0",
                      "-Lap psi = omega, u = (d psi/dy, -d psi/dx) by gradient WoS",
                      *info, inflow.label])

    solve_now, render_now = stages
    if solve_now:
        simulate()
    if render_now:
        render()


def obstacle_jet(args, grid=(128, 64), steps=3, walks=64):
    """Short jet run with the neural armadillo as the default obstacle."""
    nx, ny = grid
    if min(nx, ny) < 3 or steps < 1 or walks < 2 or walks % 2:
        raise ValueError("jet requires grid sizes >= 3, positive steps, and a positive even walk count")
    # Match the channel blockage of the radius-0.35 gallery star.
    obstacle = check_surface(
        factory_value(args, "obstacle", lambda: armadillo_outline(scale=.36, interval_representation="endpoints")),
        2, "signed_value", "empty_sphere", "step_policy",
    )
    name = geometry_name(args, "obstacle", "jet") if args.obstacle else "armadillo_jet_scale0.36"
    scene = channel_jet(obstacle, f"{name}_{nx}x{ny}_{steps}f_{walks}w_upstream",
                        args.obstacle or "the neural armadillo")
    # Shrink the buffer as the last walks finish to avoid evaluating mostly empty batches.
    scene.update(nx=nx, ny=ny, steps=steps, n_walks=walks, paired=True,
                 max_active_states=16_384, n_compactions=4, init_reach=.125)
    return scene


def channel_jet(pair, name, label):
    lo, hi = (-1.5, -1.), (2.5, 1.)
    jet = Jet(U=.3, J=1.2, delta=.07, halfwidth=1.)

    obstacle, params = pair
    surface = BoxWithoutObstacle(obstacle)
    geometry = {"box": {"min_corner": jnp.array(lo), "max_corner": jnp.array(hi)}, "obstacle": params}

    def psi_boundary(x):
        # Walk termination uses field residuals; label the active branch of the domain field.
        on_obstacle = surface.obstacle_boundary(geometry, x)
        return jnp.where(on_obstacle, 0., jet.psi(x[1]))

    return dict(name=name, surface=surface, geometry=geometry, psi_boundary=psi_boundary, inflow=jet,
                lo=lo, hi=hi, nx=320, ny=160, initial_jet_front=-.75, title=f"jet past {label}",
                info=["Dirichlet psi = U y + J d tanh(y/d) on the channel, 0 on the obstacle"])


def split_ring_jet(nx=1024, ny=512, steps=800, walks=48):
    """Drive flow through the split ring using the inlet flux over its first slot."""
    obstacle, params = split_ring()
    name = f"split_ring_throughflow_{nx}x{ny}_{steps}f_{walks}w"
    scene = channel_jet((obstacle, params), name, "the split ring with through-flow")
    surface, geometry, jet = scene["surface"], scene["geometry"], scene["inflow"]
    upstream = params["upstream"]
    lower, upper = upstream["min_corner"][1], upstream["max_corner"][1]
    psi_lower, psi_upper = jet.psi(lower), jet.psi(upper)
    inlet_mid = (lower + upper) / 2
    outlet = params["downstream"]
    outlet_mid = (outlet["min_corner"][1] + outlet["max_corner"][1]) / 2
    center = params["inner"]["center"]
    island = params["island"]
    island_extent = jnp.linalg.norm(island["center"] - center) + island["radius"]
    island_cutoff = (island_extent + params["inner"]["radius"]) / 2

    def psi_boundary(x):
        # This separator crosses the annulus only inside the two slots.
        blend = jnp.clip((x[0] - center[0] + .22) / .44, 0., 1.)
        split_y = inlet_mid + blend * (outlet_mid - inlet_mid)
        bank_psi = jnp.where(x[1] > split_y, psi_upper, psi_lower)
        on_island = jnp.linalg.norm(x - center) < island_cutoff
        solid_psi = jnp.where(on_island, (psi_lower + psi_upper) / 2, bank_psi)
        return jnp.where(surface.obstacle_boundary(geometry, x), solid_psi, jet.psi(x[1]))

    scene.update(psi_boundary=psi_boundary,
                 info=["Separate constants on the two banks prescribe the flux through both slots",
                       "The island streamfunction is the midpoint of the two bank values"],
                 nx=nx, ny=ny, steps=steps, dt=.025, n_walks=walks)
    return scene


def analytic_crescent_jet(nx=192, ny=96, steps=200, walks=48, initial_jet_front=-.75):
    """Drive the inlet flux across the center gap between the two crescents."""
    if min(nx, ny) < 3 or steps < 1 or walks < 1:
        raise ValueError("Use grid sizes >= 3, positive steps, and positive walks")
    initial = "full" if initial_jet_front is None else f"front{initial_jet_front}"
    name = f"analytic_crescents_throughflow_{nx}x{ny}_{steps}f_{walks}w_{initial}"
    obstacle, params = staggered_crescents()
    scene = channel_jet((obstacle, params), name, "analytic staggered crescents")
    surface, geometry, jet = scene["surface"], scene["geometry"], scene["inflow"]
    inner = params["inner"]
    # The upper intersection of the cutout circle with x = 0 bounds the center gap.
    gap_halfwidth = inner["center"][1] + jnp.sqrt(inner["radius"]**2 - inner["center"][0]**2)
    bank_psi = jet.psi(gap_halfwidth)

    def psi_boundary(x):
        on_upper = crescent_field(params, x) <= crescent_field(params, -x)
        solid_psi = jnp.where(on_upper, bank_psi, -bank_psi)
        return jnp.where(surface.obstacle_boundary(geometry, x), solid_psi, jet.psi(x[1]))

    scene.update(psi_boundary=psi_boundary,
                 info=["Separate constants on the crescents prescribe the inlet flux across the center gap"],
                 nx=nx, ny=ny, steps=steps, n_walks=walks, dt=.025,
                 initial_jet_front=initial_jet_front)
    return scene


ANALYTIC_JET_SHAPES = ("disk", "square", "capsule", "star", "analytic_crescents", "split_ring")


def analytic_gallery_jet(shape):
    """Full-resolution upstream-start scene for a gallery obstacle."""
    if shape == "analytic_crescents":
        return analytic_crescent_jet(nx=1024, ny=512, steps=800)
    if shape == "split_ring":
        return split_ring_jet()
    if shape == "star":
        obstacle = jet_star()
    else:
        primitive_name = {"disk": "ball", "square": "box", "capsule": "capsule"}.get(shape)
        if primitive_name is None:
            raise ValueError(f"Unknown analytic jet shape {shape!r}")
        obstacle = primitive(primitive_name, 2, .35)
    scene = channel_jet(obstacle, f"gallery_{shape}_jet_1024x512_800f", shape.replace("_", " "))
    scene.update(nx=1024, ny=512, steps=800, dt=.025, n_walks=48)
    return scene
