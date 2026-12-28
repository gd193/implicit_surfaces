"""Passive smoke past an implicit obstacle with zero potential on the obstacle and outer box.

python -m examples.fluids.d3.vorticity smoke --grid 64 --steps 240 --continuous-smoke --advection rk4
Use --render with the same --name to render a saved simulation.
"""

import jax
import jax.numpy as jnp
import numpy as np
from examples.fluids.d3.vorticity.interior import make_grid_gradient, ring_vorticity, run3d
from examples.fluids.d3.grid import sample_vector_grid
from examples.geometry import BoxWithoutObstacle, torus
from utils.factories import add_factory, check_surface, factory_value, geometry_name

MAJOR, MINOR = .65, .18
COLUMN_RADIUS, COLUMN_BOTTOM, COLUMN_TOP = .85, -1.35, -.55
COLUMN_RING_HEIGHT, COLUMN_RING_CORE, COLUMN_CIRCULATION = -.75, .20, 1.5

def column_vorticity(points: np.ndarray) -> np.ndarray:
    """One broad +z ring transports the filled column toward the obstacle."""
    return ring_vorticity(points, (0., 0., COLUMN_RING_HEIGHT), (0., 0., 1.),
                          COLUMN_RADIUS, COLUMN_RING_CORE, COLUMN_CIRCULATION)


def column_dye(points: np.ndarray) -> np.ndarray:
    """Unit-density cylinder with a one-voxel-scale smooth edge, below z=0."""
    radial = np.linalg.norm(points[:, :2], axis=-1)
    clearance = np.minimum.reduce((COLUMN_RADIUS-radial,
                                  points[:, 2]-COLUMN_BOTTOM, COLUMN_TOP-points[:, 2]))
    edge = np.clip(clearance/.06, 0., 1.)
    density = edge*edge*(3.-2.*edge)
    return np.stack((density, np.zeros_like(density)), axis=-1)


@jax.jit
def column_values(velocity, dye, lower, spacing, obstacle_height):
    density = dye.sum(axis=-1)
    z = lower[2]+jnp.arange(density.shape[2])*spacing[2]
    mass = jnp.maximum(density.sum(), 1e-12)
    return jnp.stack((jnp.sum(density*z[None, None, :])/mass,
        jnp.sum(density*velocity[..., 2])/mass,
        jnp.sum(jnp.where(z[None, None, :] > obstacle_height, density, 0.))/mass,
        jnp.max(jnp.where(density > .1, jnp.linalg.norm(velocity, axis=-1), 0.)),
        jnp.count_nonzero(density > .5)/density.size))


def torus_probes(clearance: float = .03, n: int = 16) -> tuple[np.ndarray, np.ndarray]:
    phi, theta = np.meshgrid(np.arange(n) * 2 * np.pi / n,
                             np.arange(n) * 2 * np.pi / n, indexing="ij")
    normals = np.stack([np.cos(theta) * np.cos(phi), np.cos(theta) * np.sin(phi),
                        np.sin(theta)], -1).reshape(-1, 3)
    centers = MAJOR * np.stack([np.cos(phi), np.sin(phi), np.zeros_like(phi)], -1).reshape(-1, 3)
    points = centers+MINOR*normals
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
    return points+clearance*normals, normals


def aperture_probes(n: int = 64) -> np.ndarray:
    """Equal-area deterministic disk quadrature, avoiding the Dirichlet rim."""
    radius = (MAJOR - MINOR) * np.sqrt((np.arange(n) + .5) / n)
    phi = np.arange(n) * np.pi * (3 - np.sqrt(5))
    return np.stack([radius * np.cos(phi), radius * np.sin(phi), np.zeros(n)], -1)


@jax.jit
def torus_values(velocity, dye, lower, spacing):
    def sample(points):
        return jax.vmap(lambda x: sample_vector_grid(velocity, x, lower, spacing))(
            jnp.asarray(points, velocity.dtype))
    probes, normals = torus_probes()
    disk = aperture_probes()
    reflected = velocity[:, :, ::-1] * jnp.array([1., 1., -1.], velocity.dtype)
    box = jnp.concatenate([velocity[0].ravel(), velocity[-1].ravel(), velocity[:, 0].ravel(),
        velocity[:, -1].ravel(), velocity[:, :, 0].ravel(), velocity[:, :, -1].ravel()])
    return jnp.stack((jnp.sqrt(jnp.mean((velocity-reflected)**2)),
        jnp.sqrt(jnp.mean(jnp.sum(sample(probes)*jnp.asarray(normals), axis=-1)**2)),
        jnp.pi*(MAJOR-MINOR)**2*sample(disk)[:, 2].mean(),
        jnp.sqrt(jnp.mean(box**2)), jnp.sum(dye[..., 0])*jnp.prod(jnp.asarray(spacing)),
        jnp.sum(dye[..., 1])*jnp.prod(jnp.asarray(spacing))))


def add_options(parser):
    add_factory(parser, 'obstacle')
    parser.add_argument('--probe-height', type=float, help='z threshold for the smoke mass fraction')
    parser.add_argument('--name', help='output directory name')
    parser.add_argument('--render', action='store_true', help='render the saved run without simulating')
    parser.add_argument('--cutaway', action='store_true',
                        help='hide the camera-facing half of the smoke and obstacle when rendering')
    parser.add_argument('--render-frames', type=int, default=240)
    parser.add_argument('--frame-stride', type=int, default=1,
                        help='save every k-th visualization frame; always save the last frame')
    parser.add_argument('--grid', type=int, default=32)
    parser.add_argument('--steps', type=int, default=2)
    parser.add_argument('--walks', type=int, default=128)
    parser.add_argument('--source-samples', type=int, default=1024)
    parser.add_argument('--max-steps', type=int, default=8)
    parser.add_argument('--max-active-states', type=int, default=65536)
    parser.add_argument('--dt', type=float, default=.02)
    parser.add_argument('--advection', choices=('euler', 'rk4'), default='euler')
    parser.add_argument('--continuous-smoke', action='store_true',
                        help='replenish the smoke cylinder after each advection; no velocity forcing')
    parser.add_argument('--flow-scale', type=float, default=1.,
                        help='scale the initial vortex-ring circulation and velocity')


def run_scene(args, parser, *, make_gradient=make_grid_gradient, name_suffix='smoke'):
    if not np.isfinite(args.flow_scale) or args.flow_scale <= 0:
        parser.error('--flow-scale must be positive and finite')
    if (args.grid < 4 or min(args.steps,
                            args.max_steps, args.max_active_states, args.render_frames, args.frame_stride) < 1
            or not np.isfinite(args.dt) or args.dt <= 0):
        parser.error('grid >= 4, positive counts, and a positive finite dt required')
    if args.walks < 2 or args.walks % 2:
        parser.error('--walks must be positive and even for mirrored walks')
    if args.max_active_states < 2:
        parser.error('--max-active-states must fit both legs of a pair')
    pairs = args.walks // 2
    if args.source_samples < pairs or args.source_samples % pairs:
        parser.error('--source-samples must be a positive multiple of the number of walk pairs')

    extent = 1.5
    obstacle, obstacle_params = check_surface(
        factory_value(args, "obstacle", lambda: torus(MAJOR, MINOR)), 3, "signed_value", "empty_sphere", "step_policy")
    surface = BoxWithoutObstacle(obstacle)
    params = {"obstacle": obstacle_params,
              "box": dict(min_corner=-jnp.ones(3)*extent, max_corner=jnp.ones(3)*extent)}
    height = args.probe_height if args.probe_height is not None else (MINOR if args.obstacle is None else 0.)
    label = args.obstacle or 'torus'

    def omega0(points):
        return args.flow_scale * column_vorticity(points)

    def measure(velocity, dye, lower, spacing):
        names = ('smoke_center_z', 'smoke_upward_speed', 'smoke_above_probe_height',
                 'smoke_max_speed', 'smoke_dense_fraction')
        stats = dict(zip(names, map(float, column_values(velocity, dye, lower, spacing, height)), strict=True))
        if args.obstacle is None:
            names = ('symmetry_rms', 'near_torus_normal_rms', 'aperture_flux',
                     'box_layer_speed_rms', 'red_mass', 'blue_mass')
            stats.update(zip(names, map(float, torus_values(velocity, dye, lower, spacing)), strict=True))
        return stats

    metadata = dict(obstacle=label, probe_height=height, initial_flow_scale=args.flow_scale,
                    gradient_solver=make_gradient.__name__,
                    source_samples=args.source_samples, render_view_up=np.array([0., 0., 1.]))
    name = geometry_name(args, 'obstacle', name_suffix) if args.obstacle else f'torus_{name_suffix}'
    run3d(args.name or name, surface, params,
          (-extent,)*3, (extent,)*3, args.grid, omega0,
          title=f'Dirichlet WoS: smoke around {label}',
          steps=args.steps, dt=args.dt,
          n_walks=args.walks, max_steps=args.max_steps, eps=1e-4,
          make_gradient=make_gradient, paired=True, truncate=True, gradient_source_samples=args.source_samples // pairs,
          cell_centered=True, max_active_states=args.max_active_states,
          velocity_stride=1, advection_method=args.advection, dye0=column_dye,
          continuous_dye=args.continuous_smoke, smoke=True,
          diagnostics_fn=measure, rotate_camera=False, camera=(3., -4., 1.8),
          n_compactions=7, compaction_mode='geometric', refill_rounds=16,
          obstacle_metadata=metadata, render_frames=args.render_frames,
          frame_stride=args.frame_stride, render_cutaway=args.cutaway,
          stages=(not args.render, args.render))
