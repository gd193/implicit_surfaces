# Fluid examples

Run the modules from the repository root in the project environment. Movie rendering requires the ImageIO FFmpeg plugin. Taylor bounds on the neural twisted torus also require the `jnp_bounds` package from the vectorized autobounds project.

## 2D vorticity evolution

- `python -m examples.fluids.d2.vorticity star-channel` solves a 2D jet past a star with a Dirichlet streamfunction. The channel runner accepts an implicit surface, its parameters, and the boundary and inflow profiles.
- `python -m examples.fluids.d2.vorticity.jet_figure` writes a looping WebP preview and the final vorticity and speed fields as PNG and PDF in `assets/example_results/fluids/`. Choose `--shape star` (default), `disk`, `square`, `capsule`, `analytic_crescents`, or `split_ring`. Each obstacle uses its own cached 800-frame simulation on a 1024 × 512 grid, with 48 walks per point and a timestep of 0.025. Initial vorticity is confined to x ≤ −0.75. The inlet maintains its prescribed vorticity profile.
- `python -m examples.fluids.d2.vorticity curved-channel` solves a 2D circle-wave channel with Dirichlet walls and Neumann ends. It uses Walk on Stars for the harmonic background, vorticity perturbation, and independent scalar pilot.

To use your own 2D obstacle, supply a factory returning `(surface, params)`. The jet uses its `signed_value` and `empty_sphere` queries. Place the obstacle inside the channel, which spans x from −1.5 to 2.5 and y from −1 to 1. For example, this command moves a disk off the jet centerline.

```sh
python -m examples.fluids.d2.vorticity.jet_figure \
  --obstacle examples.geometry:sphere \
  --obstacle-kwargs '{"dim":2,"radius":0.3,"center":[-0.4,0.15]}'
```

The analytic crescent control uses two mirrored disk differences fitted to the
crescent sketch. Each crescent has a constant streamfunction. Their difference
matches the inlet flux across the center gap. The split ring sets its bank
values from the inlet slot and uses their midpoint on the island.

The default initial vorticity ends at x = −0.75, upstream of the obstacles.
For the crescent scene, pass `null` to start with the entire fluid seeded.
The inlet keeps the same vorticity profile in both cases.

```bash
python -m examples.fluids.d2.vorticity channel --solve \
  --scene examples.fluids.d2.vorticity.channel:analytic_crescent_jet
python -m examples.fluids.d2.vorticity channel --solve \
  --scene examples.fluids.d2.vorticity.channel:analytic_crescent_jet \
  --scene-kwargs '{"initial_jet_front":null}'
```

## 3D vorticity evolution

`python -m examples.fluids.d3.vorticity torus` and `twisted-torus` solve interior 3D flow. The shared runner takes a surface with signed-value and empty-sphere queries, a grid extent, and initial vorticity. It recovers velocity as the curl of a vector-potential gradient. Both scenes accept `--solve` and `--render`.

### Passive smoke

The default box contains a torus. Supply another obstacle with a surface factory.
The solver uses the smaller of the box and obstacle clearance at each walk step.
The torus aperture diagnostic belongs to the default torus setup. For a custom
obstacle, `--probe-height Z` measures the smoke mass fraction above a specified height
(default 0). Render a saved run with its output name.

```sh
python -m examples.fluids.d3.vorticity smoke \
  --obstacle examples.geometry:sphere --obstacle-kwargs '{"dim":3,"radius":0.5}' \
  --name sphere_smoke --probe-height 0.5 --grid 32 --steps 2
python -m examples.fluids.d3.vorticity smoke --name sphere_smoke --render
python -m examples.fluids.d3.vorticity smoke --obstacle examples.geometry:twisted_torus
```

Smoke uses one paired WoS gradient solve. Each pair evaluates the first-ball source once and launches two walks in opposite directions into the same buffer. Each leg counts toward `--walks`. The `--source-samples` budget counts distinct first-ball draws per query and must be a positive multiple of the number of pairs. Capped walks retain their accumulated source term with a zero remaining tail. The saved termination counts distinguish capped walks from boundary hits.

The earlier solver with a fused Warp first-ball kernel is runnable as a [separate prototype](../../prototypes/kernel_smoke/README.md).

## Velocity evolution with pressure projection

This formulation advects velocity and estimates a pressure gradient to project the velocity field. The current tree has no 2D or 3D example. Git commit `fc5a636^` contains the former 3D closed-domain and exterior buoyancy scenes under `examples/fluids/pressure_prototype/`.


## Custom flow problems

| Module and experiment | Geometry or problem supplied by the caller |
| --- | --- |
| `examples.fluids.d2.vorticity star-channel --obstacle ...` | A 2D obstacle. The jet retains its inlet profile and constant obstacle streamfunction. |
| `examples.fluids.d2.vorticity channel --scene ...` | Keyword arguments to `channel.run`, including the domain, parameters (`geometry`), streamfunction and inflow. The CLI sets `stages`. |
| `examples.fluids.d2.vorticity curved-channel --scene ...` | The factory receives `flux` from the CLI and returns `wall_surface`, `wall_params`, `ends`, `boundary`, `control`, `forcing_modes` and `cavity`. The wall supplies `normal_at` for tangential velocity reconstruction. See `curved_channel.circle_wave` for a complete example. |
| `examples.fluids.d3.vorticity interior --surface ...` | A 3D domain for random initial vorticity with zero wall potential. |
| `examples.fluids.d3.vorticity interior --scene ...` | Keyword arguments to `interior.run3d`, including geometry, grid bounds, initial vorticity and optional wall potential and diagnostics. The CLI sets `stages`. The built-in `interior.torus_jet` is one such factory. |
| `examples.fluids.d3.vorticity smoke --obstacle ...` | A 3D solid inside the smoke box. |

Pass factory keywords with `--scene-kwargs`, `--surface-kwargs` or `--obstacle-kwargs`.
For example, `python -m examples.fluids.d3.vorticity interior --scene examples.fluids.d3.vorticity.interior:torus_jet --scene-kwargs '{"minor":0.25}' --solve`
changes the torus and the wall circulation data together.
