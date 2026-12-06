# Fluid examples

Run the modules from the repository root in the project environment. Movie rendering requires the ImageIO FFmpeg plugin. Taylor bounds on the neural armadillo and twisted torus require the `jnp_bounds` package from the vectorized autobounds project.

## 2D vorticity evolution

The jet example uses the trained 2D armadillo outline centered at the origin and uniformly scaled by 0.36. It spans about 0.65 units vertically in the 2-unit-high channel, close to the star’s 0.63. The neural zero contour is a solid wall with constant streamfunction. The 2D obstacle jets initialize the inlet vorticity profile for x ≤ −0.75. Downstream fluid starts with zero vorticity and evolves by advection, while the inlet keeps its prescribed profile. Each Walk on Spheres step takes the smaller of the channel-wall clearance and the obstacle clearance from a degree-two Taylor bound on the MLP.

Run the three-step sanity check on a 128 × 64 grid with 64 walks per interior query. With a sibling checkout of `vectorized_autobounds`, the commands are

```sh
export PYTHONPATH="../vectorized_autobounds/src${PYTHONPATH:+:$PYTHONPATH}"
python -m examples.fluids.d2.vorticity jet --solve
python -m examples.fluids.d2.vorticity.jet_figure
```

The solve writes `omega` and `speed` to `outputs/renders/wos/armadillo_jet_scale0.36_128x64_3f_64w_upstream/volume.npz`. The figure command reads that volume and exports the final fields and a three-frame preview to `assets/example_results/fluids/`. Use `jet --grid NX NY --steps N --walks W --solve` to change the run size. Walks launch in pairs.

For the neural obstacle, pass `trust_region_update="damped_ratio"` to try the damped trust-region update. It scales the next width by the square root of the ratio of the uncapped polynomial radius to the current half-width, with the multiplier limited to [0.5, 2]. The current walk step uses the certified radius, and `grow_shrink` is the default update.

```sh
python -m examples.fluids.d2.vorticity jet --solve \
  --obstacle examples.geometry:armadillo_outline \
  --obstacle-kwargs '{"scale":0.36,"trust_region_update":"damped_ratio","interval_representation":"midpoint_radius"}'
```

When supplying a Taylor-bounded obstacle factory, set `interval_representation` to `"midpoint_radius"` or `"endpoints"`. The built-in jet scene specifies `"endpoints"`.

The figure command accepts `--shape disk`, `square`, `capsule`, `star`, or
`analytic_crescents`, or `split_ring` for the 1024 × 512 analytic jets. These run for 800 frames
with 48 walks per point and a timestep of 0.025. The separate
`python -m examples.fluids.d2.vorticity curved-channel` example uses Walk on Stars
with Dirichlet walls and Neumann ends.

To use your own 2D obstacle, supply a factory returning `(surface, params)`. The jet uses its `signed_value` and `empty_sphere` queries. Place the obstacle inside the channel, which spans x from −1.5 to 2.5 and y from −1 to 1. For example, this command moves a disk off the jet centerline.

```sh
python -m examples.fluids.d2.vorticity jet --solve \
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
python -m examples.fluids.d3.vorticity smoke --obstacle examples.geometry:twisted_torus \
  --obstacle-kwargs '{"interval_representation":"endpoints"}'
```

Smoke uses one paired WoS gradient solve. Each pair evaluates the first-ball source once and launches two walks in opposite directions into the same buffer. Each leg counts toward `--walks`. The `--source-samples` budget counts distinct first-ball draws per query and must be a positive multiple of the number of pairs. Capped walks retain their accumulated source term with a zero remaining tail. The saved termination counts distinguish capped walks from boundary hits.

The earlier solver with a fused Warp first-ball kernel is runnable as a [separate prototype](../../prototypes/kernel_smoke/README.md).

## Velocity evolution with pressure projection

This formulation advects velocity and estimates a pressure gradient to project the velocity field. The current tree has no 2D or 3D example. Git commit `fc5a636^` contains the former 3D closed-domain and exterior buoyancy scenes under `examples/fluids/pressure_prototype/`.


## Custom flow problems

| Module and experiment | Geometry or problem supplied by the caller |
| --- | --- |
| `examples.fluids.d2.vorticity jet --obstacle ...` | A 2D obstacle. The jet retains its inlet profile and constant obstacle streamfunction. |
| `examples.fluids.d2.vorticity channel --scene ...` | Keyword arguments to `channel.run`, including the domain, parameters (`geometry`), streamfunction and inflow. The CLI sets `stages`. |
| `examples.fluids.d2.vorticity curved-channel --scene ...` | The factory receives `flux` from the CLI and returns `wall_surface`, `wall_params`, `ends`, `boundary`, `control`, `forcing_modes` and `cavity`. The wall supplies `normal_at` for tangential velocity reconstruction. See `curved_channel.circle_wave` for a complete example. |
| `examples.fluids.d3.vorticity interior --surface ...` | A 3D domain for random initial vorticity with zero wall potential. |
| `examples.fluids.d3.vorticity interior --scene ...` | Keyword arguments to `interior.run3d`, including geometry, grid bounds, initial vorticity and optional wall potential and diagnostics. The CLI sets `stages`. The built-in `interior.torus_jet` is one such factory. |
| `examples.fluids.d3.vorticity smoke --obstacle ...` | A 3D solid inside the smoke box. |

Pass factory keywords with `--scene-kwargs`, `--surface-kwargs` or `--obstacle-kwargs`.
For example, `python -m examples.fluids.d3.vorticity interior --scene examples.fluids.d3.vorticity.interior:torus_jet --scene-kwargs '{"minor":0.25}' --solve`
changes the torus and the wall circulation data together.
