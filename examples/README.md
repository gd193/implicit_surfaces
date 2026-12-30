# Examples

Run these modules with `python -m` from the repository root in the project JAX environment. The examples use PyVista for mesh operations and VTK for off-screen rendering. The spheroid and star-jet figures use librsvg (`rsvg-convert`) for PNG and PDF export.

| Solver | Dimension | Module | Scenes |
| --- | --- | --- | --- |
| Walk on Spheres | 2D | `examples.wos.d2` | `poisson_square`, `mixed_star`, `two_wires` |
| Walk on Spheres | 3D | `examples.wos.d3` | `torus`, `saturn`, `twisted_torus` |
| Walk on Stars | 2D | `examples.wost.d2` | Annulus with a reflecting outer circle |
| Walk on Stars | 3D | `examples.wost.d3` | Spherical shell with a reflecting outer sphere |

For example, `python -m examples.wos.d2 poisson_square` compares the field to a Fourier series. Both Walk on Stars examples solve a mixed-boundary Poisson problem and plot a radial profile against its analytical solution. The shell maps show the equatorial slice at z = 0. The estimate and reference use a shared color scale. The signed-error map and radial error bars show the spatial variation and sampling uncertainty, respectively.

Generate the full-resolution radial comparisons on a CUDA GPU with:

```sh
JAX_PLATFORMS=cuda python -m examples.wost.d2
JAX_PLATFORMS=cuda python -m examples.wost.d3
```

Each run samples a 384 × 384 grid with 4,096 walks per interior cell and 65 radii with 64 independent batches of 2,048 walks each. Both use double precision and check every walk for completion. The PNG, PDF, NumPy data and metrics are written under `assets/example_results/wost/annulus` and `assets/example_results/wost/shell`. For a quick preview in a separate directory, append `--output outputs/wost-preview --grid 48 --map-walks 128 --profile-points 17 --batches 8 --batch-walks 128`.

| 2D annulus | 3D spherical shell |
| --- | --- |
| [![Estimated annulus field, analytical solution and radial error](../assets/example_results/wost/annulus/annulus_comparison.png)](../assets/example_results/wost/annulus/annulus_comparison.pdf) | [![Estimated equatorial shell field, analytical solution and radial error](../assets/example_results/wost/shell/shell_comparison.png)](../assets/example_results/wost/shell/shell_comparison.pdf) |

## Rendering

Run these commands from the repository root. The neural material scene loads the bundled Softplus checkpoint and uses degree-2 Taylor bounds from `jnp_bounds`. A matte teal ground plane sits beneath the copper torus and reflects in its folds.

```sh
python -m scripts.render_orbit --device gpu --width 384 --height 384 --frames 36 --fps 12 \
  --axis 0.35,1,0.55 --radius 2.25 --start-angle 35 --samples 3 --out outputs/renders/torus.gif
python -m scripts.render_materials --device gpu --scene primitives --width 384 --height 240 \
  --samples 8 --passes 4 --out outputs/renders/primitives.png
python -m scripts.render_materials --device gpu --scene twisted_torus --width 384 --height 300 \
  --samples 16 --depth 64 --out outputs/renders/twisted_torus_metal.png
```

For the matching 36-frame neural orbit, see the [checkpoint and orbit command](../assets/models/README.md).

## Mesh extraction

Run `python -m examples.meshing` to regenerate all eight [gallery figures](../README.md#mesh-extraction) as PNG previews and full-size PDFs. Use `--scene plate`, `--scene saturn` or `--scene torus` to render one row. Each figure reports the element count and the cells still unresolved at the depth limit.

**Plate.** The planar example prunes a depth-8 quadtree with a Lipschitz bound and extracts the outer plate and circular cutout as indexed line segments. The enlarged view shows the emitted vertices.

**Saturn.** All three meshes use depth limit 8 and a distance tolerance equal to the finest cell diagonal (√3/128, rounded up). Marching cubes and dual contouring use the global Lipschitz bound. [Affine marching cubes](../docs/mesh_extraction.md#certified-affine-marching-cubes) uses `affineImplicit` with `affine_full` arithmetic and two registered rules for the square root and smooth blend.

**Taylor bounds on a torus.** Run `python -m examples.meshing --scene torus` with `jnp_bounds` installed. The [three CLI examples](../docs/mesh_extraction.md#verified-hermite-dual-contouring) use the same polynomial field, major radius 0.65, minor radius 0.25, domain [−1.5, 1.5]³, depth limit 6 and tolerance 0.1. The insets show the same patch at the same magnification.

| Taylor degree | Extractor | How the bounds are used |
| --- | --- | --- |
| 1 | `affine-mc` | Certify oblique cuts with the degree-one affine enclosure. |
| 2 | `hermite-dc` | Fit vertices with gradients and check triangles with quadratic enclosures. |
| 3 | `curvature-dc` | Guide refinement and diagonal selection with the Hessian and check triangles with cubic enclosures. |

## Primitive solution data

The [primitive datasets](../assets/example_results/) contain 12 double-precision solutions of
`−Δu = 1`. WoS solves inside the primitive with `u = 0` on its boundary. WoSt solves outside
a smaller absorbing primitive, with zero normal flux on the enclosing unit circle or sphere.
Each plot uses a common color scale across its three primitives. The 3D figures show a cutaway
and the sampled layer at z = 1/128, the first cell center above the equatorial plane.

| Domain | Walk on Spheres | Walk on Stars |
| --- | --- | --- |
| Disk, square, capsule (1024 × 1024) | [Fields](../assets/example_results/wos/2d/fields.png) · [Data](../assets/example_results/wos/2d/) | [Fields](../assets/example_results/wost/2d/fields.png) · [Data](../assets/example_results/wost/2d/) |
| Ball, cube, capsule (128 × 128 × 128) | [Cutaways and slices](../assets/example_results/wos/3d/fields.png) · [Data](../assets/example_results/wos/3d/) | [Cutaways and slices](../assets/example_results/wost/3d/fields.png) · [Data](../assets/example_results/wost/3d/) |

Each primitive directory contains `solution.npz` and `metrics.json`. The archive holds
the cell-center coordinates (`axis`, shared by all dimensions), the scalar solution
(`values` in x, y, z index order), the boolean solve-domain `mask`, and `primitive_sdf`
(negative inside the primitive). Values outside the solve domain are NaN. Ball datasets
also contain the analytical `reference`. The JSON records geometry, boundary conditions,
seed, sampling budget and completed walk count.

To regenerate all fields and figures with 1,024 walks per interior cell:

```sh
for solver in wos wost; do
  for dim in 2 3; do
    JAX_PLATFORMS=cuda python -m examples.primitive_fields "$solver" "$dim"
  done
done
```

## Surface sampling

Cast random rays through the default box `[-1, 1]` on each axis and collect their hits on a circle or torus:

```sh
python -m examples.sampling.d2
python -m examples.sampling.d3
```

Each command writes an `(N, dim)` NumPy array named `points.npy` and a scatter plot named
`points.png` under `outputs/sampling/d2/circle` or `outputs/sampling/d3/torus`. Each example saves exactly 10,000 points by default.
Use `--points N` to change the target. With `--rays R` alone, the sampler
casts exactly R rays and saves all hits. With both options, R limits the
search for N points. The default search budget is 100 rays per requested
point, with a minimum budget of 2,048 rays. Use `--out` for a separate run directory.

For curvature-weighted sampling, supply the ray count, output count, and a length scale in world units.

```sh
python -m examples.sampling.d3 --rays 2048 --points 1024 --curvature-length-scale 0.5
```

Both dimensions support this option. The sampler collects all hits from the requested rays,
then draws with replacement from the full pool with weight `1 + L * C`. Here `C` is
absolute curvature in 2D and the root sum of squared principal curvatures in 3D.
Use a smooth, regular implicit field for positive scales. A scale of zero gives
uniform draws from the same pool. Increasing the ray count improves coverage.

Both commands accept `--surface` and `--surface-kwargs`. The sampler uses the surface's
`ray_step` query. For example, sample a translated circle in a custom box:

```sh
python -m examples.sampling.d2 --rays 512 --lower 0 -1 --upper 2 1 \
  --surface examples.geometry:sphere --surface-kwargs '{"dim":2,"center":[1,0],"radius":0.5}'
```

Inside the hit band, the sampler advances by at least `epsilon / L` when the surface
provides a Lipschitz bound `L`. For a Taylor-bounded field without a global bound, supply
`--hit-advance` in world units. Choose it smaller than the spacing between features
you want to resolve. The residual tolerance `--epsilon` is in field units. Incomplete
rays are reported before any output is written.

To reproduce the [spheroid comparison](../assets/example_results/sampling/spheroid/spheroid.png), run
`python -m examples.sampling.spheroid`. It draws 1,600 points per method from a shared pool
of ray hits. The weighted panel uses `(1 + 0.8 * C)^2` to emphasize the high-curvature tips.
The command saves the PNG and PDF under `assets/example_results/sampling/spheroid/` and
the rotatable view at `outputs/sampling/spheroid.html`.

## Supplying geometry and boundary data

A surface factory is a Python callable returning `(surface, params)`. Pass an import path
(`module:function`) or a trusted local file (`path.py:function`), with JSON keyword arguments
in the corresponding `--surface-kwargs`, `--obstacle-kwargs` or `--neumann-kwargs` option.
The factory owns the field, level set, parameters and query implementation. The walkers
consume `signed_value`, `empty_sphere` and `step_policy`. A WoSt reflecting boundary additionally supplies
normals, inward directions, star radii and bounded ray intersections.

For example, solve Poisson on a capsule using the existing primitive and SDF class:

```sh
python -m examples.wos.d2 custom --grid 32 --walks 32 \
  --surface examples.geometry:field_surface \
  --surface-kwargs '{"field":"surfaces.implicit.primitives:capsule_sdf","surface_type":"surfaces.implicit.lipschitz:sdfImplicit","dim":2,"params":{"a":[-0.4,0],"b":[0.4,0],"radius":0.25}}'
```

Both WoS dimensions also accept `PRESET --surface ...` to retain the preset's forcing and
boundary values. Shape-specific analytical comparisons run on their reference geometries.
Both WoSt dimensions accept `custom --surface ... --neumann ...`. The default mixed
problem solves outside the Dirichlet surface and inside the reflecting surface. For example:

```sh
python -m examples.wost.d3 custom --grid 12 --walks 16 \
  --surface examples.geometry:sphere --surface-kwargs '{"dim":3,"radius":0.3}' \
  --neumann examples.geometry:sphere --neumann-kwargs '{"dim":3,"radius":1.0}'
```

A `custom --scene my_problem.py:make_problem` factory can supply the complete walker
problem as a dictionary. Required keys are `surface` and, for WoSt, `neumann`, each holding
a surface/parameters pair. Optional keys include `lower`, `upper`, `boundary(x)`, `source(x)`,
`inside(x)`, `eps`, `max_steps` and `seed`. Defaults solve uniform Poisson forcing with
zero Dirichlet data on a grid spanning `[-1, 1]` on each axis. The runner saves the grid
and a field plot. For a vector harmonic solution, a scene could contain:

```python
import jax.numpy as jnp
from examples.geometry import torus

def make_problem(major=0.6):
    return dict(surface=torus(major=major), boundary=lambda x: x,
                source=lambda x: jnp.zeros_like(x))
```

The neural factories `examples.geometry:armadillo_outline` (2D NPZ), `examples.geometry:twisted_torus` (3D NPZ), and `examples.geometry:eqx_surface`
(dense Equinox stream, including `assets/models/bunny_softplus.eqx`) default to degree-two
Taylor bounds. When selecting one of these factories for Taylor bounds, supply
`interval_representation="endpoints"` or `interval_representation="midpoint_radius"` in the
factory options. They accept a different `surface_type` and pass its constructor options through.
For a network with a known global Lipschitz constant, pass that constant as `lipschitz_bound`.
For example, for an Equinox Softplus network certified to be 1-Lipschitz:

```sh
python -m examples.fluids.d3.vorticity smoke \
  --obstacle examples.geometry:eqx_surface \
  --obstacle-kwargs '{"checkpoint":"my_model.eqx","surface_type":"surfaces.implicit.lipschitz:lipschitzImplicit","lipschitz_bound":1.0,"level_set":0.0}'
```

A custom factory can return model parameters as a JAX pytree. The walk termination tolerance
is in field-residual units.

## Monte Carlo fluids

| Formulation | 2D | 3D |
| --- | --- | --- |
| Vorticity evolution | Jet past the neural armadillo outline, curved channel | Interior torus and twisted torus, exterior smoke around a torus or sphere |
| Velocity evolution with pressure projection | No current example | Historical prototype removed in commit `fc5a636` |

Run `python -m examples.fluids.d2.vorticity --help` or `python -m examples.fluids.d3.vorticity --help` to list scenes. Use `SCENE --help` for scene options.

The [fluid guide](fluids/README.md) gives the module names and commands. The earlier [kernel-augmented smoke solver](../prototypes/kernel_smoke/README.md) also uses vorticity evolution.
