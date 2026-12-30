# Geometry queries and traversal

Geometry, traversal, and shading have separate responsibilities:

```
RayQuery ── RayMarcher ── SimpleIntegrator (camera + normal shading)
                └─────── ImplicitScene ── MaterialIntegrator (scattering)
         └─ SurfaceSampler (multi-hit sampling)
EmptySphereQuery ── WalkIntegrator ── WoS / WoSt (+ gradient, differential)
```

RayMarcher, SurfaceSampler, and MaterialIntegrator use
`utils.batch_driver.run_bounded_batch` to track original indices, refill finished
slots from pending work, and flush results. Their state types and step functions
remain independent. The driver knows nothing about hits, signs, epsilon,
advancement, or scattering. The walk solvers keep their own reduction and
phase-transition driver, `sphereWalker.MCIntegrator`.

All three, plus SimpleIntegrator and ImplicitScene, accept `max_active_states`
(default 4096, positive integer). Only that many live states are initialized.
Completed slots are written to the original output indices and refilled while
other tasks continue; this is not a sequence of fully drained chunks. Once the
queue is empty, `n_compactions` controls shrinking the tail. A value of zero
turns off tail shrinking, not the active-state bound or refilling.

The limit covers marching queries, multi-hit state, live material paths,
normal/shading queries, and the sampler's candidate-generation batch. Per-path
random streams are keyed by original task index, so changing capacity does not
change paths. Sampling ray generation still uses its existing batch-based RNG.
Input rays, output images, and padded per-ray hit results remain proportional to
the total requested workload; `max_active_states` is a working-state limit, not
a cap on total GPU memory. JAX preallocation is configured separately.

Rendering no longer needs script-level image tiling. The orbit CLI exposes
`--max-active-states 4096`. Diagnostic `return_buffers`/`debug` returns only the
remaining bounded state buffer and its original indices, alongside full outputs.

## Geometry contract

Surfaces answer one query at a time and know nothing about marching:

| Layer | Owns |
|---|---|
| `jnp_bounds` | enclosures of a field, and queries on their coefficients |
| Surface | `ray_step(params, x, direction, reach)` and `empty_sphere(params, x, reach)`, both returning `(residual, distance, clear)` |
| Step policy | the next reach from `(reach, distance, clear)` |
| Marcher or walker | position, hit test, stopping and random numbers |

The reach is the world-space distance a query looks ahead. Each surface names its
default rule as `step_policy`: `grow_shrink()` for Taylor and affine bounds, which tighten
as the reach shrinks, and `fixed_reach` for exact, Lipschitz and Harnack
distances. `RayQuery` and `EmptySphereQuery` pair a query with a policy and return
`RayStep(residual, distance, next_reach, gradient)` and
`EmptySphere(residual, radius, next_reach)`. Pass `policy=` to their
`from_surface`, or `step_policy=` to a marcher or sampler, to use another rule. A
poor policy costs steps, never safety. The optional gradient path is selected at
construction, outside JIT.

- Residuals are **f(x) - level_set**. Consumers compare against zero.
- Distances/radii are world-space, nonnegative, and apply on either side of the
  surface. A negative residual is not itself a hit.
- Ray queries receive unit directions. RayMarcher normalizes incoming rays;
  SurfaceSampler's RayBuffer requires unit directions and stores world-space
  exit distances measured from its origins.
- Zero distance may mean an undecided bound: shrink the reach, do not
  force a positive step or automatically report a hit.
- `clear` says that the bound held over the whole reach. Only the policy reads it.

## First hit and rendering

```python
from rayMarcher import ImplicitScene, RayMarcher
from rayMarcher.integrator import SimpleIntegrator

marcher = RayMarcher.from_surface(surface, max_steps=256, epsilon=1e-4, max_active_states=4096)
hit = marcher.first_hit(params, origins, directions)

scene = ImplicitScene([surface_a, surface_b], max_steps=256)
hit = scene.closest_hit([params_a, params_b], origins, directions)

renderer = SimpleIntegrator(camera, background, surface)
image, query_counts = renderer.render(params, key)
```

`MaterialIntegrator(camera, materials, background, surfaces, ...)` constructs an
ImplicitScene and uses the same RayMarcher. Each row of materials corresponds
to one surface. `renderer.intersect(...)` delegates to `scene.closest_hit(...)`.
The scene evaluates normals at the nearest hit positions after comparing all
surfaces.

`SimpleIntegrator(camera, background, surface, ...)` builds its RayMarcher from
the surface, so it inherits the surface's ray-query policy and dimensional
scene bounds.

## Sampling through the interior

```python
from surfaceSampler.sampler import SurfaceSampler

sampler = SurfaceSampler.from_surface(surface, max_step=512, max_hits=16)
samples = sampler.sample_surface_points(
    params, key, box_min, box_max, num_rays=1024, return_details=True)
points = samples.points
complete_rays = samples.rays.complete
```

Sampling records entry into the epsilon band, advances past the hit, then
continues regardless of the residual sign. `in_hit_band` means proximity to the
zero set, not interior membership. This preserves both entering and exiting
hits and supports rays whose origins are inside objects.

For SDF/Lipschitz surfaces the continuation uses `epsilon / L` inside the band.
Otherwise supply `lipschitz_bound=L` valid throughout the sampling region, or an
explicit callback:

```
continuation(params, position, unit_direction, ray_step_result, epsilon)
    -> minimum world-space advance inside the hit band
```

The sampler takes max(query distance, continuation distance) only inside the
band. Outside it the original query distance is preserved, including zero.
An explicit continuation is a sampling approximation and needs an appropriate
scale for the field; it is not a guaranteed empty-space step. There is no silent
L=1 fallback. Keep the bound current if surface parameters change.

`sampler.trace_rays(params, RayBuffer(...))` bypasses random ray generation and
returns padded multi-hit output with per-ray statuses. `sample_surface_points`
flattens the recorded hits. It raises on incomplete traversal by default;
`return_details=True` exposes the partial results and reasons, while
`allow_incomplete=True` explicitly accepts just the partial point array.
The existing `debug=True` path returns the internal buffers for diagnostics.

## Curvature-weighted surface points

To favor bends in a smooth implicit curve or surface, collect candidates with
the strict sampler, then draw from the pool with replacement. For example, this
ellipse has more curvature at the ends of its long axis.

```python
import jax.numpy as jnp
import jax.random as jr

from surfaceSampler.resampling import curvature_weights, resample_indices
from surfaceSampler.sampler import SurfaceSampler
from surfaces.implicit.lipschitz import lipschitzImplicit

axes = jnp.array([0.8, 0.4])
surface = lipschitzImplicit(fn=lambda a, x: jnp.linalg.norm(x / a) - 1,
                            dim=2, level_set=0., lipschitz_bound=2.5)
sampler = SurfaceSampler.from_surface(surface, max_step=2048, epsilon=0.001)
cast_key, draw_key = jr.split(jr.key(42))
box = jnp.ones(2)
points = sampler.sample_surface_points(axes, cast_key, -box, box, num_rays=2048)
weights = curvature_weights(surface, axes, points, length_scale=0.5)
indices = resample_indices(draw_key, weights, num_points=1024)
selected = points[indices]  # shape (1024, 2)
```

Each hit receives weight `1 + length_scale * C`. In 2D, `C` is absolute
curvature. In 3D it is the square root of the sum of squared principal
curvatures. The length scale uses world units. Zero gives uniform draws from
the pool and skips differentiation. Positive scales require a twice-differentiable
field with a nonzero gradient at each candidate. Autodiff may return finite
values at a crease. The score describes the level set through the approximate
hit, so the traversal tolerance matters.

The ray budget controls coverage. The draw count controls output size and can
exceed the number of hits. Reuse the indices to gather aligned attributes.
When casting in batches, pool every hit before drawing. With
`return_details=True`, check that every `samples.rays.complete` entry is true
before including a batch. Increase the ray budget to cover missing features.

## Completion and limits

`utils.types.Termination` distinguishes HIT, EXIT, MAX_STEPS, HIT_CAPACITY,
INVALID, and INACTIVE. ACTIVE is internal. EXIT means the configured interval
was exhausted; it says nothing about the surface outside that interval.
MAX_STEPS counts actual query evaluations, including terminal evaluations.
The exit endpoint is evaluated if the query budget permits it.

Multi-hit traversal stops at storage capacity and reports HIT_CAPACITY rather
than silently dropping subsequent hits. Reaching the interval endpoint with
its final hit stored is complete. Incomplete rays can bias a sampled point set.
Even completed finite-tolerance sampling is not a proof that all mathematical
roots were resolved; nearby crossings can merge within the epsilon band.

SceneHit preserves each surface's status in `surface_status`. If `complete`
is False, its position is only the nearest known hit: an unfinished surface
query might contain a closer one. The image-rendering convenience methods retain
best-effort rendering (background on misses); inspect geometry results when
completion guarantees matter.

## Walk-on-spheres completion

WoS and differential WoS distinguish `ACTIVE`, `BOUNDARY_HIT`, `MAX_STEPS`,
and `INVALID` using `sphereWalker.types.WalkerTermination`. Only successful
samples enter the accumulated contribution. A differential sample succeeds
only after both phases hit the boundary; the step budget is shared across phases.
A boundary hit at the final allowed step is accepted.

`integrate_batch(...)` still returns `WalkerOutput` when all requested samples
succeed. It raises `RuntimeError` if any actual input position has an exhausted
or invalid sample. To diagnose an incomplete run:

```python
from sphereWalker.types import WalkerTermination

details = walker.integrate_batch(
    params, positions, key, init_reach=0.25,
    n_samples=128, return_details=True)
sums = details.contribution_sum  # same array/PyTree structure as the estimate
successes = details.successful_samples
exhausted = details.termination_counts[:, WalkerTermination.MAX_STEPS]
invalid = details.termination_counts[:, WalkerTermination.INVALID]
complete_positions = details.complete
```

These are sums of completed sample contributions, not estimates averaged over
successful samples. Discarding failed walks or treating their contributions as
zero can bias a solution. `details.nSteps` averages work over all requested
samples, including failures. Increase the total `max_steps` budget and rerun
when necessary; `steps_between_refill` is a scheduling interval, not a reason to
accept unfinished walks. Completed state is frozen until reduction or phase
transition. Differential phase one restarts adaptation with the caller's
`init_reach` at the offset point. The surface determines
the safe sphere and the step policy the next reach. This change does not add resumable checkpoints for interrupted walks.

WoS position buckets pad storage only: the queued task count is always
`number_of_input_positions * n_samples`. Padding does not launch extra walks.
Empty `(0, dim)` batches return empty arrays or PyTrees with the usual output
structure; compaction warm-up is a no-op for an empty batch. Output structure
is inferred by abstract tracing, without executing geometry queries or evaluating
boundary values at a fabricated point. Floating walker state uses the input
position dtype, including explicit float32 geometry when x64 is enabled.
The sample count, active-buffer cap, refill interval, and bucket size must be
positive integers; compaction count must be nonnegative.

Differential WoS backtracks the inward normal offset. `offset_l` is required
and must exceed `eps`; candidates are `offset_l`, `offset_l/2`, `offset_l/4`,
and `offset_l/8`, skipping any not greater than `eps`. The field
must be negative inside and the supplied normal must point outward (it is
normalized before use). A candidate needs a finite negative residual, a
certified empty-sphere radius greater than `eps`, and must not immediately
satisfy the current residual-based walk termination test. A small conservative
radius is inconclusive and rejected. The accepted length is stored per walker
and used in the derivative denominator. If all candidates fail, the sample is
`INVALID`, contributes nothing to partial sums, and makes the default API raise.

Only walkers that hit the boundary in phase 0 are offset. Their indices are
packed and processed in chunks of `transition_bucket_size` (default 256)
inside the jitted step, so the cost scales with the number of switches, not
the buffer size. Within a chunk the four attempts run in a `while_loop` that
ends once every walker has accepted or exhausted them; most accept the first.
Completed walkers' `Df`/`V_n` evaluations use the same chunking
(`sphereWalker.ops.run_chunked`): a chunk's padding repeats a real selected
walker, so these callbacks never see a zero-filled state, and no chunk runs
when nothing is selected.

### Integrator layout

`sphereWalker` has three tiers:

- `MCIntegrator` (`driver.py`): the refill/compaction/reduction batch driver.
  It knows nothing about PDEs; subclasses implement `step`,
  `_get_initial_state` and `_compute_accumulator_update`. Refill, phase
  transition, completion and block stepping have generic defaults.
- `WalkIntegrator` (`walk.py`): Dirichlet/source callbacks for interior walks
  of `-Δu = f`, `source_samples`, `truncate`, and one Dirichlet WoS ball step
  shared by WoS, its gradient and differential WoS.
- Concrete solvers: `WoSIntegrator`, `WoSGradientIntegrator`,
  `DifferentialWoSIntegrator` (`wos.py`) and `WoStIntegrator`,
  `WoStGradientIntegrator` (`wost.py`). Both gradient solvers are
  `FirstBallGradientMixin` (`gradient.py`) over the value solver.

Stateless JAX primitives (`walker_status`, `finish_step`, `average_draws`,
`run_chunked`, scatter/compaction helpers) live in `ops.py`.

This default checks endpoint interior and geometric clearance, not the entire
offset segment. To exclude crossing a gap into another component, supply
`offset_segment_fn(params, start, end) -> scalar JAX bool`, certifying the
interior segment while allowing its starting boundary point. Both checks must
pass. Boundary projection and fully geometric walk termination remain TODOs;
the additional residual check conservatively prevents immediate termination
until those are implemented. This backtracking rule is a safeguard, not a
guarantee of low finite-difference bias for offsets close to `eps`.

## Validation

Run the sampling, implicit geometry, camera, scattering, and walk-on-spheres tests from
the repository root.

```
JAX_PLATFORMS=cpu python -m pytest tests/test_surface_resampling.py tests/test_implicit_bugfixes.py tests/test_sphere_walker.py
```

Repeat with `JAX_ENABLE_X64=true` to check the same contracts in x64 mode.
Cases use small analytical scenes and fixed seeds, without image snapshots.
