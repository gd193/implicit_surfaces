# JAX field mesh extraction

## Mesh geometry

Import `Mesh`, `SegmentMesh`, `TriMesh`, and `QuadMesh` from `surfaces.meshes`. Each stores
`vertices` of shape `(V, dim)` and zero-based integer `elements` of shape `(N, K)`.
The coordinate dimension can be 2 or 3 for any topology. For example, a planar
quad has four indices and two coordinates per vertex.

```python
import numpy as np
from surfaces.meshes import QuadMesh
from meshExtractor import write_obj

square = QuadMesh(np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]]),
                  np.array([[0, 1, 2, 3]]))
write_obj("square.obj", square)
```

OBJ export writes segments as lines and preserves polygon winding and arity.
It embeds 2D positions at z=0. The extraction algorithms below operate on 3D
fields and produce triangle meshes. The [mesh gallery](../README.md#mesh-extraction)
also includes a planar quadtree example that uses marching squares and dual contouring
to produce segment meshes.

## Choosing an extractor

Each extractor uses the surface only through its queries. A missing query raises
`NotImplementedError` when the extractor is built.

| Extractor | Surface queries | Result |
| --- | --- | --- |
| `make_marching_cubes` | `signed_value` | Uniform grid, no guarantee |
| `make_hierarchical_marching_cubes` | plus `classify_box` | The same mesh, skipping boxes proven empty |
| `make_certified_marching_cubes` | plus `classify_box`, `classify_subcubes` | Adaptive cells within `tolerance`, and unresolved boxes |
| `make_certified_affine_marching_cubes` | plus `classify_affine_subcubes` | The same, with large cells cut at any angle |
| `make_certified_dual_contouring` | as certified marching cubes, and gradients | Adaptive cells with fitted vertices, and unresolved boxes |
| `make_certified_hermite_dual_contouring` | box queries, `signed_value`, `make_local_jet(1)`, `check_triangle` | Residual-corrected Hermite fit and two-sided distance checks |
| `make_certified_curvature_dual_contouring` | same, with `make_local_jet(2)` | Curvature-dependent refinement and diagonals with the same checks |

Every implicit and explicit surface answers the box queries.
`jnpboundedImplicit` and `affineImplicit` also answer `classify_affine_subcubes`.
Only `jnpboundedImplicit` currently supplies both `make_local_jet` and
`check_triangle`. All extractors share contour tracing. The certified ones
share the octree and its exclusion rule. At the depth limit, same-sign cells
get up to four additional levels of box sign checks. These checks add no mesh
vertices and can reduce unresolved counts relative to earlier benchmarks.

## Uniform marching cubes

```python
import jax.numpy as jnp
from meshExtractor import make_marching_cubes
from surfaces.implicit.lipschitz import sdfImplicit

surface = sdfImplicit(fn=lambda radius, x: jnp.linalg.norm(x) - radius, dim=3)
extract = make_marching_cubes(surface, ((-1.,) * 3, (1.,) * 3), resolution=64)
mesh = extract(jnp.float32(.6))
```

This samples every grid point and returns a `TriMesh`. Features that fall
between grid points are missed without notice.

## Hierarchical marching cubes

`make_hierarchical_marching_cubes(surface, bounds, depth=7)` returns the mesh of
uniform marching cubes at resolution `2**depth` without sampling the whole grid.
It follows Section 4.7 of Sharp and Jacobson, *Spelunking the Deep* (2022), as the
baseline for the certified methods. A k-d tree halves one axis at a time, bounds
each node on its own with `classify_box`, and drops nodes of strict sign. The last
`dense_levels` halvings per axis are sampled densely.

The bounds only save work. Like the uniform grid, the mesh carries no distance
bound, and features inside a surviving cell can be missed. To reproduce the
paper's bounds, use `affineImplicit` from `surfaces.implicit.affine` with
`arithmetic="affine_full"`. It takes the same field as `jnpboundedImplicit`, so
both can drive the box and affine extractors. As published, it does not account for
floating-point rounding.

Rules for ReLU, ELU, softplus, sigmoid, tanh, sine, `abs` and squares are built
in. Any other elementwise activation needs one rule, and the surface needs no change:

```python
import jax
import jax.numpy as jnp
from surfaces.implicit.affine_arithmetic import convex_rule, register_activation

@jax.jit  # the wrapper gives the activation a name in the traced field
def soft_abs(x):
    return jnp.sqrt(1 + x**2)

register_activation(soft_abs, convex_rule(
    soft_abs, lambda x: x / jnp.sqrt(1 + x**2), lambda s: s / jnp.sqrt(1 - s**2)))
```

`convex_rule` takes the function, its derivative and the derivative's inverse. In
general a rule is a function `rule(lower, upper) -> (slope, low, high)` with
`low <= f(x) - slope * x <= high` on the range. A wrong rule gives wrong bounds.

## Certified marching cubes

```python
import jax.numpy as jnp
from meshExtractor import make_certified_marching_cubes
from surfaces.implicit.lipschitz import lipschitzImplicit

surface = lipschitzImplicit(fn=lambda radius, x: jnp.linalg.norm(x) - radius,
                            level_set=0., lipschitz_bound=1., dim=3)
extract = make_certified_marching_cubes(surface, ((-1.,) * 3, (1.,) * 3),
                                        tolerance=.12, max_depth=6)
result = extract(jnp.float32(.6))
mesh, unresolved_boxes = result.mesh, result.unresolved_boxes
```

The extractor samples `surface.signed_value(params, point)` in a rectangular
3D domain. A strict `classify_box` result prunes an entire subtree.
Autobound can classify a group of child boxes using one parent enclosure.

`tolerance` bounds two-sided geometric distance in world units within each
accepted leaf. The coarse acceptance test looks for a patch spanning an
axis-aligned footprint. Opposite, strictly signed caps enclose the level set
in a slab of at most the requested thickness. Continuity guarantees a crossing
over every point in its footprint. The mesher constrains shared edge crossings
to the slab. For other crossing patterns, a nonempty patch in a box whose
diagonal fits the tolerance satisfies the same distance bound. Small features
within that distance can merge.

The traversal subdivides inconclusive boxes up to `max_depth`. Each remaining
unresolved box contributes a pair of world-space corners to `unresolved_boxes`
with shape `(N, 2, 3)`. These regions can contain omitted surface geometry.
Shared face subdivisions, edge crossings and an identical negative-corner
pairing rule join contour loops across different leaf sizes. The indexed
triangles have outward winding for a negative interior. Domain boundaries
and unresolved regions can have open edges.

Surface queries run in JAX batches. The octree, contour loops and mesh assembly
run on the host. Reuse the factory with different parameters outside JAX
transformations. To export the accepted triangles to OBJ, run

```sh
python scripts/extract_mesh.py --extractor certified-mc --surface torus --max-depth 6 --tolerance .15 --out torus.obj
```

## Certified affine marching cubes

Slabs only certify cuts along a coordinate axis. This extractor also certifies
large cells cut at any angle. `classify_affine_subcubes` returns box signs that
hold for every member of one family of affine functions, and at each point of
the parent box some member equals the field. How a surface builds that family
is its own business. A degree-one Taylor enclosure is one already. Higher
degrees use the tangent plane shifted by the range of the remaining terms.

```python
import jax.numpy as jnp
from meshExtractor import make_certified_affine_marching_cubes
from surfaces.implicit.jnp_bounded import jnpboundedImplicit

def field(bend, x):
    return x[2] - .25 * x[0] - .125 * x[1] - bend * (1 - x[0]**2)

surface = jnpboundedImplicit(1, fn=field, level_set=.023, dim=3,
                             interval_representation="endpoints")
extract = make_certified_affine_marching_cubes(surface, ((-1.,) * 3, (1.,) * 3),
                                               tolerance=.2, max_depth=2)
mesh, unresolved = extract(jnp.float32(.223))
print(len(mesh.elements), len(unresolved))
```

The octree accepts such cells provisionally and assembles the contours on the
shared face tiles. On each crossing edge, the mesher brackets the stored mesh
vertex by at most `tolerance` in either direction. The affine query must
prove strict opposite signs on the two remaining portions of every edge.
A failed check triggers subdivision or an unresolved box. Refinement can
change a neighbor's contour, so every new face partition is checked again.

This bounds the distance in both directions. The affine member matching the
field can vary from point to point, but each certified sign holds for all of them.

- For a mesh point, interpolate the negative bracket ends with the same
  weights as the mesh vertices, then do the same for the positive ends.
  Affinity preserves both signs. The segment between these points stays
  within tolerance and crosses the surface by continuity.
- For a true zero, choose an affine member that vanishes there. Its plane
  crosses every contour edge inside the corresponding bracket. Joining
  those crossings across the face tiles traces a closed loop on the boundary
  of the convex plane section, hence covers that boundary. The matching
  diagonal or centroid fan covers the section. Matching barycentric weights
  therefore produce a mesh point within tolerance of the zero.

Ordinary box signs do not justify the interpolation step, since each box may
rely on a different model. The distance guarantee assumes continuous fields,
correct signs and valid enclosures. AutoBound bounds its stored coefficients
and does not account for all rounding in their construction. Unresolved
boxes preclude a global coverage claim. Even a complete distance certificate
allows multiple nearby sheets and does not guarantee isotopy.

## Certified dual contouring

Use the same surface, bounds and world-space tolerance as marching cubes.

```python
from meshExtractor import make_certified_dual_contouring

extract = make_certified_dual_contouring(surface, ((-1.,) * 3, (1.,) * 3),
                                         tolerance=.12, max_depth=6)
mesh, unresolved_boxes = extract(jnp.float32(.6))
```

The eager extractor returns an indexed `TriMesh`. It refines shared crossing
edges by bracketed bisection and interpolation. It uses
`surface.spatial_derivative(params, point)` for Hermite normals, or JAX
autodiff of `signed_value` on surfaces that supply only point values.
Each active cell fits a box-constrained least-squares vertex. All dual
extractors retain the signed residual at each approximate crossing `p` and
fit the planes `residual + gradient · (x - p) = 0`. Rank-deficient
fits favor the crossing centroid. Multiple contour loops in one cell trigger
subdivision or an unresolved box at the depth limit.

Triangles join the incident cell vertices around a crossing edge. Four cells
form a triangulated quad and three form a transition triangle. Along the
domain boundary, the extractor uses shared face-segment midpoints and edge
crossings to extend the mesh to the box. It also uses these points beside
certified coarse slabs to keep their triangles inside the enclosure.
The octree acceptance, unresolved-box format, and host execution model match
marching cubes. Query batching runs on the JAX device.

The [mesh benchmark](benchmarks/mesh_extraction.md) runs certified marching cubes and dual contouring
with `--backend mc-adaptive dual-adaptive`.

## Verified Hermite dual contouring

The command line examples use smooth polynomial fields for the sphere and
torus. The SDF examples above use the same zero sets with different defining
functions.

```sh
python scripts/extract_mesh.py --surface torus --extractor affine-mc --max-depth 6 --tolerance .1 --out affine.obj
python scripts/extract_mesh.py --surface torus --extractor hermite-dc --max-depth 6 --tolerance .1 --out hermite.obj
python scripts/extract_mesh.py --surface torus --extractor curvature-dc --max-depth 6 --tolerance .1 --out curvature.obj
```

These select Taylor degrees 1, 2 and 3 respectively. The [torus gallery](../README.md#taylor-bounds-on-a-torus) shows the results side by side. To use a custom field,
pass a surface with the required queries to the extractor.

```python
import jax.numpy as jnp
from meshExtractor import make_certified_hermite_dual_contouring
from surfaces.implicit.jnp_bounded import jnpboundedImplicit

surface = jnpboundedImplicit(2, fn=lambda r, p: jnp.sum(p**2) - r*r,
                             level_set=.01, dim=3, interval_representation="endpoints")
extract = make_certified_hermite_dual_contouring(
    surface, ((-1.,) * 3, (1.,) * 3), tolerance=.12, max_depth=4)
mesh, unresolved = extract(jnp.float32(.6))
```

The surface owns the Taylor coefficients. Its `make_local_jet(order)` returns a
JAX query `(params, point) -> LocalJet(residual, gradient, hessian)`. The residual
includes the level shift. The Hessian is `None` at order 1. AutoBound requires
degree at least `order + 1` for these fixed derivatives. Missing capabilities
raise at construction.

These extractors require regular crossings. A singular or nonfinite jet
triggers refinement. Both check the assembled mesh in both directions.

## Curvature-guided dual contouring

The curvature variant projects the Hessian onto the tangent plane with
`P = I - n nᵀ`, where `n` is the unit gradient. For a chord `d` it predicts
a midpoint error of `|dᵀ P H P d| / (8 ‖gradient‖)`. Each quad uses the
diagonal with smaller predicted error. When the difference is within one FP32
epsilon times the tolerance, the shorter diagonal wins. Edges above tolerance
trigger octree subdivision. This is a construction heuristic.
Both methods return flat triangles on the shared dual grid.

## Checking both verified dual meshes

1. **Mesh to surface.** For every surviving triangle, the surface query
   `check_triangle(params, triangle, tolerance)` must return true. AutoBound bounds
   both parallel offset triangles with triangular Bernstein coefficients of the quadratic or cubic enclosure. Strict opposite
   signs imply a crossing on every normal segment by continuity.
2. **Surface to mesh.** Subdivide each active leaf up to four more times for
   verification only. Exclude sub-boxes with a strict field sign. For each
   remaining box with center `c` and half-diagonal `r`, find a point `q` on
   an actual triangle with `‖c - q‖ + r <= tolerance`. The triangle inequality
   then covers every possible zero in that box. The search uses nearby face
   centroids and nonnegative barycentric weights. Missing a closer triangle
   can cause extra refinement.

Failed checks split the responsible leaves. At the depth limit they become
unresolved boxes. The extractor rebuilds and checks the new boundary faces.

The distance claim requires continuous fields and valid enclosures. Offset
queries can extend one tolerance outside the extraction domain, so forward
distance is to the full level set. Reverse coverage applies inside the domain
outside the reported unresolved boxes. The checks allow multiple nearby
sheets and give no topology guarantee. Coefficient construction and host
geometry use floating point without a complete rounding-error bound.
