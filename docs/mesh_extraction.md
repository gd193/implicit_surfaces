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
fields and produce triangle meshes. The [depth-8 gallery](../README.md#mesh-extraction)
also includes a planar quadtree example that uses marching squares and dual contouring
to produce segment meshes.

## Adaptive marching cubes

```python
import jax.numpy as jnp
from meshExtractor import make_marching_cubes
from surfaces.implicit.lipschitz import lipschitzImplicit

surface = lipschitzImplicit(fn=lambda radius, x: jnp.linalg.norm(x) - radius,
                            level_set=0., lipschitz_bound=1., dim=3)
extract = make_marching_cubes(surface, ((-1.,) * 3, (1.,) * 3),
                              tolerance=.12, max_depth=6)
result = extract(jnp.float32(.6))
mesh, unresolved_boxes = result.mesh, result.unresolved_boxes
```

The extractor samples `surface.signed_value(params, point)` in a rectangular
3D domain. A strict `classify_box` result prunes an entire subtree.
Autobound can classify a group of child boxes using one parent enclosure.
Point-only surfaces can provide just `signed_value`. Their same-sign boxes
remain unresolved without a certificate.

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
python scripts/extract_mesh.py --extractor mc --surface torus --max-depth 6 --tolerance .15 --out torus.obj
```

## Adaptive dual contouring

Use the same surface, bounds and world-space tolerance as marching cubes.

```python
from meshExtractor import make_dual_contouring

extract = make_dual_contouring(surface, ((-1.,) * 3, (1.,) * 3),
                               tolerance=.12, max_depth=6)
mesh, unresolved_boxes = extract(jnp.float32(.6))
```

The eager extractor returns an indexed `TriMesh`. It refines shared crossing
edges by bracketed bisection and interpolation. It uses
`surface.spatial_derivative(params, point)` for Hermite normals, or JAX
autodiff of `signed_value` on surfaces that supply only point values.
Each active cell fits a box-constrained least-squares vertex. Rank-deficient
fits favor the crossing centroid. Multiple contour loops in one cell trigger
subdivision or an unresolved box at the depth limit.

Triangles join the incident cell vertices around a crossing edge. Four cells
form a triangulated quad and three form a transition triangle. Along the
domain boundary, the extractor uses shared face-segment midpoints and edge
crossings to extend the mesh to the box. It also uses these points beside
certified coarse slabs to keep their triangles inside the enclosure.
The octree acceptance, unresolved-box format, and host execution model match
marching cubes. Query batching runs on the JAX device.

The [mesh benchmark](benchmarks/mesh_extraction.md) runs both adaptive pipelines
with `--backend mc-adaptive dual-adaptive`.
