"""Extract the two closed contours of a rotated plate on a pruned quadtree."""
import jax
import jax.numpy as jnp
import numpy as np

from meshExtractor.dual import _first_order_jet, _fit_vertex, _hermite_sampler
from meshExtractor.results import AdaptiveMeshResult
from surfaces.implicit.lipschitz import lipschitzImplicit
from surfaces.implicit.primitives import bbox_sdf, sphere_sdf
from surfaces.meshes import SegmentMesh


ANGLE = np.radians(23.)
ROTATION = np.array([[np.cos(ANGLE), -np.sin(ANGLE)], [np.sin(ANGLE), np.cos(ANGLE)]])
HALF_SIZE = np.array([.71, .36])
CORNERS = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])


def plate(_, x):
    local = ROTATION.T @ x
    box = bbox_sdf(dict(min_corner=-HALF_SIZE, max_corner=HALF_SIZE), local)
    hole = sphere_sdf(dict(center=jnp.array([-.27, 0.]), radius=.204), local)
    return jnp.maximum(box, -hole)


def extract_planar(depth):
    """Return marching-squares and dual meshes of the plate in [-1, 1]²."""
    n = 2**depth
    surface = lipschitzImplicit(1., fn=plate, dim=2, level_set=0.)
    classify = jax.jit(jax.vmap(surface.classify_box, (None, 0, 0)))

    def world(nodes):
        return nodes * (2. / n) - 1.

    origins = np.array([[0, 0]])
    width = n
    while True:
        signs = classify(None, world(origins), world(origins + width))
        origins = origins[np.asarray(signs) == 0]
        if width == 1:
            break
        width //= 2
        origins = (origins[:, None] + width * CORNERS).reshape(-1, 2)

    nodes = origins[:, None] + CORNERS
    values = np.asarray(jax.jit(jax.vmap(plate, (None, 0)))(None, world(nodes.reshape(-1, 2))))
    edge_ids, linear, segments, owners, unresolved = {}, [], [], [], []
    for origin, corners, samples in zip(origins, nodes, values.reshape(-1, 4), strict=True):
        crossings = []
        for i in range(4):
            j = (i + 1) % 4
            if (samples[i] < 0) == (samples[j] < 0):
                continue
            key = tuple(sorted((tuple(corners[i]), tuple(corners[j]))))
            if key not in edge_ids:
                edge_ids[key] = len(linear)
                t = samples[i] / (samples[i] - samples[j])
                linear.append(world(corners[i] + t * (corners[j] - corners[i])))
            crossings.append((edge_ids[key], samples[j] < 0))
        if not crossings:
            unresolved.append([world(origin), world(origin + 1)])
        # Pair around each negative corner in a square with alternating signs.
        for i, (edge, entering) in enumerate(crossings):
            if entering:
                segments.append((edge, crossings[(i+1) % len(crossings)][0]))
                owners.append(origin)

    endpoints = world(np.asarray(list(edge_ids)))
    sample = _hermite_sampler(surface, _first_order_jet(surface), order=1)
    points, jets = sample(None, endpoints, None)
    dual = []
    dual_segments = np.full((len(edge_ids), 2), -1, dtype=np.int32)
    for cell, (origin, edges) in enumerate(zip(owners, segments, strict=True)):
        ids = list(edges)
        dual.append(_fit_vertex(points[ids], jets.gradient[ids], jets.residual[ids],
                                world(origin), world(origin + 1)))
        start, end = edges
        dual_segments[start, 1] = cell
        dual_segments[end, 0] = cell
    # The plate is strictly inside the root, so every crossing joins two cells.
    if (dual_segments < 0).any():
        raise ValueError("Expected both plate contours to close inside the domain")
    boxes = np.asarray(unresolved).reshape(-1, 2, 2)
    return (AdaptiveMeshResult(SegmentMesh(np.array(linear), np.array(segments)), boxes),
            AdaptiveMeshResult(SegmentMesh(np.array(dual), dual_segments), boxes))
