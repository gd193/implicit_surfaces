"""Oriented contours of grid cells, shared by uniform and adaptive extractors."""
from bisect import bisect_left, bisect_right
from collections import defaultdict
from itertools import product
from typing import NamedTuple

import jax
import numpy as np

from surfaces.queries import LocalJet

_CORNERS = np.array(list(product((0, 1), repeat=3)), dtype=np.int32)


class Crossings(NamedTuple):
    """Edge-to-row map and batched geometry for one contour partition."""
    indices: dict
    points: np.ndarray
    jets: LocalJet | None

    def point(self, edge):
        return self.points[self.indices[edge]]


class Leaf(NamedTuple):
    """Grid cell in lattice units, with what its acceptance still relies on."""
    origin: tuple
    width: int
    slab: tuple | None  # (axis, bottom, top) enclosing the surface in world units
    provisional: bool   # accepted only if the stitched contour passes `certify_cuts`

    @property
    def cell(self):
        return self.origin, self.width


def _batched(query, input_count, size=256):
    """Evaluate host arrays in chunks, reusing a few compiled batch shapes."""
    evaluate = jax.jit(jax.vmap(query, (None,) + (0,) * input_count))

    def run(params, *arrays):
        chunks = []
        for start in range(0, len(arrays[0]), size):
            count = min(len(arrays[0]) - start, size)
            capacity = 1 << (count - 1).bit_length()
            ids = start + np.minimum(np.arange(capacity), count - 1)
            result = evaluate(params, *(a[ids] for a in arrays))
            chunks.append(jax.tree.map(lambda x, n=count: np.asarray(x)[:n], result))
        return jax.tree.map(lambda *parts: np.concatenate(parts), *chunks)
    return run


def _corners(origin, width):
    return origin[:, None, :] + width * _CORNERS


def _face_children(face):
    axis, origin, width = face
    half = width // 2
    u, v = (axis + 1) % 3, (axis + 2) % 3
    for i, j in product((0, half), repeat=2):
        point = list(origin)
        point[u] += i
        point[v] += j
        yield axis, tuple(point), half


def _tile_corners(face):
    axis, origin, width = face
    u, v = (axis + 1) % 3, (axis + 2) % 3
    corners = []
    for i, j in ((0, 0), (width, 0), (width, width), (0, width)):
        p = list(origin)
        p[u] += i
        p[v] += j
        corners.append(tuple(p))
    return corners


def _shared_tiles(leaves, root_width):
    """Partition each shared face using its finest incident dyadic tiles."""
    split_faces = set()
    leaf_faces = []
    for origin, width, *_ in leaves:
        faces = []
        for axis, side in product(range(3), (0, 1)):
            p = list(origin)
            p[axis] += side * width
            faces.append(((axis, tuple(p), width), side))
            size = width * 2
            while size <= root_width:
                for d in range(3):
                    if d != axis:
                        p[d] = p[d] // size * size
                split_faces.add((axis, tuple(p), size))
                size *= 2
        leaf_faces.append(faces)

    def tiles(face):
        if face in split_faces:
            for child in _face_children(face):
                yield from tiles(child)
        else:
            yield face

    return [[(tile, side) for face, side in faces for tile in tiles(face)]
            for faces in leaf_faces]


def _face_segments(leaf_tiles, values):
    """Identify each crossing by its lattice edge, including split edges."""
    tile_points = {tile: _tile_corners(tile) for faces in leaf_tiles for tile, _ in faces}
    lines = defaultdict(set)
    for points in tile_points.values():
        for point in points:
            for axis in range(3):
                line = (axis, point[(axis + 1) % 3], point[(axis + 2) % 3])
                lines[line].add(point[axis])
    lines = {key: sorted(nodes) for key, nodes in lines.items()}

    # Include coordinates introduced while tiling coarse faces.
    point_keys = sorted({p for points in tile_points.values() for p in points})
    signed = dict(zip(point_keys, values(np.asarray(point_keys)), strict=True))
    fractions = {}
    segments = {}
    for tile, points in tile_points.items():
        boundary = []
        for a, b in zip(points, points[1:] + points[:1], strict=True):
            axis = next(k for k in range(3) if a[k] != b[k])
            nodes = lines[axis, a[(axis + 1) % 3], a[(axis + 2) % 3]]
            lo, hi = sorted((a[axis], b[axis]))
            steps = nodes[bisect_left(nodes, lo):bisect_right(nodes, hi)]
            for s in (steps if a[axis] < b[axis] else steps[::-1])[:-1]:
                p = list(a)
                p[axis] = s
                boundary.append(tuple(p))
        crossings = []
        for a, b in zip(boundary, boundary[1:] + boundary[:1], strict=True):
            if (signed[a] < 0) == (signed[b] < 0):
                continue
            edge = tuple(sorted((a, b)))
            if edge not in fractions:
                p, q = edge
                fractions[edge] = float(signed[p]) / (float(signed[p]) - float(signed[q]))
            crossings.append((edge, signed[b] < 0))
        # Deterministic ambiguity rule: connect across each negative boundary run.
        segments[tile] = [(edge, crossings[(i + 1) % len(crossings)][0])
                          for i, (edge, entering) in enumerate(crossings) if entering]

    return segments, fractions


def _crossings(fractions, world, params, sample_edges, previous):
    """Reuse unchanged edge samples from the previous refinement pass."""
    if not fractions:
        return Crossings({}, np.empty((0, 3)), None)
    old = previous.indices if previous is not None else {}
    reused = [edge for edge in fractions if edge in old]
    fresh = [edge for edge in fractions if edge not in old]
    batches = []
    if reused:
        ids = [old[edge] for edge in reused]
        batches.append(jax.tree.map(lambda x: x[ids], (previous.points, previous.jets)))
    if fresh:
        endpoints = world(np.asarray(fresh))
        ratios = np.array([fractions[edge] for edge in fresh])
        batches.append(sample_edges(params, endpoints, ratios))
    points, jets = (batches[0] if len(batches) == 1 else
                    jax.tree.map(lambda a, b: np.concatenate((a, b)), *batches))
    return Crossings({e: i for i, e in enumerate(reused + fresh)}, points, jets)


def _leaf_contours(leaves, root_width, world, values, params, sample_edges, previous=None):
    leaf_tiles = _shared_tiles(leaves, root_width)
    segments, fractions = _face_segments(leaf_tiles, values)
    samples = _crossings(fractions, world, params, sample_edges, previous)
    # A new neighbor may impose different slab constraints on the same edge.
    clipped = samples._replace(points=samples.points.copy()) if any(leaf.slab for leaf in leaves) else samples
    # A true root on a crossing edge belongs to every incident certified slab.
    # Constrain the shared edge position once for all incident leaves.
    links_by_leaf = []
    for leaf, faces in zip(leaves, leaf_tiles, strict=True):
        links = {}
        for tile, side in faces:
            for a, b in segments[tile]:
                if leaf.slab is not None:
                    axis, lo, hi = leaf.slab
                    for key in (a, b):
                        point = clipped.point(key)
                        point[axis] = np.clip(point[axis], lo, hi)
                if not side:
                    a, b = b, a
                links[a] = (b, tile)
        links_by_leaf.append(links)

    return clipped, links_by_leaf, samples


def _point_sampler(surface, size=256):
    evaluate = _batched(lambda params, p: surface.signed_value(params, p), 1, size)

    def sample(params, points):
        if not len(points):
            return np.empty(0)
        result = evaluate(params, points)
        if result.shape != (len(points),) or not np.isfinite(result).all():
            raise ValueError("signed_value must return a finite scalar at each point")
        return result
    return sample


def _lattice(bounds, cells):
    """Validate a 3D box and map integer nodes 0..cells onto it."""
    lower, upper = np.asarray(bounds, np.float32)
    if (lower.shape != (3,) or upper.shape != (3,) or
            not np.isfinite([lower, upper]).all() or np.any(upper <= lower)):
        raise ValueError("bounds must be finite increasing 3D corners")

    def world(nodes):
        t = np.asarray(nodes) / cells
        return ((1 - t) * lower + t * upper).astype(np.float32)
    return lower, upper, world


def _shared_device(params):
    devices = {a.device for a in jax.tree.leaves(params) if isinstance(a, jax.Array)}
    if len(devices) > 1:
        raise ValueError("parameters must share one device")
    return next(iter(devices), None)
