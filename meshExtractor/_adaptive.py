"""Certified octree refinement shared by marching cubes and dual contouring."""
from collections import defaultdict
from operator import index
from typing import NamedTuple

import jax
import numpy as np

from meshExtractor._contours import (
    _CORNERS,
    Leaf,
    _batched,
    _corners,
    _lattice,
    _leaf_contours,
    _point_sampler,
    _shared_device,
)
from meshExtractor._verification import inconclusive_boxes
from meshExtractor.results import AdaptiveMeshResult
from surfaces.meshes import TriMesh
from surfaces.queries import require_queries


def _certify_slabs(params, classify, lo, hi, samples, tolerance, accept):
    """Try thin slabs normal to each axis on cells spanning the full footprint.

    Strict, opposite signs in the two caps put every root inside the slab.
    Continuity gives a root above every footprint point. The patch spans that
    same footprint and its clipped vertices keep every triangle in the slab.
    """
    slabs = {}
    for axis in range(3):
        below = samples[:, _CORNERS[:, axis] == 0]
        above = samples[:, _CORNERS[:, axis] == 1]
        graph = ((below.max(1) < 0) & (above.min(1) > 0) |
                 (above.max(1) < 0) & (below.min(1) > 0))
        ids = np.flatnonzero(graph & ~accept)
        if not len(ids):
            continue
        low, high = lo[ids], hi[ids]
        f, g = below[ids].astype(float), above[ids].astype(float)
        span = high[:, axis, None].astype(float) - low[:, axis, None]
        heights = low[:, axis, None] + span * f / (f - g)
        mid = (heights.min(1) + heights.max(1)) * 0.5
        # Round slab endpoints inward to retain the stated tolerance.
        bottom = np.maximum(low[:, axis], np.nextafter(
            (mid - tolerance / 2).astype(np.float32), np.float32(np.inf)))
        top = np.minimum(high[:, axis], np.nextafter(
            (mid + tolerance / 2).astype(np.float32), np.float32(-np.inf)))
        valid = (bottom <= heights.min(1)) & (heights.max(1) <= top)
        ids, bottom, top = ids[valid], bottom[valid], top[valid]
        if not len(ids):
            continue
        a = np.repeat(lo[ids, None], 2, axis=1)
        b = np.repeat(hi[ids, None], 2, axis=1)
        b[:, 0, axis], a[:, 1, axis] = bottom, top
        signs = classify(params, lo[ids], hi[ids], a, b)
        for k in np.flatnonzero(signs[:, 0] * signs[:, 1] == -1):
            i = ids[k]
            accept[i] = True
            slabs[i] = (axis, bottom[k], top[k])
    return slabs


class Assembly(NamedTuple):
    vertices: np.ndarray
    faces: np.ndarray
    rejected: list
    cell_vertices: np.ndarray | None  # fitted vertex per leaf after welding, for mesh checks


def certify_cells(params, classify, lo, hi, samples, crossing, tolerance):
    """Keep only crossing cells already certified by size or a slab."""
    accept = crossing & (np.linalg.norm(hi.astype(float) - lo, axis=1) <= tolerance)
    slabs = _certify_slabs(params, classify, lo, hi, samples, tolerance, accept)
    return accept, slabs, np.zeros_like(accept)


def make_adaptive_extractor(surface, bounds, tolerance, max_depth, sample_edges, mesh_leaves,
                            *, select_cells=certify_cells, certify_cuts=None, verify_mesh=None):
    """Select leaves, check shared contours, assemble, then check the finished mesh.

    A rejection at any stage removes that leaf and rebuilds the face partition.
    Only cells with remaining depth can be replaced by children.
    """
    require_queries(surface, "signed_value", "classify_box", "classify_subcubes")
    max_depth = index(max_depth)
    if not 0 <= max_depth <= 24 or not np.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("max_depth must be 0..24 and tolerance finite and positive")
    root_width = 1 << max_depth
    lower, upper, world = _lattice(bounds, root_width)
    point_query = _point_sampler(surface)
    classify_root = jax.jit(lambda params, lo, hi: surface.classify_box(params, lo, hi))
    classify = _batched(lambda params, lo, hi, a, b: surface.classify_subcubes(params, lo, hi, a, b), 4)

    def extract(params):
        device = _shared_device(params)
        leaves, unresolved = [], []
        cache = {}

        def values(points):
            keys = list(map(tuple, points))
            missing = sorted(set(keys).difference(cache))
            if missing:
                result = point_query(params, world(np.asarray(missing)))
                cache.update(zip(missing, result, strict=True))
            return np.array([cache[key] for key in keys])

        def children_to_visit(parents, width):
            half = width // 2
            children = _corners(parents, half)
            if not len(parents):
                return children.reshape(-1, 3)
            signs = classify(params, world(parents), world(parents + width),
                             world(children), world(children + half))
            return children[signs == 0]

        def visit(origins, width):
            while len(origins):
                lo, hi = world(origins), world(origins + width)
                if np.any(hi <= lo):
                    raise ValueError("max_depth exceeds float32 coordinate precision for these bounds")
                samples = values(_corners(origins, width).reshape(-1, 3)).reshape(-1, 8)
                crossing = (samples.min(axis=1) < 0) & (samples.max(axis=1) >= 0)
                accept, slabs, provisional = select_cells(params, classify, lo, hi, samples, crossing, tolerance)
                leaves.extend(Leaf(tuple(origins[i]), width, slabs.get(i), bool(provisional[i]))
                              for i in np.flatnonzero(accept))
                if width == 1:
                    # A sign change already proves a zero by continuity.
                    unresolved.extend((p, width) for p in origins[crossing & ~accept])
                    same_sign = ~crossing & ~accept
                    if same_sign.any():
                        pending = origins[same_sign]
                        ids = inconclusive_boxes(params, classify, lo[same_sign], hi[same_sign])
                        unresolved.extend((pending[i], width) for i in ids)
                    break
                origins = children_to_visit(origins[~accept], width)
                width //= 2

        if int(classify_root(params, lower, upper)) == 0:
            visit(np.zeros((1, 3), np.int32), root_width)

        previous = None
        while True:
            crossings, contours, previous = _leaf_contours(
                leaves, root_width, world, values, params, sample_edges, previous)
            rejected = set()
            if certify_cuts is not None:
                failed = certify_cuts(params, leaves, crossings, contours, world, tolerance)
                rejected.update(leaves[i].cell for i in failed)
            if not rejected:
                mesh = mesh_leaves(leaves, crossings, contours, world)
                rejected.update(mesh.rejected)
                if verify_mesh is not None and leaves and not rejected:
                    rejected.update(verify_mesh(params, classify, world, leaves, mesh))
                if not rejected:
                    break
            refine = {cell for cell in rejected if cell[1] > 1}
            unresolved.extend(sorted(rejected - refine))
            leaves = [leaf for leaf in leaves if leaf.cell not in rejected]
            by_width = defaultdict(list)
            for p, w in sorted(refine):
                by_width[w].append(p)
            for w, origins in by_width.items():
                visit(children_to_visit(np.asarray(origins), w), w // 2)

        boxes = np.asarray([[world(p), world(np.asarray(p) + w)] for p, w in unresolved],
                           np.float32).reshape(-1, 2, 3)
        vertices, faces, boxes = jax.device_put((mesh.vertices, mesh.faces, boxes), device)
        return AdaptiveMeshResult(TriMesh(vertices, faces), boxes)

    return extract
