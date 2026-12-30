"""Marching cubes on a uniform grid, and with certified adaptive cells."""
from functools import partial
from operator import index

import jax
import numpy as np

from meshExtractor._adaptive import _require_queries, make_adaptive_extractor
from meshExtractor._contours import (_CORNERS, Leaf, _batched, _lattice, _leaf_contours, _point_sampler,
                                     _shared_device)
from surfaces.meshes import TriMesh


def _sample_edges(params, endpoints, fractions):
    start, end = endpoints.astype(float).transpose(1, 0, 2)
    return start + fractions[:, None] * (end - start)


def _certify_cuts(classify, params, leaves, positions, contours, world, tolerance):
    """Return the provisional leaves whose contour misses the surface tolerance.

    On each cut edge, certify opposite signs for the two portions outside a
    tolerance bracket around its stored vertex. Every affine function in the
    surface's family then vanishes on that edge inside the bracket, so its plane
    section and the triangulated contour correspond within the tolerance.
    See docs/mesh_extraction.md for both directions of the distance bound.
    """
    ids = [i for i, leaf in enumerate(leaves) if leaf.provisional and contours[i]]
    if not ids:
        return []
    # Pad ragged contours by repeating an edge, keeping compiled shapes few.
    size = max(8, 1 << (max(len(contours[i]) for i in ids) - 1).bit_length())
    edges = [(list(contours[i]) + [next(iter(contours[i]))] * size)[:size] for i in ids]
    origins = np.array([leaves[i].origin for i in ids])
    lo, hi = world(origins), world(origins + np.array([[leaves[i].width] for i in ids]))
    start, end = np.moveaxis(world(np.array(edges)), 2, 0)
    points = np.array([[positions[edge] for edge in row] for row in edges], np.float32)

    # Reserve the rounding error of a stored fan center, then round inward.
    scale = np.linalg.norm(np.maximum(np.abs(lo), np.abs(hi)).astype(float), axis=1)
    radius = np.maximum(tolerance - 2 * np.finfo(np.float32).eps * scale, 0)[:, None, None]
    left = np.maximum(start, np.nextafter((points - radius).astype(np.float32), points))
    right = np.minimum(end, np.nextafter((points + radius).astype(np.float32), points))
    signs = classify(params, lo, hi, np.concatenate((start, right), axis=1),
                     np.concatenate((left, end), axis=1))
    certified = np.all(signs[:, :size] * signs[:, size:] == -1, axis=1)
    return [i for i, ok in zip(ids, certified, strict=True) if not ok]


def _mesh_leaves(leaves, positions, links_by_leaf, world):
    vertices, triangles, owners = [], [], []
    vertex_ids = {}

    def vertex_id(point):
        key = tuple(np.asarray(point, np.float32))
        if key not in vertex_ids:
            vertex_ids[key] = len(vertices)
            vertices.append(key)
        return vertex_ids[key]

    for owner, links in enumerate(links_by_leaf):
        while links:
            start = next(iter(links))
            loop = [start]
            edge, _ = links.pop(start)
            while edge != start:
                loop.append(edge)
                edge, _ = links.pop(edge)
            ids = [vertex_id(positions[key]) for key in loop]
            if len(set(ids)) < 3:
                continue
            if len(ids) == 3:
                triangles.append(ids)
                owners.append(owner)
                continue
            if len(ids) == 4:
                a, b, c, d = (np.asarray(vertices[i], float) for i in ids)
                # A consistent diagonal retains all four boundary segments.
                if np.dot(np.cross(b - a, c - a), np.cross(c - a, d - a)) > 0:
                    triangles.extend((ids[:3], (ids[0], ids[2], ids[3])))
                    owners.extend((owner, owner))
                    continue
            center = np.mean([vertices[i] for i in ids], axis=0, dtype=float)
            middle = vertex_id(center)
            fan = [(a, b, middle) for a, b in zip(ids, ids[1:] + ids[:1], strict=True)]
            triangles.extend(fan)
            owners.extend([owner] * len(fan))

    vertices = np.asarray(vertices, np.float32).reshape(-1, 3)
    faces = np.asarray(triangles, np.int32).reshape(-1, 3)
    a, b, c = vertices[faces].astype(float).transpose(1, 0, 2)
    keep = np.any(np.cross(b - a, c - a) != 0, axis=1)
    owners = np.asarray(owners, int)
    # The cut certificate covers a complete contour, not a fan missing triangles.
    keep &= ~np.isin(owners, [i for i in owners[~keep] if leaves[i].provisional])
    faces = faces[keep]
    meshed = set(owners[keep])
    collapsed = [leaf.cell for i, leaf in enumerate(leaves) if i not in meshed]
    used, inverse = np.unique(faces.reshape(-1), return_inverse=True)
    return (vertices[used],
            inverse.reshape(-1, 3).astype(np.int32), collapsed)


def make_marching_cubes(surface, bounds, *, resolution):
    """Build an eager extract(params) on a uniform grid over a 3D box.

    Returns a TriMesh. Needs only signed_value(params, point). resolution is the
    number of cells per axis. Nothing is certified: features between grid
    points can be missed.
    """
    _require_queries(surface, "signed_value")
    resolution = index(resolution)
    if resolution < 1:
        raise ValueError("resolution must be positive")
    world = _lattice(bounds, resolution)[2]
    if np.any(np.diff(world(np.arange(resolution + 1)[:, None]), axis=0) <= 0):
        raise ValueError("resolution exceeds float32 coordinate precision for these bounds")
    sample = _point_sampler(surface, size=1 << 16)

    def extract(params):
        device = _shared_device(params)
        nodes = np.indices((resolution + 1,) * 3).reshape(3, -1).T
        grid = sample(params, world(nodes)).reshape((resolution + 1,) * 3)
        count = sum((grid < 0)[tuple(slice(k, resolution + k) for k in corner)].astype(np.int8)
                    for corner in _CORNERS)
        leaves = [Leaf(tuple(cell), 1, None, False) for cell in np.argwhere((count > 0) & (count < 8))]
        positions, contours = _leaf_contours(leaves, 1, world, lambda p: grid[tuple(p.reshape(-1, 3).astype(int).T)],
                                             params, _sample_edges)
        vertices, faces, _ = _mesh_leaves(leaves, positions, contours, world)
        return TriMesh(*jax.device_put((vertices, faces), device))

    return extract


def make_certified_marching_cubes(surface, bounds, *, tolerance, max_depth=8):
    """Build an eager extract(params) with adaptive, certified cells in a 3D box.

    Returns an AdaptiveMeshResult with a TriMesh and unresolved boxes.
    tolerance is a world-space, two-sided distance bound within accepted leaves.
    Unresolved leaves contribute their AABB instead of triangles. The surface
    must be continuous and implement signed_value, classify_box and
    classify_subcubes.
    """
    return make_adaptive_extractor(surface, bounds, tolerance, max_depth, _sample_edges, _mesh_leaves)


def make_certified_affine_marching_cubes(surface, bounds, *, tolerance, max_depth=8):
    """Certified marching cubes that also accepts large cells cut at any angle.

    Same arguments and result as make_certified_marching_cubes. The surface
    must also implement classify_affine_subcubes.
    """
    _require_queries(surface, "classify_affine_subcubes")
    classify = _batched(lambda params, lo, hi, a, b: surface.classify_affine_subcubes(params, lo, hi, a, b), 4)
    return make_adaptive_extractor(surface, bounds, tolerance, max_depth, _sample_edges, _mesh_leaves,
                                   partial(_certify_cuts, classify))
