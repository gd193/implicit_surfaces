"""Marching cubes on uniform and hierarchical grids, and with certified adaptive cells."""
from functools import partial
from operator import index

import jax
import numpy as np

from meshExtractor._adaptive import Assembly, certify_cells, make_adaptive_extractor
from meshExtractor._contours import (_CORNERS, Leaf, _batched, _corners, _lattice, _leaf_contours,
                                     _point_sampler, _shared_device)
from surfaces.meshes import TriMesh
from surfaces.queries import require_queries


def _sample_edges(params, endpoints, fractions):
    start, end = endpoints.astype(float).transpose(1, 0, 2)
    return start + fractions[:, None] * (end - start), None


def _affine_cells(params, classify, lo, hi, samples, crossing, tolerance):
    accept, slabs, _ = certify_cells(params, classify, lo, hi, samples, crossing, tolerance)
    return crossing, slabs, crossing & ~accept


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
    points = np.array([[positions.point(edge) for edge in row] for row in edges], np.float32)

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
            ids = [vertex_id(positions.point(key)) for key in loop]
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
    return Assembly(vertices[used], inverse.reshape(-1, 3).astype(np.int32), collapsed, None)


def _mesh_blocks(params, sample, world, origins, width):
    """Marching cubes on every unit cell of cubic lattice blocks."""
    offsets = np.indices((width + 1,) * 3).reshape(3, -1).T
    # Blocks share boundary points. Evaluate each once so that they agree on its sign.
    stride = origins.max(initial=0) + width + 1
    nodes = (origins[:, None] + offsets).reshape(-1, 3)
    _, first, inverse = np.unique(nodes @ [stride**2, stride, 1], return_index=True, return_inverse=True)
    grid = sample(params, world(nodes[first]))[inverse].reshape(len(origins), *(width + 1,) * 3)
    corners = np.stack([grid[(slice(None), *(slice(k, width + k) for k in corner))] for corner in _CORNERS], axis=-1)
    crossing = np.argwhere((corners.min(axis=-1) < 0) & (corners.max(axis=-1) >= 0))
    cells = origins[crossing[:, 0]] + crossing[:, 1:]
    order = np.lexsort(cells.T[::-1])
    cells, corners = cells[order], corners[tuple(crossing[order].T)]
    values = dict(zip(map(tuple, _corners(cells, 1).reshape(-1, 3)), corners.reshape(-1), strict=True))
    leaves = [Leaf(tuple(cell), 1, None, False) for cell in cells]
    positions, contours, _ = _leaf_contours(
        leaves, 1, world, lambda points: [values[p] for p in map(tuple, points)], params, _sample_edges)
    mesh = _mesh_leaves(leaves, positions, contours, world)
    return TriMesh(*jax.device_put((mesh.vertices, mesh.faces), _shared_device(params)))


def _uniform_lattice(bounds, resolution):
    world = _lattice(bounds, resolution)[2]
    if np.any(np.diff(world(np.arange(resolution + 1)[:, None]), axis=0) <= 0):
        raise ValueError("resolution exceeds float32 coordinate precision for these bounds")
    return world


def make_marching_cubes(surface, bounds, *, resolution):
    """Build an eager extract(params) on a uniform grid over a 3D box.

    Returns a TriMesh. Needs only signed_value(params, point). resolution is the
    number of cells per axis. Nothing is certified: features between grid
    points can be missed.
    """
    require_queries(surface, "signed_value")
    resolution = index(resolution)
    if resolution < 1:
        raise ValueError("resolution must be positive")
    world = _uniform_lattice(bounds, resolution)
    sample = _point_sampler(surface, size=1 << 16)

    def extract(params):
        return _mesh_blocks(params, sample, world, np.zeros((1, 3), int), resolution)

    return extract


def make_hierarchical_marching_cubes(surface, bounds, *, depth, dense_levels=3):
    """Uniform marching cubes that skips boxes proven free of the surface.

    Hierarchical mesh extraction of Sharp and Jacobson, "Spelunking the Deep"
    (2022), Section 4.7. Returns the TriMesh of make_marching_cubes with
    resolution 2**depth. A k-d tree bounds each node on its own and the last
    dense_levels halvings per axis are sampled densely. The surface must
    implement signed_value and classify_box, whose bounds decide the cost.
    """
    require_queries(surface, "signed_value", "classify_box")
    depth, dense_levels = index(depth), index(dense_levels)
    if not 0 <= dense_levels <= depth <= 20:
        raise ValueError("need 0 <= dense_levels <= depth <= 20")
    world = _uniform_lattice(bounds, 1 << depth)
    sample = _point_sampler(surface, size=1 << 16)
    classify = _batched(lambda params, lo, hi: surface.classify_box(params, lo, hi), 2, size=1 << 14)

    def extract(params):
        origins, widths = np.zeros((1, 3), int), np.full(3, 1 << depth)
        for level in range(3 * (depth - dense_levels) + 1):
            if level:
                axis = (level - 1) % 3
                widths[axis] //= 2
                origins = np.concatenate((origins, origins + widths * (np.arange(3) == axis)))
            origins = origins[classify(params, world(origins), world(origins + widths)) == 0]
            if not len(origins):
                break
        return _mesh_blocks(params, sample, world, origins, 1 << dense_levels)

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
    require_queries(surface, "classify_affine_subcubes")
    classify = _batched(lambda params, lo, hi, a, b: surface.classify_affine_subcubes(params, lo, hi, a, b), 4)
    return make_adaptive_extractor(surface, bounds, tolerance, max_depth, _sample_edges, _mesh_leaves,
                                   select_cells=_affine_cells, certify_cuts=partial(_certify_cuts, classify))
