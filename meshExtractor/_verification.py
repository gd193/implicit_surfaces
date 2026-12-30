"""Depth-limit exclusion and two-sided distance checks for fitted meshes."""
import numpy as np
from scipy.spatial import cKDTree

from meshExtractor._contours import _CORNERS, _batched


def _witness_distance(points, triangles, tree):
    """Upper bound on distance to the mesh via nearby convex combinations.

    A centroid search only selects candidates. Even if it misses the nearest
    face, each witness lies on a triangle, so the test stays conservative.
    """
    _, ids = tree.query(points, k=list(range(1, min(4, len(triangles)) + 1)))
    a, b, c = np.moveaxis(triangles[ids], 2, 0)
    u, v, d = b - a, c - a, points[:, None] - a
    normal = np.cross(u, v)
    # Barycentric coordinates of the projected point, scaled by area squared.
    x = (normal * np.cross(d, v)).sum(-1)
    y = (normal * np.cross(u, d)).sum(-1)
    weights = np.maximum(np.stack(((normal * normal).sum(-1) - x - y, x, y), -1), 0.)
    weights /= weights.sum(-1, keepdims=True)
    witnesses = np.einsum("nki,nkij->nkj", weights, triangles[ids])
    return np.linalg.norm(points[:, None] - witnesses, axis=-1).min(axis=1)


def _split_boxes(lo, hi):
    mid = .5 * lo + .5 * hi
    return (np.where(_CORNERS, mid[:, None], lo[:, None]),
            np.where(_CORNERS, hi[:, None], mid[:, None]))


def inconclusive_boxes(params, classify, lo, hi):
    """Try tighter local signs before reporting same-sign cells as unresolved.

    Only subdivide the proof domain. A single undecided descendant keeps its
    entire original cell unresolved. Bound the work on loose enclosures.
    """
    owners = np.arange(len(lo))
    unresolved = np.zeros(len(lo), bool)
    for depth in range(5):
        uncertain = classify(params, lo, hi, lo[:, None], hi[:, None])[:, 0] == 0
        owners = owners[uncertain]
        if depth == 4 or not len(owners):
            unresolved[owners] = True
            break
        # Stop individual proof trees that would branch too widely.
        unresolved |= np.bincount(owners, minlength=len(unresolved)) > 16
        keep = ~unresolved[owners]
        if not keep.any():
            break
        ids = np.flatnonzero(uncertain)[keep]
        lo, hi = (box.reshape(-1, 3) for box in _split_boxes(lo[ids], hi[ids]))
        owners = np.repeat(owners[keep], 8)
    return np.flatnonzero(unresolved)


def _uncovered(params, classify, lo, hi, triangles, tree, tolerance):
    """Cover possible zeros by balls about actual mesh points.

    Split verification boxes independently of the extraction lattice. Stop
    after four levels to bound work per leaf, then request mesh refinement.
    """
    owners = np.arange(len(lo))
    for _ in range(4):
        a, b = _split_boxes(lo, hi)
        parent, child = np.nonzero(classify(params, lo, hi, a, b) == 0)
        owners, lo, hi = owners[parent], a[parent, child], b[parent, child]
        if not len(owners):
            break
        centers = .5 * (lo.astype(float) + hi)
        radius = np.linalg.norm(hi - centers, axis=1)
        possible = radius < tolerance
        covered = np.zeros(len(owners), bool)
        if possible.any():
            distance = _witness_distance(centers[possible], triangles, tree)
            covered[possible] = distance + radius[possible] <= tolerance
        owners, lo, hi = owners[~covered], lo[~covered], hi[~covered]
        if not len(owners):
            break
    return np.unique(owners)


def mesh_verifier(surface, tolerance):
    """Check final faces against the field and the surviving cells against the mesh."""
    check = _batched(lambda params, triangle: surface.check_triangle(params, triangle, tolerance), 1)

    def verify(params, classify, world, leaves, mesh):
        triangles = mesh.vertices[mesh.faces]
        failed = mesh.faces[~check(params, triangles)]
        if len(failed):
            # Each face contains at least one fitted vertex. A welded vertex
            # can belong to multiple leaves, all of which must be revisited.
            ids = np.flatnonzero(np.isin(mesh.cell_vertices, failed))
            return [leaves[i].cell for i in ids]
        cells = [leaf.cell for leaf in leaves]
        triangles = triangles.astype(float)
        tree = cKDTree(triangles.mean(axis=1))
        rejected = []
        # Keep the working set bounded even if every sub-box needs refinement.
        for start in range(0, len(cells), 64):
            batch = cells[start:start + 64]
            origins, widths = map(np.asarray, zip(*batch, strict=True))
            lo, hi = world(origins), world(origins + widths[:, None])
            ids = _uncovered(params, classify, lo, hi, triangles, tree, tolerance)
            rejected.extend(batch[i] for i in ids)
        return rejected

    return verify
