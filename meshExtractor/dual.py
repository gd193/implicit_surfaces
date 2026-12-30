"""Adaptive dual contouring of three-dimensional signed surfaces."""
from collections import defaultdict
from functools import partial
from itertools import pairwise

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import lsq_linear

from meshExtractor._adaptive import Assembly, make_adaptive_extractor
from meshExtractor._contours import _batched
from meshExtractor._verification import mesh_verifier
from surfaces.queries import LocalJet, require_queries


def _fit_vertex(points, normals, residuals, lower, upper):
    """Box-constrained Hermite least squares, centered for rank-deficient fits."""
    center = points.mean(axis=0)
    lengths = np.linalg.norm(normals, axis=1)
    good = np.isfinite(lengths) & (lengths > 0)
    if not good.any():
        return np.clip(center, lower, upper)
    matrix = normals[good] / lengths[good, None]
    rhs = np.einsum("ij,ij->i", matrix, points[good] - center)
    # Linearize at the numerical crossing, retaining f(p) - level.
    rhs -= residuals[good] / lengths[good]
    # Weak centering selects a stable position along unconstrained directions.
    matrix = np.vstack((matrix, np.eye(points.shape[1]) * 1e-4))
    rhs = np.r_[rhs, np.zeros(points.shape[1])]
    fixed = upper == lower
    offset = lower - center
    free = ~fixed
    offset[free] = lsq_linear(matrix[:, free], rhs - matrix[:, fixed] @ offset[fixed],
                              bounds=((lower - center)[free], (upper - center)[free]),
                              method="bvls").x
    return np.clip(center + offset, lower, upper)


def _chord_error(chord, shape):
    """Midpoint sagitta of the local quadratic graph along a chord."""
    return abs(chord @ shape @ chord) / 8


def _stitch_ring(edge, wedges, vertices, faces, points, midpoint, slab_cells, shape, tolerance):
    """Walk incident leaves in contour order, including clipped boundary chains."""
    incoming = {segment for _, segment in wedges.values()}
    starts = list(wedges.keys() - incoming)
    while wedges:
        open_chain = bool(starts)
        start = starts.pop() if starts else next(iter(wedges))
        segment = start
        polygon = []
        if open_chain:
            polygon.append(midpoint(start))
        local_fan = open_chain
        while segment in wedges:
            cell, segment = wedges.pop(segment)
            polygon.append(cell)
            if segment in wedges or segment == start:
                neighbor = wedges[segment][0] if segment in wedges else polygon[0]
                if cell in slab_cells or neighbor in slab_cells:
                    polygon.append(midpoint(segment))
                    local_fan = True
            elif open_chain:
                polygon.append(midpoint(segment))
        if len(polygon) < 3:
            continue
        if local_fan:
            # Split at the common crossing to keep large-cell triangles
            # inside their certified slab and terminate open domain edges.
            pivot = len(vertices)
            vertices.append(points[edge])
            pairs = list(pairwise(polygon))
            if not open_chain:
                pairs.append((polygon[-1], polygon[0]))
            faces.extend((pivot, a, b) for a, b in pairs)
        else:
            # Three incident leaves give a transition triangle. Four
            # incident leaves give a quad. Minimize predicted error, then length.
            if len(polygon) == 4:
                a, b, c, d = (vertices[i] for i in polygon)

                use_bd = np.linalg.norm(b - d) < np.linalg.norm(a - c)
                if shape is not None:
                    delta = _chord_error(b - d, shape) - _chord_error(a - c, shape)
                    # Below FP32 resolution at the requested tolerance, use length.
                    if abs(delta) > np.finfo(np.float32).eps * tolerance:
                        use_bd = delta < 0
                if use_bd:
                    polygon = polygon[1:] + polygon[:1]
            faces.extend((polygon[0], a, b) for a, b in pairwise(polygon[1:]))


def _mesh_leaves(leaves, samples, contours, world, *, tolerance, require_regular):
    indices, points, jets = samples
    if not indices:
        return Assembly(np.empty((0, 3), np.float32), np.empty((0, 3), np.int32),
                        [leaf.cell for leaf in leaves], None)
    normals = jets.gradient
    valid = np.isfinite(jets.residual)
    if require_regular:
        valid &= np.isfinite(normals).all(axis=1) & (np.linalg.norm(normals, axis=1) > 0)
    if jets.hessian is not None:
        valid &= np.isfinite(jets.hessian).all(axis=(1, 2))
    vertices, faces, invalid = [], [], []
    rings = defaultdict(dict)
    slab_cells = set()
    cell_leaves = []

    for leaf, links in zip(leaves, contours, strict=True):
        # A second contour loop would be pinched onto the same dual vertex.
        loop = []
        if links:
            first = next(iter(links))
            edge = first
            while True:
                loop.append(edge)
                edge, _ = links[edge]
                if edge == first:
                    break
        ids = [indices[e] for e in loop]
        if not valid[ids].all():
            invalid.append(leaf.cell)
            continue
        if len(loop) != len(links) or len(np.unique(points[ids], axis=0)) < 3:
            invalid.append(leaf.cell)
            continue
        lower, upper = world(np.array([leaf.origin, np.asarray(leaf.origin) + leaf.width])).astype(float)
        cell = len(vertices)
        cell_leaves.append(leaf.cell)
        if leaf.slab is not None:
            axis, bottom, top = leaf.slab
            lower[axis], upper[axis] = bottom, top
            slab_cells.add(cell)
        vertices.append(_fit_vertex(points[ids], normals[ids], jets.residual[ids], lower, upper))
        # Include the face tile in the key: adjacent tiles can pair the
        # same two crossings when a subdivided edge crosses the surface twice.
        segments = [(min(a, b), max(a, b), links[edge][1])
                    for edge, a, b in zip(loop, ids, ids[1:] + ids[:1], strict=True)]
        for i, here in enumerate(ids):
            rings[here][segments[i]] = (cell, segments[i - 1])

    boundary_ids = {}

    def midpoint(segment):
        if segment not in boundary_ids:
            boundary_ids[segment] = len(vertices)
            vertices.append(points[list(segment[:2])].mean(axis=0))
        return boundary_ids[segment]

    for edge, wedges in rings.items():
        shape = None
        if jets.hessian is not None:
            length = np.linalg.norm(normals[edge])
            normal = normals[edge] / length
            tangent = np.eye(3) - np.outer(normal, normal)
            shape = tangent @ jets.hessian[edge] @ tangent / length
        start = len(faces)
        _stitch_ring(edge, wedges, vertices, faces, points, midpoint, slab_cells, shape, tolerance)
        if shape is not None:
            for a, b, c in faces[start:]:
                for i, j in ((a, b), (b, c), (c, a)):
                    if _chord_error(vertices[i] - vertices[j], shape) > tolerance:
                        invalid.extend(cell_leaves[k] for k in (a, b, c) if k < len(cell_leaves))
                        break

    vertices = np.asarray(vertices, np.float32).reshape(-1, 3)
    faces = np.asarray(faces, np.int32).reshape(-1, 3)
    a, b, c = vertices[faces].astype(float).transpose(1, 0, 2)
    faces = faces[np.any(np.cross(b - a, c - a) != 0, axis=1)]
    used, inverse = np.unique(faces.ravel(), return_inverse=True)
    invalid.extend(cell_leaves[i] for i in set(range(len(cell_leaves))).difference(used))
    # At exact grid ties distinct cells and boundary crossings can meet at
    # identical float32 positions. Weld these endpoints after area filtering.
    unique, welded = np.unique(vertices[used], axis=0, return_inverse=True)
    # When assembly succeeds every fitted vertex is used. They precede all
    # boundary vertices in leaf order, even when several weld to the same ID.
    cell_vertices = None if invalid else welded[:len(leaves)]
    return Assembly(unique, welded[inverse].astype(np.int32).reshape(-1, 3), invalid, cell_vertices)


def _first_order_jet(surface):
    """Pointwise Hermite data for surfaces without an enclosure requirement."""
    derivative = getattr(surface, "spatial_derivative", None)
    if derivative is None:
        derivative = jax.grad(surface.signed_value, argnums=1)

    def query(params, point):
        return LocalJet(surface.signed_value(params, point), derivative(params, point), None)

    return query


def _hermite_sampler(surface, jet, *, order):
    def hermite(params, a, b):
        field = surface.signed_value
        fa, fb = field(params, a), field(params, b)

        def bisect(_, bracket):
            lo, hi, flo, fhi = bracket
            mid = .5 * lo + .5 * hi
            fm = field(params, mid)
            left = (fm < 0) == (flo < 0)
            return (jnp.where(left, mid, lo), jnp.where(left, hi, mid),
                    jnp.where(left, fm, flo), jnp.where(left, fhi, fm))

        lo, hi, flo, fhi = jax.lax.fori_loop(0, 16, bisect, (a, b, fa, fb))
        t = flo / (flo - fhi)
        point = jnp.where(flo == 0, lo, jnp.where(fhi == 0, hi, lo + t * (hi - lo)))
        return point, jet(params, point)

    evaluate = _batched(hermite, 2)

    def sample(params, endpoints, fractions):
        result = evaluate(params, endpoints[:, 0], endpoints[:, 1])
        points, jets = jax.tree.map(lambda x: x.astype(float), result)
        if jets.residual.shape != (len(points),) or jets.gradient.shape != points.shape:
            raise ValueError("A local jet requires one scalar residual and one gradient per point")
        if order == 2 and (jets.hessian is None or jets.hessian.shape != (len(points), 3, 3)):
            raise ValueError("Second-order Hermite sampling requires a 3D Hessian per point")
        if not np.isfinite(points).all():
            raise ValueError("Hermite sampling requires finite crossings")
        return points, jets

    return sample


def _crossing_cells(params, classify, lo, hi, samples, crossing, tolerance):
    """Postpone acceptance until the fitted mesh has been checked."""
    return crossing, {}, np.zeros_like(crossing)


def make_certified_dual_contouring(surface, bounds, *, tolerance, max_depth=8):
    """Return extract(params) yielding an adaptive TriMesh and unresolved boxes.

    Hermite normals use spatial_derivative when supplied and JAX autodiff
    of signed_value otherwise. Tolerance and bounds are in world units. The
    surface must also implement classify_box and classify_subcubes.
    """
    sample = _hermite_sampler(surface, _first_order_jet(surface), order=1)
    assemble = partial(_mesh_leaves, tolerance=tolerance, require_regular=False)
    return make_adaptive_extractor(surface, bounds, tolerance, max_depth, sample, assemble)


def make_certified_hermite_dual_contouring(surface, bounds, *, tolerance, max_depth=8):
    """Fit signed first-order jets and verify finished faces and surface coverage."""
    return _make_verified_dual(surface, bounds, tolerance, max_depth, order=1)


def make_certified_curvature_dual_contouring(surface, bounds, *, tolerance, max_depth=8):
    """Adapt edge sizes and quad diagonals to second-order jets, then verify both directions."""
    return _make_verified_dual(surface, bounds, tolerance, max_depth, order=2)


def _make_verified_dual(surface, bounds, tolerance, max_depth, order):
    require_queries(surface, "make_local_jet", "check_triangle")
    sample = _hermite_sampler(surface, surface.make_local_jet(order), order=order)
    assemble = partial(_mesh_leaves, tolerance=tolerance, require_regular=True)
    return make_adaptive_extractor(surface, bounds, tolerance, max_depth, sample, assemble,
                                   select_cells=_crossing_cells, verify_mesh=mesh_verifier(surface, tolerance))
