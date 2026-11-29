"""Regression checks for the planar gallery's two loops and sharp corner."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from examples.planar_meshing import CORNERS, HALF_SIZE, ROTATION, extract_planar


def test_planar_contours_at_depth_eight():
    marching, dual = extract_planar(8)
    for mesh, boxes in (marching, dual):
        start, end = mesh.elements.T
        assert np.array_equal(np.sort(start), np.arange(len(mesh.vertices)))
        assert np.array_equal(np.sort(end), np.arange(len(mesh.vertices)))
        adjacency = coo_matrix((np.ones_like(start), (start, end)))
        assert connected_components(adjacency, directed=False)[0] == 2
        np.testing.assert_allclose(boxes[:, 1] - boxes[:, 0], 2 / 256)

    for signs in 2 * CORNERS - 1:
        corner = ROTATION @ (signs * HALF_SIZE)
        assert np.linalg.norm(dual.mesh.vertices - corner, axis=1).min() < 1e-6
