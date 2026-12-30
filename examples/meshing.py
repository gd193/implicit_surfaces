"""Regenerate the depth-eight mesh extraction figures with python -m examples.meshing."""
from pathlib import Path
from xml.etree import ElementTree as ET

import jax
import jax.numpy as jnp
import numpy as np
import pyvista as pv

from examples.figure import Figure
from examples.geometry import SATURN_BLEND, saturn
from examples.planar_meshing import HALF_SIZE, ROTATION, extract_planar
from examples.visualization import INK, MUTED, TEAL
from examples.vtk_scene import Scene
from meshExtractor import (make_certified_affine_marching_cubes, make_certified_dual_contouring,
                           make_certified_marching_cubes)
from surfaces.implicit.affine import affineImplicit
from surfaces.implicit.affine_arithmetic import convex_rule, line_rule, register_activation
from surfaces.implicit.primitives import smooth_union


DEPTH = 8
OUTPUT = Path(__file__).resolve().parents[1] / "assets/example_results/meshing"
CORNER = ROTATION @ HALF_SIZE
STEP = 2. / 2**DEPTH


@jax.jit
def _radius(squared):
    return jnp.sqrt(jnp.maximum(squared, 0.))


@jax.jit
def _blend(x):
    return -smooth_union(-x, 0., SATURN_BLEND)


# A squared distance can have a negative affine lower bound. On intervals
# touching zero use the constant range, elsewhere use the square-root chord.
register_activation(_radius, line_rule(
    _radius, lambda lo, hi: jnp.where(lo > 0, 1 / (_radius(lo) + _radius(hi)), 0.),
    lambda slope, lo, hi: [jnp.where(slope > 0, .25 / slope**2, 0.)]))
register_activation(_blend, convex_rule(
    _blend, lambda x: jnp.clip(.5 + x / (2 * SATURN_BLEND), 0., 1.),
    lambda slope: (2 * slope - 1) * SATURN_BLEND))


def affine_saturn(p, x):
    """Express Saturn's distances and smooth minimum with registered unary rules."""
    planet, ring = p["planet"], p["ring"]
    a = _radius(jnp.sum((x - planet["center"])**2)) - planet["radius"]
    q = p["rotation"] @ x - ring["center"]
    radial = _radius(jnp.sum(q[:2]**2) + 1e-12) - ring["major"]
    b = _radius(radial**2 + q[2]**2 + 1e-12) - ring["minor"]
    return a - _blend(a - b)


def planar_view(fig, mesh, x, width, height, center, scale, detail):
    """Draw true mesh edges in a clipped viewport with equal axis scales."""
    view = fig.element("svg", x=x, y=80, width=width, height=height, overflow="hidden")
    pixels = (mesh.vertices - center) * [scale, -scale] + [width / 2, height / 2]
    if detail:
        offset = np.array([width / 2, height / 2]) - center * [scale, -scale]
        for axis, limit in enumerate([width, height]):
            for t in np.arange(offset[axis] % (STEP * scale), limit, STEP * scale):
                attrs = (dict(x1=str(t), x2=str(t), y1="0", y2=str(height)) if axis == 0 else
                         dict(y1=str(t), y2=str(t), x1="0", x2=str(width)))
                ET.SubElement(view, "line", **attrs, stroke="#dce6e6")
    segments = pixels[mesh.elements]
    visible = ((segments.max(axis=1) >= 0) & (segments.min(axis=1) <= [width, height])).all(axis=1)
    path = " ".join(f"M {a:.3f} {b:.3f} L {c:.3f} {d:.3f}"
                    for a, b, c, d in segments[visible].reshape(-1, 4))
    ET.SubElement(view, "path", d=path, stroke=TEAL, fill="none",
                  **{"stroke-width": "2.6", "stroke-linecap": "round"})
    if detail:
        for px, py in pixels[((pixels >= 0) & (pixels <= [width, height])).all(axis=1)]:
            ET.SubElement(view, "circle", cx=str(px), cy=str(py), r="3.2", fill=INK)
    else:
        cx, cy = (CORNER - center) * [scale, -scale] + [width / 2, height / 2]
        ET.SubElement(view, "circle", cx=str(cx), cy=str(cy), r="8", stroke="#ae552c", fill="none")


def render(method, dim, result):
    mesh, boxes = result
    fig = Figure(800, 365)
    title = {"marching": "Marching squares" if dim == 2 else "Marching cubes",
             "dual": "Dual contouring", "affine": "Affine marching cubes"}[method]
    fig.text(24, 36, title, 27, serif=True)
    fig.text(776, 34, f"{dim}D   /   depth {DEPTH}", 16, align="end", color=MUTED)
    fig.line(24, 48, 776, 48)
    if dim == 2:
        fig.text(24, 72, "Plate with circular cutout", 15)
        fig.text(505, 72, "Upper corner · grid and vertices", 15)
        planar_view(fig, mesh, 24, 460, 229, np.zeros(2), 174, False)
        planar_view(fig, mesh, 505, 271, 229, CORNER, 6400, True)
        units = "segments"
    else:
        fig.text(24, 72, "Sphere and tilted ring", 15)
        fig.text(505, 72, "Ring detail · triangle edges", 15)
        faces = np.asarray(mesh.elements)
        body = pv.PolyData(np.asarray(mesh.vertices), np.column_stack((np.full(len(faces), 3), faces)))
        direction = np.array([1.1, -2.9, 1.65])
        # Frame the front of the ring, then magnify the same point in every mesh.
        ring_point = np.array([0., -.72 * np.cos(np.radians(25.)), .72 * np.sin(np.radians(25.))])
        for x, width, focus, scale, edges in ((24, 460, np.zeros(3), .52, False),
                                              (505, 271, ring_point, .054, True)):
            with Scene(size=(width * 3, 229 * 3)) as scene:
                actor = scene.add_mesh(body, color="#77b8b4", ambient=.24, diffuse=.76)
                prop = actor.GetProperty()
                prop.SetEdgeVisibility(edges)
                prop.SetEdgeColor(.10, .24, .25)
                scene.set_camera(focus + direction, focus, (0, 0, 1))
                scene.camera.ParallelProjectionOn()
                scene.camera.SetParallelScale(scale)
                fig.image(scene.screenshot(), x, 80, width, 229)
        units = "triangles"
    fig.line(24, 321, 776, 321)
    fig.text(24, 347, f"{len(mesh.elements):,} {units}", 17, bold=True)
    fig.text(776, 347, f"{len(boxes):,} unresolved cells", 15, color=MUTED, align="end")
    fig.save(OUTPUT / f"{method}_{dim}d")


def main():
    for method, result in zip(("marching", "dual"), extract_planar(DEPTH), strict=True):
        render(method, 2, result)
    lipschitz, params = saturn()
    affine = affineImplicit(fn=affine_saturn, arithmetic="affine_full", level_set=0., dim=3)
    tolerance = np.nextafter(np.sqrt(3.) * STEP, np.inf)
    for method, factory, surface in (
        ("marching", make_certified_marching_cubes, lipschitz),
        ("dual", make_certified_dual_contouring, lipschitz),
        ("affine", make_certified_affine_marching_cubes, affine),
    ):
        extract = factory(surface, ((-1.,) * 3, (1.,) * 3), tolerance=tolerance, max_depth=DEPTH)
        render(method, 3, extract(params))


if __name__ == "__main__":
    main()
