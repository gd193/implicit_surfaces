"""Regenerate the mesh extraction gallery with python -m examples.meshing."""
import argparse
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree as ET

import jax
import jax.numpy as jnp
import numpy as np
import pyvista as pv

from examples.figure import Figure
from examples.geometry import SATURN_BLEND, polynomial_torus, saturn
from examples.planar_meshing import HALF_SIZE, ROTATION, extract_planar
from examples.visualization import INK, MUTED, TEAL
from examples.vtk_scene import Scene
from meshExtractor import (
    make_certified_affine_marching_cubes,
    make_certified_curvature_dual_contouring,
    make_certified_dual_contouring,
    make_certified_hermite_dual_contouring,
    make_certified_marching_cubes,
)
from surfaces.implicit.affine import affineImplicit
from surfaces.implicit.affine_arithmetic import (
    convex_rule,
    line_rule,
    register_activation,
)
from surfaces.implicit.primitives import smooth_union

DEPTH = 8
OUTPUT = Path(__file__).resolve().parents[1] / "assets/example_results/meshing"
CORNER = ROTATION @ HALF_SIZE
STEP = 2. / 2**DEPTH


@dataclass(frozen=True)
class MeshView:
    label: str
    scale: float
    focus: np.ndarray
    detail_scale: float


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


def render(name, title, result, *, depth, view=None):
    mesh, boxes = result
    dim = mesh.vertices.shape[1]
    fig = Figure(800, 365)
    fig.text(24, 36, title, 27, serif=True)
    fig.text(776, 34, f"{dim}D   /   depth {depth}", 16, align="end", color=MUTED)
    fig.line(24, 48, 776, 48)
    if dim == 2:
        fig.text(24, 72, "Plate with circular cutout", 15)
        fig.text(505, 72, "Upper corner · grid and vertices", 15)
        planar_view(fig, mesh, 24, 460, 229, np.zeros(2), 174, False)
        planar_view(fig, mesh, 505, 271, 229, CORNER, 6400, True)
        units = "segments"
    else:
        fig.text(24, 72, view.label, 15)
        fig.text(505, 72, "Ring detail · triangle edges", 15)
        faces = np.asarray(mesh.elements)
        body = pv.PolyData(np.asarray(mesh.vertices), np.column_stack((np.full(len(faces), 3), faces)))
        direction = np.array([1.1, -2.9, 1.65])
        for x, width, focus, scale, edges in ((24, 460, np.zeros(3), view.scale, False),
                                              (505, 271, view.focus, view.detail_scale, True)):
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
    fig.save(OUTPUT / f"{name}_{dim}d")


def render_plate():
    marching, dual = extract_planar(DEPTH)
    render("marching", "Marching squares", marching, depth=DEPTH)
    render("dual", "Dual contouring", dual, depth=DEPTH)


def render_saturn():
    lipschitz, params = saturn()
    affine = affineImplicit(fn=affine_saturn, arithmetic="affine_full", level_set=0., dim=3)
    ring_point = np.asarray(params["rotation"]).T @ [0., -float(params["ring"]["major"]), 0.]
    view = MeshView("Sphere and tilted ring", .52, ring_point, .054)
    tolerance = np.nextafter(np.sqrt(3.) * STEP, np.inf)
    for name, title, factory, surface in (
        ("marching", "Marching cubes", make_certified_marching_cubes, lipschitz),
        ("dual", "Dual contouring", make_certified_dual_contouring, lipschitz),
        ("affine", "Affine marching cubes", make_certified_affine_marching_cubes, affine),
    ):
        extract = factory(surface, ((-1.,) * 3, (1.,) * 3), tolerance=tolerance, max_depth=DEPTH)
        render(name, title, extract(params), depth=DEPTH, view=view)


def render_torus():
    from surfaces.implicit.jnp_bounded import jnpboundedImplicit

    depth, tolerance = 6, .1
    params = {"center": jnp.zeros(3, dtype=jnp.float32), "major": jnp.float32(.65), "minor": jnp.float32(.25)}
    view = MeshView(f"Polynomial torus · tolerance {tolerance}", .64,
                    np.array([0., -params["major"], 0.]), .23)
    for degree, title, factory in (
        (1, "Affine marching cubes", make_certified_affine_marching_cubes),
        (2, "Hermite dual contouring", make_certified_hermite_dual_contouring),
        (3, "Curvature-guided dual contouring", make_certified_curvature_dual_contouring),
    ):
        surface = jnpboundedImplicit(degree, fn=polynomial_torus, dim=3, level_set=0.,
                                     interval_representation="endpoints")
        extract = factory(surface, ((-1.5,) * 3, (1.5,) * 3), tolerance=tolerance, max_depth=depth)
        render(f"taylor{degree}", f"Taylor {degree} · {title}", extract(params), depth=depth, view=view)


def main():
    scenes = {"plate": render_plate, "saturn": render_saturn, "torus": render_torus}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=scenes, help="Render one scene (default: all)")
    args = parser.parse_args()
    for name, draw in scenes.items():
        if args.scene is None or args.scene == name:
            draw()


if __name__ == "__main__":
    main()
