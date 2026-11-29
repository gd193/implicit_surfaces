"""Render the 3D sampling comparison with python -m examples.sampling.spheroid."""
from html import escape
from pathlib import Path

import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pyvista as pv

from examples.figure import Figure
from examples.visualization import INK, MUTED
from examples.vtk_scene import Scene
from surfaceSampler.resampling import curvature_weights, resample_indices
from surfaceSampler.sampler import SurfaceSampler
from surfaces.implicit.lipschitz import lipschitzImplicit


CAP = 0.9
LENGTH_SCALE = 0.8
COPPER = "#a34521"
TITLES = ("Uniform", "Curvature-weighted")
OBLIQUE = [(2.6, -3.2, 1.1), (0, 0, 0), (0, 0, 1)]
END_ON = [(4, 0, 0), (0, 0, 0), (0, 0, 1)]


def draw_surface(plot, points, axes):
    """Use world-space glyphs so markers retain their shape during rotation."""
    body = pv.Sphere(radius=1, direction=(1, 0, 0), theta_resolution=128, phi_resolution=128)
    body.scale(axes, inplace=True)
    plot.add_mesh(body, color="#e7edeb", smooth_shading=True, ambient=.38,
                  diffuse=.62, specular=.08)
    # Intersect the surface with each cap plane to mark the region being counted.
    angle = np.linspace(0, 2 * np.pi, 241)
    radius = np.sqrt(1 - CAP**2)
    for side in (-1, 1):
        ring = axes * np.column_stack((np.full_like(angle, side * CAP),
                                       radius * np.cos(angle), radius * np.sin(angle)))
        plot.add_mesh(pv.lines_from_points(ring).tube(radius=.0016), color=COPPER,
                      lighting=False)
    caps = np.abs(points[:, 0]) >= CAP * axes[0]
    bead = pv.Sphere(radius=.0065, theta_resolution=10, phi_resolution=8)
    for group, color in ((points[~caps], "#175863"), (points[caps], COPPER)):
        dots = pv.PolyData(group).glyph(geom=bead, orient=False, scale=False)
        plot.add_mesh(dots, color=color, smooth_shading=True, ambient=.56, diffuse=.44)


def set_view(plot, camera, scale, roll=0):
    plot.set_camera(*camera)
    plot.camera.ParallelProjectionOn()
    plot.camera.roll += roll
    plot.camera.parallel_scale = scale
    plot.renderer.ResetCameraClippingRange()


def render_figure(path, draws, axes, pool_size):
    fig = Figure(1000, 730)
    fig.text(55, 58, "Curvature-weighted surface sampling", 36, serif=True)
    fig.text(55, 89, f"Prolate spheroid   /   {len(draws[0]):,} draws per method from {pool_size:,} shared ray hits",
             15, color=MUTED)
    fig.line(55, 106, 945, 106)
    for col, (title, points) in enumerate(zip(TITLES, draws)):
        x = 55 + col * 465
        fig.text(x, 144, title, 22, bold=True)
        with Scene(size=(1200, 760)) as plot:
            draw_surface(plot, points, axes)
            set_view(plot, OBLIQUE, .48, 35)
            fig.image(plot.screenshot(), x, 149, 430, 272)
            set_view(plot, END_ON, .225)
            im = plot.screenshot()
            margin = (im.shape[1] - im.shape[0]) // 2
            fig.image(im[:, margin:margin + im.shape[0]], x, 478, 175, 175)
        caps = np.abs(points[:, 0]) >= CAP * axes[0]
        fig.text(x+185, 553, f"{caps.mean():.1%}", 35, serif=True, color=COPPER)
        fig.text(x+185, 580, "of draws in both caps", 15)
        fig.text(x+185, 605, f"{caps.sum():,} of {len(caps):,} draws", 14, color=MUTED)
    fig.line(55, 428, 945, 428)
    fig.text(55, 467, "View along the long axis", 18, bold=True)
    fig.line(55, 664, 945, 664)
    fig.text(55, 702, "Copper rings mark the outer 10% of each half-axis.", 15, color=MUTED)
    fig.text(945, 702, f"Weight   (1 + {LENGTH_SCALE:g} √(κ₁² + κ₂²))²", 15, align="end", color=MUTED)
    fig.save(path)


def scene_html(window):
    import io
    import json
    from zipfile import ZIP_DEFLATED, ZipFile
    from trame_vtk.modules.vtk.serializers import (
        SynchronizationContext, extract_array_hash, initialize_serializers, reference_id, serialize,
    )
    from trame_vtk.tools.vtksz2html import write_html

    initialize_serializers()
    context = SynchronizationContext()
    scene = serialize(None, window, reference_id(window), context, 1)
    camera = window.GetRenderers().GetFirstRenderer().GetActiveCamera()
    scene["extra"] = {"vtkRefId": reference_id(window), "camera": reference_id(camera),
                      "centerOfRotation": camera.GetFocalPoint()}
    hashes = {a["hash"]: dict(a, content=context.get_cached_data_array(a["hash"], False))
              for a in extract_array_hash(scene)}
    buf = io.BytesIO()
    with ZipFile(buf, "w", ZIP_DEFLATED) as archive:
        archive.writestr("index.json", json.dumps(dict(scene=scene, hashes=hashes)))
    html = io.StringIO()
    write_html(buf.getvalue(), html)
    return html.getvalue()


def export_scene(path, draws, axes):
    with Scene(shape=(1, 2), size=(1200, 430)) as plot:
        for index, points in enumerate(draws):
            plot.subplot(0, index)
            draw_surface(plot, points, axes)
        for view in plot.views.values():
            view.SetActiveCamera(plot.camera)
        plot.set_camera(np.asarray(OBLIQUE[0]) / 1.65, *OBLIQUE[1:])
        plot.camera.Roll(35)
        plot.window.Render()
        scene = escape(scene_html(plot.window), quote=True)
    path.write_text(f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width"><title>Spheroid sampling</title>
<style>
body {{max-width:64rem;margin:2rem auto;padding:0 1rem;font:1rem system-ui;color:var(--foreground,{INK})}}
h1 {{font:2.2rem Georgia,serif}} header {{display:grid;grid-template-columns:1fr 1fr}}
iframe {{display:block;width:100%;aspect-ratio:2.8;border:0}}
</style><h1>Curvature-weighted surface sampling</h1>
<header><strong>{TITLES[0]}</strong><strong>{TITLES[1]}</strong></header>
<iframe title="Rotatable spheroid samples" srcdoc="{scene}"></iframe>
<p>Drag to rotate. Copper rings mark the outer 10% of each half-axis.</p></html>""",
                    encoding="utf-8")


def main():
    axes = jnp.array([0.88, 0.20, 0.20])
    surface = lipschitzImplicit(fn=lambda a, x: jnp.linalg.norm(x / a) - 1,
                                dim=3, level_set=0., lipschitz_bound=1 / float(axes.min()))
    sampler = SurfaceSampler.from_surface(surface, max_step=8192, epsilon=0.0005)
    cast_key, draw_key = jr.split(jr.key(42))
    box = jnp.ones(3)
    hits = sampler.sample_surface_points(axes, cast_key, -box, box, num_rays=65536)
    draws = []
    for scale in (0., LENGTH_SCALE):
        weights = curvature_weights(surface, axes, hits, length_scale=scale)
        # Squaring doubles the log weight ratio between any pair of hits.
        indices = resample_indices(draw_key, jnp.square(weights), num_points=1600)
        draws.append(np.asarray(hits[indices]))
    output = Path("assets/example_results/sampling/spheroid")
    output.mkdir(parents=True, exist_ok=True)
    render_figure(output / "spheroid", draws, np.asarray(axes), len(hits))
    interactive = Path("outputs/sampling/spheroid.html")
    interactive.parent.mkdir(parents=True, exist_ok=True)
    export_scene(interactive, draws, np.asarray(axes))


if __name__ == "__main__":
    main()
