"""Render the 3D sampling comparison with python -m examples.sampling.spheroid."""
from html import escape
from pathlib import Path

import jax.numpy as jnp
import jax.random as jr
import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
from matplotlib.lines import Line2D

from examples.visualization import INK, MUTED, RULE, plotter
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
    plot.camera_position = camera
    plot.enable_parallel_projection()
    plot.camera.roll += roll
    plot.camera.parallel_scale = scale
    plot.reset_camera_clipping_range()
    plot.render()


def render_figure(path, draws, axes, pool_size):
    fig = plt.figure(figsize=(10, 7.3), facecolor="white")
    def label(x, y, value, size, **style):
        fig.text(x, y, value, fontsize=size, va="center", color=style.pop("color", INK),
                 **style)

    def rule(y):
        fig.add_artist(Line2D([.055, .945], [y, y], transform=fig.transFigure,
                              color=RULE, linewidth=.8))

    label(.055, .952, "Curvature-weighted surface sampling", 26, family="STIXGeneral")
    label(.055, .902, f"Prolate spheroid   /   {len(draws[0]):,} draws per method from {pool_size:,} shared ray hits",
          10.5, color=MUTED)
    rule(.871)
    for col, (title, points) in enumerate(zip(TITLES, draws)):
        x = .055 + col * .465
        label(x, .833, title, 15, weight="semibold")
        with plotter(size=(1200, 760)) as plot:
            plot.enable_anti_aliasing("ssaa")
            draw_surface(plot, points, axes)
            set_view(plot, OBLIQUE, .48, 35)
            ax = fig.add_axes([x, .425, .427, .382])
            ax.imshow(plot.screenshot(return_img=True))
            ax.set_axis_off()

            set_view(plot, END_ON, .225)
            ax = fig.add_axes([x-.003, .111, .172, .245])
            # A square crop of the same camera isolates the axial view.
            im = plot.screenshot(return_img=True)
            margin = (im.shape[1] - im.shape[0]) // 2
            ax.imshow(im[:, margin:margin + im.shape[0]])
            ax.set_axis_off()
        caps = np.abs(points[:, 0]) >= CAP * axes[0]
        label(x+.184, .274, f"{caps.mean():.1%}", 24, family="STIXGeneral", color=COPPER)
        label(x+.184, .225, "of draws in both caps", 10.3)
        label(x+.184, .188, f"{caps.sum():,} of {len(caps):,} draws", 9.4, color=MUTED)
    rule(.416)
    label(.055, .376, "View along the long axis", 12, weight="semibold")
    rule(.103)
    label(.055, .056, "Copper rings mark the outer 10% of each half-axis.", 10.2, color=MUTED)
    label(.945, .056, rf"Weight   $\left(1 + {LENGTH_SCALE:g}\,\sqrt{{\kappa_1^2 + \kappa_2^2}}\right)^2$", 10.2,
          color=MUTED, ha="right")
    fig.savefig(path.with_suffix(".png"), dpi=200)
    fig.savefig(path.with_suffix(".pdf"), dpi=200)
    plt.close(fig)


def export_scene(path, draws, axes):
    with plotter(shape=(1, 2), size=(1200, 430)) as plot:
        for index, points in enumerate(draws):
            plot.subplot(0, index)
            draw_surface(plot, points, axes)
        plot.link_views()
        # Set distance explicitly for the perspective camera in the web viewer.
        plot.camera_position = OBLIQUE
        plot.camera.position = np.asarray(OBLIQUE[0]) / 1.65
        plot.camera.roll += 35
        plot.reset_camera_clipping_range()
        scene = escape(plot.export_html(None).getvalue(), quote=True)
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
