"""Render vorticity and speed for a jet flowing around a 2D implicit obstacle."""
import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter

from examples.figure import Figure
from utils.factories import add_factory, check_surface, factory_value, geometry_name
from utils.video import video_writer
from examples.vtk_scene import palette
from examples.wos.common import volume_path
from .channel import ANALYTIC_JET_SHAPES, analytic_gallery_jet, channel_jet, obstacle_jet, run


def field_pixels(field, inside, table, bottom, top):
    levels = np.clip((field - bottom) / (top - bottom), 0, 1) if top > bottom else np.zeros_like(field)
    pixels = table[np.round(255 * levels).astype(np.uint8)]
    pixels[inside] = [60, 70, 74]
    return pixels[::-1]


def field_frame(omega, speed, inside, panels, time, size):
    width, height = size
    font = ImageFont.load_default(size=17)
    frame = Image.new("RGB", (2 * width + 12, height + 32), "white")
    draw = ImageDraw.Draw(frame)
    fields = omega.astype(np.float32), gaussian_filter(speed.astype(np.float32), 1.5)
    for i, (field, (title, table, bottom, top)) in enumerate(zip(fields, panels)):
        x = i * (width + 12)
        draw.text((x + 4, 5), title, fill="#182c38", font=font)
        pixels = Image.fromarray(field_pixels(field, inside, table, bottom, top))
        if pixels.size != size:
            pixels = pixels.resize(size, Image.Resampling.BOX)
        frame.paste(pixels, (x, 32))
    draw.text((frame.width - 4, 5), f"t = {time:.3f}", anchor="rt", fill="#182c38", font=font)
    return frame


def save_preview(path, omega, speed, inside, panels, times):
    frames = [field_frame(w, v, inside, panels, t, (320, 160))
              for w, v, t in zip(omega, speed, times)]
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=80, loop=0, quality=80)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shape", choices=("armadillo", *ANALYTIC_JET_SHAPES),
                        help="built-in obstacle (default: armadillo)")
    add_factory(parser, "obstacle")
    args = parser.parse_args(argv)
    if args.shape and args.obstacle:
        parser.error("choose either --shape or --obstacle")
    shape = args.shape or "armadillo"
    name = geometry_name(args, "obstacle", "jet") if args.obstacle else f"{shape}_jet"
    try:
        if shape == "armadillo" and not args.obstacle:
            scene = obstacle_jet(args)
        elif not args.obstacle:
            scene = analytic_gallery_jet(shape)
        else:
            obstacle = check_surface(factory_value(args, "obstacle"), 2, "signed_value", "empty_sphere", "step_policy")
            scene = channel_jet(obstacle, f"gallery_{name}_1024x512_800f_upstream", args.obstacle or shape)
            scene.update(nx=1024, ny=512, steps=800, dt=.025, n_walks=48)
    except (ValueError, TypeError, ImportError, AttributeError) as exc:
        parser.error(str(exc))
    volume = volume_path(scene["name"])
    if not cached_volume_matches(volume, scene["initial_jet_front"]):
        run(**scene, stages=(True, False))
    render_figure(scene, volume, Path("assets/example_results/fluids") / name)


def cached_volume_matches(path, front):
    if not path.is_file():
        return False
    with np.load(path) as data:
        return "initial_jet_front" in data and float(data["initial_jet_front"]) == front


def render_figure(scene, volume, path, *, movie=None):
    steps = scene["steps"]
    indices = np.linspace(0, steps - 1, min(steps, 101)).round().astype(int)
    with np.load(volume) as data:
        omega = data["omega"]
        speed = data["speed"]
        dt = float(data["dt"])
    ny, nx = omega.shape[1:]
    lo, hi = scene["lo"], scene["hi"]
    xs, ys = np.meshgrid(np.linspace(lo[0], hi[0], nx), np.linspace(lo[1], hi[1], ny))
    pts = jnp.asarray(np.column_stack((xs.ravel(), ys.ravel())))
    obstacle, params = scene["surface"].obstacle, scene["geometry"]["obstacle"]
    inside = np.asarray(jax.vmap(lambda x: obstacle.signed_value(params, x))(pts)).reshape(ny, nx) < 0
    fig = Figure(1080, 318)
    panels = []
    final_fields = [(omega[-1].astype(float), "Vorticity", "RdBu_r"),
                    (gaussian_filter(speed[-1].astype(float), 1.5), "Speed (smoothed)", "magma")]
    for i, (field, title, cmap) in enumerate(final_fields):
        x = 44 + 530 * i
        fig.text(x, 28, title, 20, bold=True)
        top = np.percentile(np.abs(field[~inside]), 99)
        bottom = 0 if i else -top
        table = palette(cmap)
        panels.append((title, table, bottom, top))
        fig.image(field_pixels(field, inside, table, bottom, top), x, 40, 440, 220)
        fig.image(np.repeat(table[::-1, None], 12, axis=1), x+447, 40, 12, 220)
        for k in (0, .5, 1):
            fig.text(x+464, 45+211*k, f"{top + k*(bottom-top):.2g}", 13)
            fig.text(x-5, 45+211*k, f"{hi[1]+k*(lo[1]-hi[1]):g}", 13, align="end")
        for k in np.linspace(0, 1, 5):
            fig.text(x+440*k, 282, f"{lo[0]+k*(hi[0]-lo[0]):g}", 13, align="middle")
        fig.text(x+220, 304, "x", 14, align="middle")
        fig.text(x-32, 152, "y", 14)
    fig.save(path)
    save_preview(path.with_suffix(".webp"), omega[indices], speed[indices], inside, panels, indices * dt)
    if movie is not None:
        with video_writer(movie, (2 * nx + 12, ny + 32), 30) as write:
            for i, (w, v) in enumerate(zip(omega, speed)):
                write(np.asarray(field_frame(w, v, inside, panels, i * dt, (nx, ny))))


if __name__ == "__main__":
    main()
