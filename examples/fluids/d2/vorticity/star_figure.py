"""Render vorticity and speed for a jet flowing around a 2D implicit obstacle."""
import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

from examples.figure import Figure
from examples.geometry import primitive
from utils.factories import add_factory, check_surface, factory_value, geometry_name
from examples.vtk_scene import palette
from examples.wos.common import volume_path
from .channel import channel_jet, run, star


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    presets = {"disk": "ball", "square": "box", "capsule": "capsule"}
    parser.add_argument("--shape", choices=("star", *presets), help="built-in obstacle (default: star)")
    add_factory(parser, "obstacle")
    args = parser.parse_args(argv)
    if args.shape and args.obstacle:
        parser.error("choose either --shape or --obstacle")
    shape = args.shape or "star"

    def preset():
        return star() if shape == "star" else primitive(presets[shape], 2, .35)

    try:
        obstacle, params = check_surface(factory_value(args, "obstacle", preset),
                                         2, "signed_value", "empty_sphere")
    except (ValueError, TypeError, ImportError, AttributeError) as exc:
        parser.error(str(exc))
    name = geometry_name(args, "obstacle", "jet") if args.obstacle else f"{shape}_jet"
    scene = channel_jet((obstacle, params), f"gallery_{name}", args.obstacle or shape)
    scene.update(nx=128, ny=65, steps=80, dt=.025, n_walks=48)
    volume = volume_path(scene["name"])
    if not volume.exists():
        run(**scene, stages=(True, False))
    with np.load(volume) as data:
        omega = data["omega"][-1].astype(float)
        speed = gaussian_filter(data["speed"][-1].astype(float), 1.5)
    ny, nx = omega.shape
    lo, hi = scene["lo"], scene["hi"]
    xs, ys = np.meshgrid(np.linspace(lo[0], hi[0], nx), np.linspace(lo[1], hi[1], ny))
    pts = jnp.asarray(np.column_stack((xs.ravel(), ys.ravel())))
    inside = np.asarray(jax.vmap(lambda x: obstacle.signed_value(params, x))(pts)).reshape(ny, nx) < 0
    fig = Figure(1080, 318)
    for i, (field, title, cmap) in enumerate(((omega, "Vorticity", "RdBu_r"),
                                              (speed, "Speed (smoothed)", "magma"))):
        x = 44 + 530 * i
        fig.text(x, 28, title, 20, bold=True)
        top = np.percentile(np.abs(field[~inside]), 99)
        bottom = 0 if i else -top
        table = palette(cmap)
        indices = np.round(255 * np.clip((field-bottom)/(top-bottom), 0, 1)).astype(np.uint8)
        pixels = table[indices]
        pixels[inside] = [60, 70, 74]
        img = Image.fromarray(pixels[::-1]).resize((880, 440), Image.Resampling.NEAREST)
        fig.image(np.asarray(img), x, 40, 440, 220)
        fig.image(np.repeat(table[::-1, None], 12, axis=1), x+447, 40, 12, 220)
        for k in (0, .5, 1):
            fig.text(x+464, 45+211*k, f"{top + k*(bottom-top):.2g}", 13)
            fig.text(x-5, 45+211*k, f"{hi[1]+k*(lo[1]-hi[1]):g}", 13, align="end")
        for k in np.linspace(0, 1, 5):
            fig.text(x+440*k, 282, f"{lo[0]+k*(hi[0]-lo[0]):g}", 13, align="middle")
        fig.text(x+220, 304, "x", 14, align="middle")
        fig.text(x-32, 152, "y", 14)
    fig.save(Path("assets/example_results/fluids") / name)


if __name__ == "__main__":
    main()
