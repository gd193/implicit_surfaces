"""Render comparable views directly from the saved primitive Poisson fields."""
import json

import numpy as np
import pyvista as pv

from examples.visualization import MUTED, TEAL, figure_line, figure_text, plotter


def _cutaway(p, field, x, y, side, colors):
    n = field.shape[0]
    grid = pv.ImageData(dimensions=(n + 1,) * 3, spacing=(2 / n,) * 3, origin=(-1.,) * 3)
    grid.cell_data["u"] = field.ravel(order="F")
    valid = np.isfinite(field)
    mid = n // 2
    valid[mid:, :n - mid, mid:] = False
    skin = grid.extract_cells(valid.ravel(order="F")).extract_surface(algorithm="dataset_surface")
    # Orthographic view from (+x, -y, +z), with the removed octant facing the reader.
    eye = np.array([1., -1., .85])
    eye /= np.linalg.norm(eye)
    right = np.array([1., 1., 0.]) / np.sqrt(2.)
    basis = np.stack((right, np.cross(eye, right), eye))
    skin.points = skin.points @ basis.T * (.40 * side) + [x, y, 0.]
    p.add_mesh(skin, lighting=False, **colors)


def render_fields(folder, method, dim, names):
    fields = []
    for name in names:
        with np.load(folder / name / "solution.npz") as data:
            fields.append(data["values"])
            section_z = data["axis"][len(data["axis"]) // 2]
    stats = json.loads((folder / names[0] / "metrics.json").read_text())
    n, walks = stats["points_per_axis"], stats["walks_per_point"]
    width, height = 1800, 940 if dim == 2 else 1420
    upper = np.ceil(max(np.nanmax(f) for f in fields) * 100) / 100
    colors = dict(scalars="u", clim=(0., upper), cmap="viridis", show_scalar_bar=False)
    solver = "Walk on Spheres" if method == "wos" else "Walk on Stars"
    condition = ("Zero potential on each primitive boundary" if method == "wos" else
                 "Zero potential on each obstacle   /   Zero flux on the outer boundary")
    labels = {"ball": "Disk" if dim == 2 else "Ball", "box": "Square" if dim == 2 else "Cube",
              "capsule": "Capsule"}
    with plotter(size=(width, height)) as p:
        figure_text(p, f"{solver.upper()}   /   {dim}D", 68, height-67, 24, color=TEAL, bold=True)
        figure_text(p, "Poisson fields with a uniform source", 64, height-152, 60, font="times")
        figure_text(p, condition, 68, height-202, 27, color=MUTED)
        figure_line(p, (68, height-220), (width-68, height-220))
        for i, (name, field) in enumerate(zip(names, fields)):
            x = 340 + i * 560
            figure_text(p, labels[name], x, height-293, 35, bold=True, align="center")
            side = 394
            section = field
            if dim == 3:
                _cutaway(p, field, x, height-525, side, colors)
                section = field[:, :, n // 2]
            y = 397
            plane = pv.ImageData(dimensions=(n+1, n+1, 1), spacing=(side/n, side/n, 1),
                                 origin=(x-side/2, y-side/2, 0))
            plane.cell_data["u"] = section.ravel(order="F")
            p.add_mesh(plane, lighting=False, nan_color="white", **colors)
        if dim == 3:
            figure_line(p, (68, 701), (width-68, 701))
            figure_text(p, f"Central section   /   z = {section_z:.3g}", 68, 638, 28, color=MUTED)
        figure_line(p, (68, 162), (width-68, 162))
        grid_label = " x ".join([str(n)] * dim)
        figure_text(p, f"{grid_label} grid    /    {walks:,} walks per cell", 68, 79, 25, color=MUTED)
        figure_text(p, "Solution u", 1000, 78, 25, bold=True)
        bar = pv.Plane(center=(1440, 101, 0), i_size=440, j_size=15, i_resolution=256, j_resolution=1)
        bar["u"] = np.interp(bar.points[:, 0], [1220, 1660], [0., upper])
        p.add_mesh(bar, lighting=False, **colors)
        for t in (0., .5, 1.):
            figure_text(p, f"{t*upper:.3f}", 1220+440*t, 54, 19, color=MUTED, align="center")
        p.camera_position = [(width/2, height/2, 4000), (width/2, height/2, 0), (0, 1, 0)]
        p.enable_parallel_projection()
        p.camera.parallel_scale = height/2
        p.screenshot(folder / "fields.png")
