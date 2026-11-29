"""Off-screen PyVista plots for sampled surfaces and Cartesian fields."""
from contextlib import contextmanager

import numpy as np
import pyvista as pv


@contextmanager
def plotter(shape=(1, 1), size=(900, 700), *, groups=None):
    p = pv.Plotter(off_screen=True, shape=shape, window_size=size, border=False, groups=groups)
    p.set_background("white", all_renderers=True)
    try:
        yield p
    finally:
        p.close()


def image_grid(shape, extent):
    """Rows run along y and columns along x."""
    ny, nx = shape
    xmin, xmax, ymin, ymax = extent
    return pv.ImageData(dimensions=(nx, ny, 1), origin=(xmin, ymin, 0),
                        spacing=((xmax-xmin)/(nx-1), (ymax-ymin)/(ny-1), 1))


def add_field(p, values, extent, label, *, cmap="viridis", clim=None, cells=False, rgb=False):
    """Return the displayed array so animations can update it in place."""
    ny, nx = values.shape[:2]
    xmin, xmax, ymin, ymax = extent
    grid = pv.Plane(center=((xmin+xmax)/2, (ymin+ymax)/2, 0),
                    i_size=xmax-xmin, j_size=ymax-ymin,
                    i_resolution=nx if cells else nx-1, j_resolution=ny if cells else ny-1)
    data = grid.cell_data if cells else grid.point_data
    data[label] = np.ascontiguousarray(values.reshape((-1, 3) if rgb else -1))
    p.add_mesh(grid, scalars=label, cmap=cmap, clim=clim, rgb=rgb, lighting=False,
               nan_color="white", scalar_bar_args={"title": label, "color": "black",
               "title_font_size": 14, "label_font_size": 12})
    return data[label]


def xy_view(p):
    p.view_xy()
    p.enable_parallel_projection()
    xmin, xmax, ymin, ymax, _, _ = p.bounds
    left, bottom, right, top = p.renderer.GetViewport()
    width, height = p.window_size
    aspect = width * (right - left) / (height * (top - bottom))
    p.camera.parallel_scale = .66 * max(ymax - ymin, (xmax - xmin) / aspect)


def contour(field, extent):
    grid = image_grid(field.shape, extent)
    grid["field"] = field.ravel()
    return grid.contour([0.], scalars="field")


def add_streamlines(p, u, v, extent):
    grid = image_grid(u.shape, extent)
    valid = np.isfinite(u) & np.isfinite(v)
    grid["velocity"] = np.column_stack((np.where(valid, u, 0).ravel(),
                                        np.where(valid, v, 0).ravel(), np.zeros(u.size)))
    # Exclude cells touching the exterior so integration stops at the domain edge.
    grid["valid"] = valid.ravel().astype(float)
    domain = grid.threshold(0.5, scalars="valid", all_scalars=True)
    if domain.n_cells:
        stride = max(1, min(u.shape) // 12)
        seeds = grid.points.reshape(*u.shape, 3)[::stride, ::stride][valid[::stride, ::stride]]
        if len(seeds):
            lines = domain.streamlines_from_source(pv.PolyData(seeds), vectors="velocity",
                                                   max_steps=500, max_length=grid.length)
            if lines.n_lines:
                p.add_mesh(lines, color="white", lighting=False)


def add_arrows(p, points, vectors, scale, *, color=None, cmap="viridis"):
    valid = np.isfinite(vectors).all(axis=1)
    if not valid.any():
        return
    cloud = pv.PolyData(points[valid])
    cloud["vector"] = np.column_stack((vectors[valid], np.zeros(valid.sum())))
    magnitude = np.linalg.norm(vectors[valid], axis=1)
    if magnitude.max() == 0:
        return
    cloud["magnitude"] = magnitude
    arrows = cloud.glyph(orient="vector", scale="magnitude", factor=scale / magnitude.max())
    p.add_mesh(arrows, color=color, scalars=None if color else "magnitude", cmap=cmap,
               lighting=False, scalar_bar_args={"color": "black", "title": "norm(g)"})


INK = "#182c38"
MUTED = "#4b6370"
TEAL = "#006d77"
RULE = "#c2cfd0"


def figure_text(p, value, x, y, size, *, color=INK, bold=False, align="left", font="arial"):
    actor = p.add_text(value, position=(x, y), font=font, color=color,
                       font_size=size // 2, render=False)
    actor.prop.font_size = size
    actor.prop.bold = bold
    actor.prop.justification_horizontal = align


def figure_line(p, start, end, color=RULE, width=1):
    p.add_mesh(pv.Line((*start, 1), (*end, 1)), color=color,
               lighting=False, line_width=width, render=False)
